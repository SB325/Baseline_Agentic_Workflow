import os, sys
import pdb
from pathlib import Path
parent_dir = str(Path(__file__).resolve().parent.parent.parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
import json
from dotenv import load_dotenv
import argparse
import asyncio
from util.requests_util import requests_util
import subprocess
import ast
import re

load_dotenv()
LLM_DIR = os.getenv("LLM_IMAGE_MODEL_NT_STORAGE")
vllm_service_name = os.getenv("VLLM_SERVICE_NAME")
vllm_port = os.getenv("VLLM_PORT")
litellm_proxy_dns = os.getenv("LITELLM_PROXY_DNS", "http://litellm")
litellm_port = os.getenv("LITELLM_PORT", "4000")

in_docker = bool(os.getenv("INDOCKER", None))

requests = requests_util(rate_limit = 1)

try:
    import litellm
    from litellm import completion as litellm_completion
except Exception as _e:
    litellm = None
    litellm_completion = None

try:
    import boto3
except Exception as _e:
    boto3 = None


class LLM:
    def __init__(self, *, llm_config: dict, provider: str = "local",
                 litellm_proxy_url: str = None,
                 bedrock_model_id: str = None,
                 aws_region: str = None):
        try:
            self.configs = llm_config

            self.provider = provider or os.getenv("LLM_PROVIDER", "local")
            self.use_bedrock = (self.provider == "bedrock")

            self.litellm_proxy_url = litellm_proxy_url or f"{litellm_proxy_dns}:{litellm_port}"
            self.bedrock_model_id = bedrock_model_id or os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0")
            self.aws_region = aws_region or os.getenv("AWS_REGION", "us-east-1")

            self.vllm_address = self.configs.get('connection',{}).get('vllm_address', self.get_vllm_ip())
            self.client_id = self.configs.get('connection',{}).get('client_id', None)
            self.system_prompt = self.configs.get('connection',{}).get('system_prompt', None)
            self.max_tokens = self.configs.get('inference',{}).get('max_tokens',None)
            self.top_k = self.configs.get('inference',{}).get('top_k',None)
            self.top_p = self.configs.get('inference',{}).get('top_p',None)
            self.repetition_penalty = self.configs.get('inference',{}).get('repetition_penalty',None)
            self.presence_penalty = self.configs.get('inference',{}).get('presence_penalty',None)
            self.frequency_penalty = self.configs.get('inference',{}).get('frequency_penalty',None)
            self.remember = self.configs.get('inference',{}).get('remember',None)
        except Exception as e:
            print(f"FAILED to Initiate LLM Orchestrator Class: {e}")

    def get_vllm_ip(self):
        try:
            ip = subprocess.run(
                [
                    "docker",
                    "inspect",
                    "-f",
                    "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                    vllm_service_name,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            ip = ip.stdout.strip()
            return f'http://{ip}:{vllm_port}'

        except Exception as e:
            print(f"Failed to get vLLM IP address:\n{e}")
            return None

    async def check_vllm_availability(self):
        try:
            val = requests.post(
                url_in = self.vllm_address + f'/api/status'
                )
            results = val.json()
            if not val.ok:
                print(f"FAILED to reach vLLM Service ({self.client_id})")
                return False
        except Exception as e:
            print(f"Failure to assess vLLM availability.\n{e}")
        return True

    async def get_vram_status(self):
        try:
            status = False
            if not self.check_vllm_availability:
                return {'status': status, 'output': "VLLM server Unavailable!"}

            val = requests.get(
                url_in = self.vllm_address + f'/api/get_gpu_status',
                )
            results = val.json()

            if val.ok:
                status = True
            match = re.search(r"\(([\d.]+)GB free\)", results['data']['result'])
            val_out = 0
            if match:
                val_out = float(match.group(1))

            return val_out

        except Exception as e:
            print(f"Failed to get vram_status:\n{e}")

    async def _litellm_inference(self, client_id: str, prompt_string: str,
                                 system_prompt: str = None,
                                 max_tokens: int = None,
                                 top_p: float = None,
                                 top_k: int = None,
                                 temperature: float = None,
                                 **kwargs) -> dict:
        """Route inference through LiteLLM proxy (Option A). LiteLLM fronts
        vLLM for the 'local' provider and Bedrock for the 'bedrock' provider."""
        if litellm_completion is None:
            return {'status': False, 'output': "litellm is not installed"}

        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt_string})

            if self.use_bedrock:
                model = f"bedrock/{self.bedrock_model_id}"
                response = litellm_completion(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens or self.max_tokens,
                    temperature=temperature,
                    top_p=top_p or self.top_p,
                )
            else:
                model = "vllm"
                response = litellm_completion(
                    model=model,
                    api_base=self.litellm_proxy_url,
                    messages=messages,
                    max_tokens=max_tokens or self.max_tokens,
                    top_p=top_p or self.top_p,
                )

            output = ""
            if response and getattr(response, 'choices', None):
                output = response.choices[0].message.content or ""
            return {'status': True, 'output': output}
        except Exception as e:
            print(f"LiteLLM inference failed: {e}")
            return {'status': False, 'output': str(e)}

    async def create_session(
            self,
            client_id: str = None,
            system_prompt: str = None,
        ):
        try:
            assert client_id or self.client_id, "There must be a client_id"
            client_id = client_id or self.client_id
            assert system_prompt or self.system_prompt, "There must be a system prompt"
            system_prompt = system_prompt or self.system_prompt

            if self.use_bedrock:
                # Bedrock is stateless; create a no-op session record.
                result = await self._litellm_inference(
                    client_id=client_id,
                    prompt_string="",
                    system_prompt=system_prompt,
                )
                return {'status': result.get('status', True), 'output': 'bedrock session ready'}

            # Local path: prefer LiteLLM proxy -> vLLM, fall back to direct vLLM REST.
            try:
                result = await self._litellm_inference(
                    client_id=client_id,
                    prompt_string="",
                    system_prompt=system_prompt,
                )
                if result.get('status'):
                    return {'status': True, 'output': 'session created via litellm'}
            except Exception as _e:
                print(f"LiteLLM create_session fallback to vLLM REST: {_e}")

            if not self.check_vllm_availability:
                return {'status': False, 'output': "VLLM server Unavailable!"}

            val = requests.post(
                url_in = self.vllm_address + f'/api/create_session',
                json_in = {
                    'client_id': client_id,
                    'system_prompt': system_prompt,
                    }
                )
            results = val.json()

            if val.ok:
                status = True

            if not status:
                return {'status': ast.literal_eval(results['detail'])['status_code'], 'output': ast.literal_eval(results['detail'])['detail']}

            return {'status': results['status'], 'output': results['message']}
        except Exception as e:
            print(f"Failed to create session [{client_id}]:\n{e}")

    async def delete_session(self,
            client_id: str = None,
        ):
        try:
            if self.use_bedrock:
                # Bedrock is stateless; nothing to delete.
                return {'status': True}

            assert client_id, "There must be a client_id"

            if not self.check_vllm_availability:
                return {'status': False, 'output': "VLLM server Unavailable!"}

            val = requests.post(
                url_in = self.vllm_address + f'/api/delete_session',
                json_in = {
                    'client_id': client_id,
                    }
                )
            results = val.json()

            if val.ok:
                status = True

            detail = None
            if results.get('detail', None):
                detail = ast.literal_eval(results['detail'])
                if detail.get('status_code', None):
                    status = detail['status_code']
                    detail = detail['detail']

            if not status:
                return {'status': status, 'output': detail}
            return {'status': status}
        except Exception as e:
            print(e)

    async def get_chat_history(self, client_id: str):
        try:
            val = requests.get(
                url_in = self.vllm_address + f'/api/get_chat_history',
                params_dict = {
                    'client_id': client_id, 
                }
            )
            
            results = val.json()
            results['status'] = True
            return {'status': results['status'], 'output': results}
        except Exception as e:
            print(f"Inference failed:\n{e}")

    async def inference(
            self,
            *,
            client_id,
            prompt_string,
            tools_response=None,
            max_tokens=None,
            tools=None,
            top_p=None,
            top_k=None,
            repetition_penalty=None,
            presence_penalty=None,
            frequency_penalty=None,
            remember=None,
            verbose=False,
        ):
        try:
            max_tokens = max_tokens or self.max_tokens
            top_p = top_p or self.top_p
            top_k = top_k or self.top_k
            repetition_penalty = repetition_penalty or self.repetition_penalty
            presence_penalty = presence_penalty or self.presence_penalty
            frequency_penalty = frequency_penalty or self.frequency_penalty
            remember = remember or self.remember

            if self.use_bedrock:
                result = await self._litellm_inference(
                    client_id=client_id,
                    prompt_string=prompt_string,
                    system_prompt=self.system_prompt,
                    max_tokens=max_tokens,
                    top_p=top_p,
                )
                return result

            # Local path: prefer LiteLLM proxy -> vLLM, fall back to direct vLLM REST.
            try:
                result = await self._litellm_inference(
                    client_id=client_id,
                    prompt_string=prompt_string,
                    system_prompt=self.system_prompt,
                    max_tokens=max_tokens,
                    top_p=top_p,
                )
                if result.get('status'):
                    return result
            except Exception as _e:
                print(f"LiteLLM inference fallback to vLLM REST: {_e}")

            if not self.check_vllm_availability:
                return {'status': False, 'output': "VLLM server Unavailable!"}

            assert client_id, "There must be a client_id"
            assert prompt_string, "There must be a prompt_str"

            val = requests.post(
                url_in = self.vllm_address + f'/api/inference_on_session',
                json_in = {
                    'client_id': client_id, 
                    'prompt_string': prompt_string,
                    'tools_response': tools_response,
                    'max_tokens': max_tokens,
                    'tools': tools,
                    'top_p': top_p,
                    'top_k': top_k,
                    'repetition_penalty': repetition_penalty,
                    'presence_penalty': presence_penalty,
                    'frequency_penalty': frequency_penalty,
                    'remember': remember,
                    'verbose': verbose,
                    }
                )
            
            results = val.json()
            status_code = None
            detail = None
            if results.get('detail', None):
                detail = ast.literal_eval(results['detail'])
                if detail.get('status_code', None):
                    status_code = detail['status_code']
                    detail = detail['detail']

            if not val.ok:
                print(f"Inference POST request failed: {val.status_code}: {val.reason}")
                return {'status': status_code, 'output': results['detail']}
            
            return {'status': results['status'], 'output': results['data']['result']['output']}
        except Exception as e:
            print(f"Inference failed:\n{e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-client", "--client_id", required=False, help="Session Identifier.")
    parser.add_argument("-s", "--system_prompt", help="System prompt for LLM session.")
    parser.add_argument("-t", "--max_tokens", help="Max tokens for LLM to respond with", type=int, default=8000)
    parser.add_argument("-c", "--conversate", action='store_true', help="Conversational interraction (remember history)")
    parser.add_argument("-api", "--use_api", action='store_true', help="Run inference through running vLLM API.")

    args = parser.parse_args()

    max_tokens = args.max_tokens
    conversate = args.conversate
    system_prompt = args.system_prompt
    use_api = args.use_api
    client_id = args.client_id

    llm = LLM(llm_config=
        {   'connection': {
                'client_id': client_id or "Test_ID",
                'system_prompt': 'You are a helpful Assistant.'
            }
        }
    )
    # pdb.set_trace()
    print(asyncio.run(llm.get_vram_status()))
    print(asyncio.run(llm.create_session()))

    animals = [
        "animal with four legs?", 
        "animal that can fly?",
        "animal that has scales for skin?",
        "animal that is very tall?"
    ]
    cnt = 0

    while True:
        cnt += 1
        if cnt > len(animals):
            break
         
        prompt = f"What is the name of an {animals[cnt-1]}"
        print(prompt)
        output = asyncio.run(
            llm.inference(
                client_id = client_id,
                prompt_string = prompt
            )
        )
        print(output)
    asyncio.run(llm.delete_session(client_id))
