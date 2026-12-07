############
#  If the vllm docker container is running, running this 
# file as __main__ will be an attempt to run a 2nd inference 
# server, which will fail since there is only enough VRAM for 
# one.
############
    
import os, sys
import socket
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
# Disable vllm's custom logging configuration
os.environ["VLLM_CONFIGURE_LOGGING"] = "0"
# Set log level to only show critical system failures
os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"
# Remove the (EngineCore_DP0 pid=...) prefixing
os.environ["VLLM_LOGGING_PREFIX"] = "0"

import signal
import asyncio
import uuid
import json
from dotenv import load_dotenv
from PIL import Image
from pdf2image import convert_from_path
from transformers import AutoTokenizer #, AutoProcessor
import pdb
import logging
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
import pynvml
import base64
from io import BytesIO
import argparse
from pathlib import Path
from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
import torch.distributed as dist
from util.requests_util import requests_util
import builtins
builtins.PILImageResampling = Image.Resampling
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field, ValidationError
from inference.chat_template import QWEN_TOOL_CHAT_TEMPLATE
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.metrics import Observation
from agent.layers.observation.otel import get_otel_ip

load_dotenv()
LLM_DIR = os.getenv("LLM_IMAGE_MODEL_NT_STORAGE")
vllm_service_name = os.getenv("VLLM_SERVICE_NAME")
vllm_port = os.getenv("VLLM_PORT")
otelcol_ip = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
indocker = bool(os.getenv("INDOCKER"))


def _otel_endpoint_reachable(endpoint: str, timeout: float = 2.0) -> bool:
    """Return True if the OTLP collector endpoint accepts connections.

    When running inside Docker (INDOCKER set), assume the compose-network
    endpoint (e.g. otelcol:4317 via get_otel_ip) is reachable and skip the
    TCP probe. On the host, probe the TCP port so we skip export instead of
    spamming StatusCode.UNAVAILABLE retry errors when the collector is not
    running.
    """
    if indocker:
        return True
    try:
        no_scheme = endpoint.split("://", 1)[-1]
        if ":" in no_scheme:
            host, port = no_scheme.rsplit(":", 1)
        else:
            host, port = no_scheme, "4317"
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except Exception:
        return False


logging.getLogger("vllm").setLevel(logging.ERROR)

requests = requests_util(rate_limit = 1)

kv_offload_dir = os.environ.get("VLLM_KV_OFFLOAD_DIR", "/kv_cache")

# Web Search Tool call argument model
class WebSearchArguments(BaseModel):
    query: str = Field(..., description="The main search query to look up on the web.")
    count: Optional[int] = Field(default=10, description="The number of results to return.")

def get_vram_status(verbose: bool = False):
    pynvml.nvmlInit()
    # Get handle for the first GPU (index 0)
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    
    # Convert bytes to Gigabytes
    total_gb = info.total / (1024**3)
    used_gb = info.used / (1024**3)
    free_gb = info.free / (1024**3)

    msg = f"\nVRAM Status: {used_gb:.2f}GB / {total_gb:.2f}GB used ({free_gb:.2f}GB free)\n"
    if verbose:
        print(msg)

    pynvml.nvmlShutdown()

    return msg
 
def turn_off_thinking(prompt):
    template = prompt.replace("\n}\n\n", "")
    return template

def pil_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue())
    return img_str.decode('utf-8')

class InferenceEngine:
    _instance = None
    _lock = asyncio.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(InferenceEngine, cls).__new__(cls)
            cls._instance.engine = None
        return cls._instance

    async def get_engine(self):
        async with self._lock:
            if self.engine is None:
                engine_args = AsyncEngineArgs(
                    model=LLM_DIR,
                    gpu_memory_utilization=0.8,
                    trust_remote_code=True,
                    reasoning_parser=None,
                    max_model_len=1024,
                    kv_offloading_size=16,
                    kv_offloading_backend='native',
                    kv_transfer_config={
                        "kv_connector":"OffloadingConnector",
                        "kv_role":"kv_both",
                        "kv_connector_extra_config":{
                            "spec_name":"CPUOffloadingSpec",
                            "cpu_bytes_to_use": 8 * 1024**3,  # 8 GiB CPU primary tier
                            "secondary_tiers":[
                                {
                                    "type":"fs",
                                    "root_dir": kv_offload_dir
                                }
                            ]
                        }
                    }
                )
                self.engine = AsyncLLMEngine.from_engine_args(engine_args)
                self.tokenizer = self.engine.get_tokenizer()
                self.processor = None

                # --- OpenTelemetry KV-cache metrics pipeline ---
                try:
                    # Resolve the OTLP endpoint: inside Docker use the
                    # get_otel_ip() docker-network address; on the host use the
                    # published localhost port (otelcol publishes 4317).
                    otlp_endpoint = (
                        get_otel_ip() if not indocker else otelcol_ip
                    )

                    # Only export metrics when the collector is actually
                    # reachable. On the host without a running collector, skip
                    # setup to avoid spamming StatusCode.UNAVAILABLE retry
                    # errors instead of failing silently once.
                    if not _otel_endpoint_reachable(otlp_endpoint):
                        logging.info(
                            "Skipping OpenTelemetry KV metrics export: OTLP "
                            "endpoint %s is not reachable (collector not "
                            "running or not on this network).",
                            otlp_endpoint,
                        )
                        self._latest_scheduler_stats = None
                        self._metrics_task = None
                    else:
                        kv_interval = float(
                            os.getenv("KV_METRICS_INTERVAL_SECONDS", "5")
                        )

                        resource = Resource(attributes={"service.name": "vllm"})
                        reader = PeriodicExportingMetricReader(
                            exporter=OTLPMetricExporter(
                                endpoint=otlp_endpoint, insecure=True
                            ),
                            export_interval_millis=int(kv_interval * 1000),
                        )
                        meter_provider = MeterProvider(
                            resource=resource, metric_readers=[reader]
                        )
                        metrics.set_meter_provider(meter_provider)
                        meter = metrics.get_meter("vllm.kv")

                        # Shared state populated by the scheduler-stats cache hook
                        self._latest_scheduler_stats = None
                        self._cumulative_offload_bytes = {}
                        self._cumulative_offload_time = {}

                        # Observable gauges (read from latest scheduler stats on export)
                        meter.create_observable_gauge(
                            name="vllm.kv_cache.usage",
                            unit="1",
                            description="GPU KV cache usage fraction (0.0-1.0)",
                            callbacks=[self._kv_cache_usage_callback],
                        )
                        meter.create_observable_gauge(
                            name="vllm.kv_cache.num_running_reqs",
                            unit="1",
                            description="Number of running requests",
                            callbacks=[self._kv_num_running_reqs_callback],
                        )
                        meter.create_observable_gauge(
                            name="vllm.kv_cache.num_waiting_reqs",
                            unit="1",
                            description="Number of waiting requests",
                            callbacks=[self._kv_num_waiting_reqs_callback],
                        )

                        # Counters for offload transfer throughput (recorded by bg task)
                        self._kv_offload_bytes = meter.create_counter(
                            name="vllm.kv_offload.bytes",
                            unit="By",
                            description="Number of bytes transferred per KV offload tier-pair",
                        )
                        self._kv_offload_time = meter.create_counter(
                            name="vllm.kv_offload.time",
                            unit="s",
                            description="Total time spent on KV offload transfers",
                        )

                        # Monkeypatch output_processor.update_scheduler_stats to cache
                        # the latest SchedulerStats on every engine iteration.
                        orig_update = (
                            self.engine.output_processor.update_scheduler_stats
                        )

                        def _cache_scheduler_stats(scheduler_stats):
                            self._latest_scheduler_stats = scheduler_stats
                            return orig_update(scheduler_stats)

                        self.engine.output_processor.update_scheduler_stats = (
                            _cache_scheduler_stats
                        )

                        # Background task: record offload counters periodically
                        self._metrics_task = asyncio.create_task(
                            self._record_kv_metrics_loop(interval=kv_interval)
                        )
                except Exception as exc:
                    logging.warning(
                        "Failed to set up OpenTelemetry KV metrics pipeline: %s. "
                        "KV metrics will not be exported.",
                        exc,
                    )
                    self._latest_scheduler_stats = None
                    self._metrics_task = None
        return {
                'engine': self.engine,
                'tokenizer': self.tokenizer,
                'processor': self.processor,
            }

    # ------------------------------------------------------------------
    # OpenTelemetry KV-cache metric callbacks (observable gauges)
    # ------------------------------------------------------------------
    def _kv_cache_usage_callback(self, options):
        if self._latest_scheduler_stats is not None:
            yield Observation(
                self._latest_scheduler_stats.kv_cache_usage
            )

    def _kv_num_running_reqs_callback(self, options):
        if self._latest_scheduler_stats is not None:
            yield Observation(
                self._latest_scheduler_stats.num_running_reqs
            )

    def _kv_num_waiting_reqs_callback(self, options):
        if self._latest_scheduler_stats is not None:
            yield Observation(
                self._latest_scheduler_stats.num_waiting_reqs
            )

    # ------------------------------------------------------------------
    # Background task: record KV offload transfer counters periodically
    # ------------------------------------------------------------------
    async def _record_kv_metrics_loop(self, interval: float):
        while True:
            try:
                await asyncio.sleep(interval)
                stats = self._latest_scheduler_stats
                if stats is None or not stats.kv_connector_stats:
                    continue

                connector_stats = stats.kv_connector_stats
                if not isinstance(connector_stats, dict):
                    continue

                for transfer_type, ops_list in connector_stats.items():
                    if not isinstance(ops_list, (list, tuple)):
                        continue

                    total_bytes = 0
                    total_time = 0.0
                    for op in ops_list:
                        if hasattr(op, "op_size"):
                            total_bytes += op.op_size
                            total_time += op.op_time
                        elif isinstance(op, dict):
                            total_bytes += op.get("op_size", 0)
                            total_time += op.get("op_time", 0.0)

                    if total_bytes == 0 and total_time == 0.0:
                        continue

                    prev_bytes = self._cumulative_offload_bytes.get(
                        transfer_type, 0
                    )
                    prev_time = self._cumulative_offload_time.get(
                        transfer_type, 0.0
                    )

                    delta_bytes = total_bytes - prev_bytes
                    delta_time = total_time - prev_time

                    self._cumulative_offload_bytes[transfer_type] = total_bytes
                    self._cumulative_offload_time[transfer_type] = total_time

                    if delta_bytes > 0:
                        self._kv_offload_bytes.add(
                            delta_bytes, {"transfer_type": transfer_type}
                        )
                    if delta_time > 0:
                        self._kv_offload_time.add(
                            delta_time, {"transfer_type": transfer_type}
                        )
            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001
                logging.warning(
                    "KV metrics recording error: %s", exc
                )

    async def __del__(self):
        """Call this to free up GPU memory gracefully."""
        # Cancel the KV metrics background task if running
        metrics_task = getattr(self, "_metrics_task", None)
        if metrics_task is not None and not metrics_task.done():
            metrics_task.cancel()

        if self.engine:
            if hasattr(self.engine, "shutdown"):
                self.engine.shutdown()
            # Check for V0 engine (AsyncLLMEngine)
            elif hasattr(self.engine, "shutdown_background_loop"):
                self.engine.shutdown_background_loop()

            # destroy_distributed_environment()
            destroy_model_parallel()
            print("vLLM Engine shut down gracefully.")
            
            self.engine = None

            if dist.is_initialized():
                dist.destroy_process_group()

class UserSession:
    def __init__(self, 
        client_id: str,         # Application must define
        engine_data: dict,
        system_prompt: str = "You are a helpful assistant.",
        ):
        # Assign a unique string identifier to this specific client
        self.client_id = f"client-{client_id}-{uuid.uuid4().hex[:8]}"
        self.shared_engine = InferenceEngine()
        self.history = []
        self.engine = engine_data['engine']  # Why is this here?
        self.tokenizer = engine_data['tokenizer']
        self.processor = engine_data['processor']
        self.system_prompt = {
            "role": "system", 
            "content": system_prompt,
        }
        self.history.append(self.system_prompt)

    @classmethod
    async def create(cls, client_id: str, system_prompt: str):
        shared_instance = InferenceEngine()
        # This safely awaits the singleton's internal lock and initialization
        engine_data = await shared_instance.get_engine()
        
        # Return a fully initialized instance of UserSession
        return cls(client_id = client_id, 
            system_prompt=system_prompt, 
            engine_data=engine_data)

    def apply_template(self, template_obj: list, tools: list =None):
        return self.tokenizer.apply_chat_template(
            conversation=template_obj, 
            tokenize=False, 
            add_generation_prompt=True, 
            return_tensors="pt",
            enable_thinking=False,
            tools=tools,
            chat_template=QWEN_TOOL_CHAT_TEMPLATE,
            # continue_final_message=True, #  The model will continue this message rather than starting a new one
            # tools=[],  Each tool should be passed as a JSON Schema, giving the name, description and argument types for the tool.
        )

    def decode_image(self, image_file: str):
        extension = os.path.splitext(image_file)[1].lower()
        standard_img_extensions = ('.png', '.jpg', '.jpeg', '.tiff', '.bmp')

        if 'pdf' in extension:
            pages = convert_from_path(image_file, dpi=300)
            raw_img = pages[0].convert("RGB")
            # raw_img.save("output_image.png")
            return raw_img #pil_to_base64(raw_img)
        elif extension in standard_img_extensions:
            raw_img = Image.open(image_file)
            # raw_img.save("output_image.png")
            return raw_img #pil_to_base64(raw_img.convert("RGB"))
        else:
            raise ValueError(f"Extension {extension} is not recognized.")

    def query_memory(self, prompt: str, tools: list=None):
        """
        Input to memory harness, will make this an abstract method in the future
        """
        try:
            # prompt is a list of message dicts; extend keeps history flat so
            # apply_chat_template receives a well-formed conversation.
            self.history.extend(prompt)
            return self.apply_template(template_obj=self.history, tools=tools)
        except Exception as e:
            raise 

    async def inference(self, 
            prompt_string: str,
            tools_response: list[str] = None,
            image_path: str = None,
            max_tokens: int = 1024,
            remember: bool = False,
            tools: list = None,
            top_p: float = 0.9,
            top_k: int = 20,
            repetition_penalty: float = 1.1,  # Value > 1.0: Discourages repetition
            presence_penalty: float = 0.1,  # Value > 0.0: Encourages the model to talk about new topics.
            frequency_penalty: float = 0.1,  # Value > 0.0: Increases the penalty each time a token is repeated
            verbose: bool = False):
        max_tokens = 64 if max_tokens < 64 else max_tokens
        print(f"Max Tokens: {max_tokens}")
        
        prompt = []
        if tools_response:
            for tool_name in tools_response:
                prompt.append({
                    "role": "tool",
                    "name": tool_name,
                    "content": prompt_string,
                    }
                )
        else:
            prompt.append(
                {
                    "role": "user",
                    "content": prompt_string
                }
            )

        # vLLM needs a unique ID for every single request
        # We combine client_id + a request hash to keep them distinct
        request_id = f"request-client-{self.client_id}-{uuid.uuid4().hex[:4]}"

        try:
            full_context = self.query_memory(
                    prompt,
                    tools=tools,
                )
        except Exception as e:
            raise 
        
        sampling_params = SamplingParams(
            temperature=0.8, 
            max_tokens=max_tokens,
            top_p = 0.9,
            top_k = 20,
            repetition_penalty=1.1,  # Value > 1.0: Discourages repetition
            presence_penalty=0.1,  # Value > 0.0: Encourages the model to talk about new topics.
            frequency_penalty=0.1,  # Value > 0.0: Increases the penalty each time a token is repeated
        )

        results_generator = self.engine.generate(
            prompt=full_context,
            sampling_params=sampling_params, 
            request_id=request_id,
        )

        reason = None
        result = {'status': None, 'output': None}
        async for request_output in results_generator:
            for completion in request_output.outputs:
                reason = completion.finish_reason

        result['output'] = completion.text   
        if reason == "length":
            result['status'] = ("The response was cut off (max_tokens).")
        elif reason == "stop":
            result['status'] = ("The model finished naturally.")
        elif reason == "abort":
            result['status'] = ("The request was aborted.")
        if verbose:
            print(f"Status:\n{result['status']}")
            print(f"Generated text:\n{result['output']}")

        return result

async def startup_engine():
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    async def shutdown(sig_name):
        print(f"\nReceived {sig_name}. Cleaning up...")
        # Access the engine through your ocrAI session
        await ocrAI.shared_engine.__del__() 
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(
            sig, 
            lambda s=sig: asyncio.create_task(shutdown(s.name))
        )

    new_instance = InferenceEngine()
    _ = await new_instance.get_engine()

async def main(
        prompt_str, 
        max_tokens, 
        image_file = None, 
        conversate = False,
        system_prompt = "You are a concise assistant. Provide direct, information-dense answers only.",
        client_id = "",
        use_api = False,
        top_p = 0.9,
        top_k = 20,
        repetition_penalty=None,
        presence_penalty=None,
        frequency_penalty=None,
        remember=None,
        verbose=False,
    ):
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()


    async def shutdown(sig_name):
        print(f"\nReceived {sig_name}. Cleaning up...")
        # Access the engine through your ocrAI session
        await ocrAI.shared_engine.__del__() 
        stop_event.set()
        
    ip = ""
    if use_api:
        
        import subprocess
        # Use list format without shell=True to avoid shell interpretation issues
        # The format string with curly braces is passed directly to docker
        result = subprocess.run(
            [
                "docker", "inspect",
                "--format={{.NetworkSettings.Networks.homeserver.IPAddress}}",
                vllm_service_name
            ],
            capture_output=True,
            text=True
        )
        ip = result.stdout.strip()
        if ip == 'invalid IP':
            use_api = False
        endpoint = f'http://{ip}:{vllm_port}'

    if image_file:
        if not Path(image_file).is_file():
            print('Path does not address a file.')
            sys.exit(0)

    if use_api:
        response = requests.post(
            url_in = f"{endpoint}/api/create_session", 
            json_in = {
                    'client_id': client_id,
                    'system_prompt': system_prompt
            }, 
            # headers_in = {'Content-Type': 'application/json'}
        )
        if not response.ok:
            print(f"Failed to create chat session: [{response.status_code}] - {response.json()}")
            return None
    else:
        ocrAI = await UserSession.create(
                client_id = client_id,
                system_prompt= system_prompt,
            )
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(
            sig, 
            lambda s=sig: asyncio.create_task(shutdown(s.name))
        )

    # Test tools here, but pass in through argument in the future
    tools = [
        {
            "type": "function",
            "function": {
                "name": "brave_web_search",
                "description": "Performs a global web search query using Brave Engine.",
                "parameters": WebSearchArguments.model_json_schema()
            }
        }
    ]

    while True:  
        if use_api:
            response = requests.post(
                url_in = f"{endpoint}/api/inference_on_session", 
                json_in = {
                    'client_id': client_id,
                    'prompt_string': prompt_str,
                    'max_tokens': max_tokens,
                },
                # headers_in = {'Content-Type': 'application/json'}
            )

            if not response.ok:
                print(f"Failed to perform inference for chat session {client_id}: [{response.status_code}] - {response.json}")
                return None

            results = response.json()
            result = results['data']['result'].get('output',{})
            print(result)
        else:      
            result = await ocrAI.inference(
                image_path=image_file, 
                prompt_string=prompt_str,
                max_tokens=int(max_tokens),
                top_p=top_p, 
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                remember=conversate,
                tools=tools,
                verbose=False,
            )
            result = results['data']['result'].get('output',{})
            print(result)
        prompt_str = input("Your reply: (or press Enter to quit):\n") 
        if not prompt_str:
            await shutdown("Manual Exit")
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--prompt", required=True, help="Text prompt for LLM")
    parser.add_argument("-session", "--session", required=True, help="Session Identifier.")
    parser.add_argument("-s", "--system_prompt", help="System prompt for LLM session.")
    parser.add_argument("-i", "--image_path", help="Path for image to transcribe")
    parser.add_argument("-t", "--max_tokens", help="Max tokens for LLM to respond with", type=int, default=vllm_port)
    parser.add_argument("-c", "--conversate", action='store_true', help="Conversational interraction (remember history)")
    parser.add_argument("-api", "--use_api", action='store_true', help="Run inference through running vLLM API.")

    args = parser.parse_args()
    asyncio.run(
        main(
            prompt_str = args.prompt, 
            image_file = args.image_path, 
            max_tokens = args.max_tokens,
            conversate = args.conversate,
            system_prompt = args.system_prompt,
            use_api = args.use_api,
            client_id = args.session,
        )
    )
