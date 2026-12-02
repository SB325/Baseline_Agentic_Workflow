"""
BaseAgent — orchestrates the five agent layers through injected interfaces.
No layer knows about any other layer; all coupling is inverted.
"""
from typing import Optional, Any, Dict, List
from agent.interfaces import (
    ILLM,
    IMemory,
    IGuardrail,
    IAugmentation,
    IEvaluation,
    IObservation,
)
from agent.layers.evaluation.evaluation_manager import QuestionSpec
import pdb
import json
import re

def parse_tool_calls(text: str):
    matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    return [json.loads(m) for m in matches]

class BaseAgent:
    def __init__(
        self,
        *,
        llm: ILLM,
        memory: IMemory,
        guardrails: IGuardrail,
        augmentation: IAugmentation,
        evaluation: IEvaluation,
        observation: IObservation,
    ):
        self.llm = llm
        self.memory = memory
        self.guardrails = guardrails
        self.augmentation = augmentation
        self.evaluation = evaluation
        self.observation = observation

    async def prompt_llm(self, client_id: str, prompt_string: str, max_tokens: int,  
                    tools_response: list[str]=None, tools: list = None, remember: bool = False, **llm_kwargs):
        verbose = False
        if llm_kwargs.get('verbose',None):
            verbose = True
        
        with self.observation.trace("agent.guardrails.check_input") as span:
            # 2. Guardrail check on user input
            blocked = await self.guardrails.check_input(
                prompt_string, {"session_id": client_id}
            )

            if blocked:
                self.observation.log("warn", "Input rejected by guardrails")
                return "Input rejected by guardrails."
            span.set_attribute("service.layer", "guardrails")
            span.set_attribute("service.function", "check_input")
            span.set_attribute("client.id", client_id)
            span.set_attribute("input", prompt_string)
            span.set_attribute("output", "Passed guardrail check." if not blocked else "Fails guardrail check.")

        # 3. Token limit check before inference
        # Is this representative of KV-Cache consumption? Does vLLM offload cache? This needs to be checked.
        with self.observation.trace("agent.memory.prompt_check_vs_limit") as span:
            allowed = await self.memory.check_against_token_limit(
                prompt_string, verbose=True
            )
            if not allowed:
                self.observation.log("warn", "Token limit exceeded")
                return "Context window limit exceeded."
            span.set_attribute("service.layer", "memory")
            span.set_attribute("service.function", "prompt_check_vs_limit")
            span.set_attribute("client.id", client_id)
            span.set_attribute("input", prompt_string)
            span.set_attribute("output", "Within Token Limit." if allowed else "Exceeds Token Limit.")

        # 5. First inference call with tools available
        with self.observation.trace("agent.orchestration.inference") as span:
            result = await self.llm.inference(
                client_id=client_id,
                prompt_string=prompt_string,
                tools_response=tools_response,
                tools=tools,
                max_tokens=max_tokens,
                remember=remember,
                verbose=verbose,
            )
            span.set_attribute("service.layer", "orchestration")
            span.set_attribute("service.function", "inference")
            span.set_attribute("client.id", client_id)
            span.set_attribute("input", prompt_string)
            span.set_attribute("output", result['output'])
            span.set_attribute("retry.count", 0)

        calls=[]
        if result.get('output',{}):
            if (not '<tool_call>' in result['output']) and not tools_response:
                print(f"************\nPROMPT_STR:\n{prompt_string}\n***************")
            elif (not '<tool_call>' in result['output']) and tools_response:
                print(f"************\nTOOLS_RESPONSE:\n{tools_response}: {result['output']}\n***************")
            elif ('<tool_call>' in result['output']):
                print(f"************\nTOOL_CALLS:\n{result['output']}\n***************")
                calls = parse_tool_calls(result['output'])
                result['tool_calls'] = [
                        {"type": "function", "function": call}
                        for call in calls
                    ]

            with self.observation.trace("agent.guardrails.check_output") as span:
                blocked = await self.guardrails.check_output(
                    result.get("output", ""), {"session_id": client_id}
                )
                if blocked:
                    self.observation.log("warn", "Output rejected by guardrails")
                    return "Output rejected by guardrails."
                span.set_attribute("service.layer", "guardrails")
                span.set_attribute("service.function", "check_output")
                span.set_attribute("client.id", client_id)
                span.set_attribute("input", prompt_string)
                span.set_attribute("output", "Passed guardrail check." if allowed else "Fails guardrail check.")

        return result

    async def run(
        self,
        session_id: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        **llm_kwargs: Any,
    ) -> str:

        with self.observation.trace("agent.run") as span:
            span.set_attribute("service.layer", "agent")
            span.set_attribute("service.function", "run")
            span.set_attribute("client.id", session_id)
            self.observation.log("info", f"Starting agent run for session {session_id}")

            # 1. Create LLM session
            with self.observation.trace("agent.orchestration.create_session") as span:
                await self.llm.create_session(client_id=session_id, 
                    system_prompt=system_prompt
                    )
                span.set_attribute("service.layer", "orchestration")
                span.set_attribute("service.function", "create_session")
                span.set_attribute("client.id", session_id)

            # 4. Fetch augmentation tools for the LLM
            with self.observation.trace("agent.augmentation.show_tools") as span:
                await self.augmentation.tool_connect()
                tools = self.augmentation.show_tools()
                span.set_attribute("service.layer", "augmentation")
                span.set_attribute("service.function", "show_tools")
                span.set_attribute("client.id", session_id)
                span.set_attribute("output", tools)

            # Prompt block
            with self.observation.trace("agent.prompt_llm.prompt") as span:
                result = await self.prompt_llm(
                    client_id=session_id, 
                    prompt_string=user_prompt, 
                    max_tokens=max_tokens, 
                    tools=tools,
                    remember=True,
                    verbose=True,
                    )
                span.set_attribute("service.layer", "agent")
                span.set_attribute("service.function", "prompt_llm")
                span.set_attribute("client.id", session_id)
                span.set_attribute("client.input", user_prompt)
                span.set_attribute("tools", tools)
                span.set_attribute("output", result)
            
            # 6. If the LLM requested a tool call, validate and execute it
            if result.get("tool_calls",{}):
                self.observation.log(
                    "info", f"Tool call(s) requested: {[val['function']['name'] for val in result['tool_calls']]}"
                )
                with self.observation.trace("agent.augmentation.query_tools") as span:
                    tool_result = await self.augmentation.call_tools_for_llm_response(result['tool_calls'])
                    span.set_attribute("service.layer", "augmentation")
                    span.set_attribute("service.function", "query_tools")
                    span.set_attribute("client.id", session_id)
                    span.set_attribute("client.response", result['tool_calls'])

                # What does the validated LLM response look like?
                firecrawl_result = [val for val in tool_result['firecrawl_results'] if 'execution failed:' not in val][0]

                print("--- Evaluating Tool Call Response ---")

                with self.observation.trace("agent.evaluation.evaluate_tool_response") as span:
                    option_choices = [
                                    "Completely irrelevant to the user prompt",
                                    "Barely relevant to the user prompt",
                                    "Completely relevant to the user prompt",
                                ]
                    eval_result =  self.evaluation.evaluate(
                        state=json.dumps({
                            "system_prompt": system_prompt,
                            "user_prompt": user_prompt,
                            "tool_response": firecrawl_result,
                        }),
                        questions={
                            "relevance": QuestionSpec(type="noul", text="Is the tool response relevant to the user prompt?"),
                            "route": QuestionSpec(type="choice", text="Course of action?", options=["Use the response", "Discard the response"]),
                            "relevance_level": QuestionSpec(
                                type="score",
                                text="How relevant is the tool response?",
                                options=option_choices,
                            ),
                        }
                    )
                    # # pdb.set_trace()
                    # # print(f"Eval Response: {eval_result}")
                    # print(f"Eval Summary of tool call response:")
                    # print(
                    #     f"Tool call response is {'not ' if eval_result['relevance'] < 0.5 else ''}relevant to the prompt.\n"
                    #     f"You should {eval_result['route']}. "
                    #     f"The tool call response is also found to be {option_choices[round(eval_result['relevance_level'])]}"
                    # )
                    span.set_attribute("service.layer", "evaluation")
                    span.set_attribute("service.function", "evaluate_tool_response")
                    span.set_attribute("client.id", session_id)
                    span.set_attribute("client.input", user_prompt)
                    span.set_attribute("system.input", system_prompt)
                    span.set_attribute("tool.response", firecrawl_result)
                    span.set_attribute("eval.result", json.dumps({'Relevance': eval_result['relevance'],
                            'Route': eval_result['route'],
                            'Relevance Level': option_choices[round(eval_result['relevance_level'])]}))
                
                print("--- Generating Final Response to User Prompt ---")
                # Prompt block
                with self.observation.trace("agent.prompt_llm.response") as span:
                    result = await self.prompt_llm(
                        client_id=session_id, 
                        prompt_string=firecrawl_result, 
                        tools_response=['firecrawl_scrape'],
                        max_tokens=max_tokens, 
                        remember=True,
                        verbose=True,
                        **llm_kwargs)
                    span.set_attribute("service.layer", "agent")
                    span.set_attribute("service.function", "prompt_llm")
                    span.set_attribute("client.id", session_id)
                    span.set_attribute("client.input", firecrawl_result)
                    span.set_attribute("output", result)

            # 9. Cleanup
            with self.observation.trace("agent.orchestration.delete_session") as span:
                await self.llm.delete_session(session_id)
                span.set_attribute("service.layer", "orchestration")
                span.set_attribute("service.function", "delete_session")
                span.set_attribute("client.id", session_id)

            return result.get("output", "")
