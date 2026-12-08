"""
CLI entrypoint and REST API for the Agentic Baseline.

REST API (uvicorn agent.cli:app):
  GET    /health
  GET    /config
  GET    /system-prompt     POST /system-prompt  {system_prompt}
  GET    /user-prompt       POST /user-prompt    {user_prompt}
  GET    /session-id        POST /session-id     {session_id}
  GET    /provider          POST /provider       {provider: "local"|"bedrock"}
  POST   /run               {system_prompt?, user_prompt?, session_id?, provider?, max_tokens?}

CLI (typer):
  python -m agent.cli run --system-prompt "..." --user-prompt "..."
"""
import asyncio
import os
from typing import Optional, Any, Dict
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import typer
import uvicorn

from agent.wiring import build_agent_from_config
from agent.load_folder_yamls import load_folder_yamls, prune_to_matching_key

load_dotenv()

litellm_proxy_dns = os.getenv("LITELLM_PROXY_DNS", "http://litellm")
litellm_port = os.getenv("LITELLM_PORT", "4000")
# ---------------------------------------------------------------------------
# FastAPI REST app
# ---------------------------------------------------------------------------
api = FastAPI(title="Agentic Baseline", version="0.1.0")

# Request-scoped / default state
_state: Dict[str, Any] = {
    "system_prompt": os.getenv("SYSTEM_PROMPT", "You are a helpful assistant."),
    "user_prompt": os.getenv("USER_PROMPT", ""),
    "session_id": os.getenv("SESSION_ID", "default"),
    "provider": os.getenv("LLM_PROVIDER", "local"),
}


# ── Request / response models ──────────────────────────────────────────────

class PromptPayload(BaseModel):
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    session_id: Optional[str] = None
    provider: Optional[str] = None
    max_tokens: Optional[int] = None


class StringPayload(BaseModel):
    value: str


# ── Endpoints ──────────────────────────────────────────────────────────────

@api.get("/health")
async def health():
    provider = _state["provider"]
    info = {
        "status": "healthy",
        "provider": provider,
    }
    if provider == "local":
        info["litellm_proxy_url"] = f"{litellm_proxy_dns}:{litellm_port}"
        info["vllm_port"] = os.getenv("VLLM_PORT", "8002")
    else:
        info["bedrock_model_id"] = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0")
        info["aws_region"] = os.getenv("AWS_REGION", "us-east-1")
    return JSONResponse(status_code=200, content=info)


@api.get("/config")
async def config():
    cfg = {
        'augmentation': {'path': 'layers/augmentation', 'key': 'functions'},
        'orchestration': {'path': 'layers/orchestration', 'key': 'llm'},
        'memory': {'path': 'layers/memory', 'key': 'context'},
        'evaluation': {'path': 'layers/evaluation', 'key': 'test'},
        'guardrails': {'path': 'layers/guardrails', 'key': 'policy'},
        'agent': {'path': '', 'key': 'harness'},
    }
    agent_config = {}
    for key in cfg.keys():
        agent_config.update(load_folder_yamls(cfg.get(key, None)))
    return JSONResponse(status_code=200, content=agent_config)


@api.get("/system-prompt")
async def get_system_prompt():
    return {"system_prompt": _state["system_prompt"]}


@api.post("/system-prompt")
async def set_system_prompt(payload: StringPayload):
    _state["system_prompt"] = payload.value
    return {"system_prompt": _state["system_prompt"]}


@api.get("/user-prompt")
async def get_user_prompt():
    return {"user_prompt": _state["user_prompt"]}


@api.post("/user-prompt")
async def set_user_prompt(payload: StringPayload):
    _state["user_prompt"] = payload.value
    return {"user_prompt": _state["user_prompt"]}


@api.get("/session-id")
async def get_session_id():
    return {"session_id": _state["session_id"]}


@api.post("/session-id")
async def set_session_id(payload: StringPayload):
    _state["session_id"] = payload.value
    return {"session_id": _state["session_id"]}


@api.get("/provider")
async def get_provider():
    return {"provider": _state["provider"]}


@api.post("/provider")
async def set_provider(payload: StringPayload):
    provider = payload.value
    if provider not in ("local", "bedrock"):
        raise HTTPException(status_code=400, detail="provider must be 'local' or 'bedrock'")
    _state["provider"] = provider
    return {"provider": _state["provider"]}


@api.post("/run")
async def run_agent(payload: PromptPayload):
    system_prompt = payload.system_prompt or _state["system_prompt"]
    user_prompt = payload.user_prompt or _state["user_prompt"]
    session_id = payload.session_id or _state["session_id"]
    provider = payload.provider or _state["provider"]

    if provider not in ("local", "bedrock"):
        raise HTTPException(status_code=400, detail="provider must be 'local' or 'bedrock'")

    cfg = {
        'augmentation': {'path': 'layers/augmentation', 'key': 'functions'},
        'orchestration': {'path': 'layers/orchestration', 'key': 'llm'},
        'memory': {'path': 'layers/memory', 'key': 'context'},
        'evaluation': {'path': 'layers/evaluation', 'key': 'test'},
        'guardrails': {'path': 'layers/guardrails', 'key': 'policy'},
        'agent': {'path': '', 'key': 'harness'},
    }
    agent_config = {}
    for key in cfg.keys():
        agent_config.update(load_folder_yamls(cfg.get(key, None)))

    agent = build_agent_from_config(
        agent_config,
        provider=provider,
        litellm_proxy_url = f"{litellm_proxy_dns}:{litellm_port}",
        bedrock_model_id=os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0"),
        aws_region=os.getenv("AWS_REGION", "us-east-1"),
    )

    result = await agent.run(
        session_id=session_id,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=payload.max_tokens,
    )

    return JSONResponse(
        status_code=200,
        content={
            "output": result,
            "session_id": session_id,
            "provider": provider,
        },
    )


# ---------------------------------------------------------------------------
# Typer CLI fallback
# ---------------------------------------------------------------------------
cli_app = typer.Typer(help="Agentic Baseline CLI")


@cli_app.command()
def run(
    system_prompt: str = typer.Option(..., help="System prompt for the agent"),
    user_prompt: str = typer.Option(..., help="User prompt to process"),
    session_id: str = typer.Option("default", help="Session identifier"),
    provider: str = typer.Option("local", help="LLM provider: local | bedrock"),
) -> None:
    cfg = {
        'augmentation': {'path': 'layers/augmentation', 'key': 'functions'},
        'orchestration': {'path': 'layers/orchestration', 'key': 'llm'},
        'memory': {'path': 'layers/memory', 'key': 'context'},
        'evaluation': {'path': 'layers/evaluation', 'key': 'test'},
        'guardrails': {'path': 'layers/guardrails', 'key': 'policy'},
        'agent': {'path': '', 'key': 'harness'},
    }
    agent_config = {}
    for key in cfg.keys():
        agent_config.update(load_folder_yamls(cfg.get(key, None)))

    agent = build_agent_from_config(
        agent_config,
        provider=provider,
        litellm_proxy_url = f"{litellm_proxy_dns}:{litellm_port}",
        bedrock_model_id=os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0"),
        aws_region=os.getenv("AWS_REGION", "us-east-1"),
    )
    result = asyncio.run(agent.run(session_id=session_id,
                                   system_prompt=system_prompt,
                                   user_prompt=user_prompt))
    print(result)


# ---------------------------------------------------------------------------
# Entrypoint: uvicorn by default; `python -m agent.cli run ...` uses typer
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        # Typer CLI mode
        cli_app()
    else:
        # REST API mode
        port = int(os.getenv("AGENT_API_PORT", "8001"))
        uvicorn.run("agent.cli:api", host="0.0.0.0", port=port, log_level="info")