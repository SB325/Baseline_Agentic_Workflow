"""
CLI entrypoint and REST API for the Agentic Baseline.

REST API (uvicorn agent.cli:app):
  GET    /agent/health
  GET    /config
  POST   /run               {system_prompt, user_prompt, session_id, provider?, max_tokens?}

CLI (typer):
  python -m agent.cli run --system-prompt "..." --user-prompt "..."
"""
import asyncio
import os
from typing import Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import typer
import uvicorn

from agent.wiring import build_agent_from_config
from agent.load_folder_yamls import load_folder_yamls

load_dotenv()

litellm_proxy_dns = os.getenv("LITELLM_PROXY_DNS", "http://litellm")
litellm_port = os.getenv("LITELLM_PORT", "4000")
# ---------------------------------------------------------------------------
# FastAPI REST app
# ---------------------------------------------------------------------------
api = FastAPI(title="Agentic Baseline", version="0.1.0")


# ── Request / response models ──────────────────────────────────────────────

class PromptPayload(BaseModel):
    system_prompt: str
    user_prompt: str
    session_id: str
    provider: Optional[str] = "local"
    max_tokens: Optional[int] = None


# ── Endpoints ──────────────────────────────────────────────────────────────

@api.get("/agent/health")
async def health():
    provider = os.getenv("LLM_PROVIDER", "local")
    info = {
        "status": "healthy",
        "service": "agentic-baseline",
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


@api.post("/run")
async def run_agent(payload: PromptPayload):
    provider = payload.provider or "local"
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
        litellm_proxy_url=f"{litellm_proxy_dns}:{litellm_port}",
        bedrock_model_id=os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0"),
        aws_region=os.getenv("AWS_REGION", "us-east-1"),
    )

    result = await agent.run(
        session_id=payload.session_id,
        system_prompt=payload.system_prompt,
        user_prompt=payload.user_prompt,
        max_tokens=payload.max_tokens,
    )

    return JSONResponse(
        status_code=200,
        content={
            "output": result,
            "session_id": payload.session_id,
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
# Entrypoint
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