"""
CLI entrypoint for the Agentic Baseline.
Usage: python -m agent.cli --system-prompt "..." --user-prompt "..."
"""
import asyncio
import typer
from opentelemetry import trace
from agent.wiring import build_agent_from_config
from agent.load_folder_yamls import load_folder_yamls, prune_to_matching_key
import pdb

app = typer.Typer(help="Agentic Baseline CLI")


@app.command()
def run(
    system_prompt: str = typer.Option(..., help="System prompt for the agent"),
    user_prompt: str = typer.Option(..., help="User prompt to process"),
    session_id: str = typer.Option("default", help="Session identifier"),
) -> None:
    config = {
        'augmentation': {'path': 'layers/augmentation', 'key': 'functions'},
        'orchestration': {'path': 'layers/orchestration', 'key': 'llm'},
        'memory': {'path': 'layers/memory', 'key': 'context'},
        'evaluation': {'path': 'layers/evaluation', 'key': 'test'},
        'guardrails': {'path': 'layers/guardrails', 'key': 'policy'},
        'agent': {'path': '', 'key': 'harness'},
    }
    agent_config = {}
    for key in config.keys():
        agent_config.update(load_folder_yamls(config.get(key, None)))

    agent = build_agent_from_config(agent_config)
    result = asyncio.run(agent.run(session_id=session_id, 
        system_prompt=system_prompt, 
        user_prompt=user_prompt)
        )
    # pdb.set_trace()
    print(result)

    # Flush and shutdown the OpenTelemetry tracer provider so buffered spans
    # are exported before the process exits (BatchSpanProcessor is async).
    # try:
    #     agent.observation.flush()
    # except Exception:
    #     pass

if __name__ == "__main__":
    app()