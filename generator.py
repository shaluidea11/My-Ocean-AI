"""Generate a compact agent YAML definition from validated requirements."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from llm import json_call
from tools import select_tools

ROOT = Path(__file__).resolve().parent


class SystemPrompt(BaseModel):
    system_prompt: str


def generate_agent(
    requirements: dict[str, Any],
    chunks: list[dict[str, Any]] | None = None,
    *,
    output_path: str | Path = "agent.yaml",
    selected_tools: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    selection_context = "\n".join(
        str(requirements.get(field, "")) for field in ("scope", "must_answer", "tools_needed")
    )
    tools = selected_tools if selected_tools is not None else select_tools(selection_context, chunks)
    template = (ROOT / "prompts" / "generator.md").read_text(encoding="utf-8")
    prompt = template.replace("{{requirements}}", str(requirements))
    generated = json_call(prompt, SystemPrompt)
    definition = {
        "system_prompt": generated.system_prompt,
        "chunking": {"chunk_size": 800, "overlap": 120},
        "retrieval": {"method": "bm25", "top_k": 5},
        "temperature": 0.2,
        "knowledge_base": chunks or [],
        "tools": tools,
        "output_contract": {
            "answer": "string",
            "citations": [{"doc": "string", "page": "integer"}],
            "refused": "boolean",
        },
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(definition, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return definition