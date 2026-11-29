"""Run generated agents from YAML definitions or directly from Python."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

import yaml
from pydantic import BaseModel, Field

from ingest import load_documents
from llm import call, json_call
from retriever import BM25Retriever, tokenize
from tools import TOOL_FUNCTIONS, TOOL_REGISTRY

ROOT = Path(__file__).resolve().parent


class Citation(BaseModel):
    doc: str
    page: int


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AgentTurn(BaseModel):
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ToolPlan(BaseModel):
    tool_calls: list[ToolCall] = Field(default_factory=list)


REFUSAL_PHRASES = (
    "cannot answer", "can't answer", "do not have enough", "not enough information",
    "unsupported", "unable to answer", "cannot determine",
)


def _chunks_for(defn: dict[str, Any], chunks: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if chunks is not None:
        return chunks
    stored = defn.get("knowledge_base", [])
    if stored:
        return stored
    docs_path = defn.get("docs_path") or defn.get("documents_path")
    if docs_path:
        path = Path(docs_path)
        if not path.is_absolute():
            path = Path(defn.get("_definition_dir", ".")) / path
        return load_documents(path)
    return []


def _enabled_tools(defn: dict[str, Any]) -> dict[str, Any]:
    configured = defn.get("tools", [])
    names = {
        item if isinstance(item, str) else item.get("name")
        for item in configured
        if isinstance(item, (str, dict))
    }
    return {name: TOOL_FUNCTIONS[name] for name in names if name in TOOL_FUNCTIONS}


def _render_prompt(
    defn: dict[str, Any],
    question: str,
    retrieved: list[dict[str, Any]],
    enabled: dict[str, Any],
    tool_results: list[dict[str, Any]] | None = None,
) -> str:
    template = (ROOT / "prompts" / "runner.md").read_text(encoding="utf-8")
    context = "\n".join(
        f"[{item.get('doc', '')} p.{item.get('page', '')}] {item.get('text', '')}"
        for item in retrieved
    )[:8000]
    return (
        template.replace("{{system_prompt}}", str(defn.get("system_prompt", ""))[:4000])
        .replace("{{question}}", question[:3000])
        .replace("{{context}}", context)
        .replace("{{tools}}", json.dumps([
            {"name": name, "description": TOOL_REGISTRY[name]["description"],
             "parameters": str(inspect.signature(function))}
            for name, function in enabled.items()
        ]))
        .replace("{{tool_results}}", json.dumps(tool_results or [], ensure_ascii=False)[:4000])
    )


def _render_tool_prompt(
    question: str, retrieved: list[dict[str, Any]], enabled: dict[str, Any]
) -> str:
    template = (ROOT / "prompts" / "tool_plan.md").read_text(encoding="utf-8")
    context = "\n".join(
        f"[{item.get('doc', '')} p.{item.get('page', '')}] {item.get('text', '')}"
        for item in retrieved
    )[:8000]
    tools = [
        {"name": name, "description": TOOL_REGISTRY[name]["description"],
         "parameters": str(inspect.signature(function))}
        for name, function in enabled.items()
    ]
    return (
        template.replace("{{question}}", question[:3000])
        .replace("{{context}}", context)
        .replace("{{tools}}", json.dumps(tools, ensure_ascii=False))
    )


def _log_empty_answer(trace_path: str | Path | None, question: str) -> None:
    event = {
        "time": datetime.now(timezone.utc).isoformat(),
        "stage": "runner",
        "status": "warning",
        "warning": "empty_answer_after_retry",
        "question": question[:1000],
    }
    if trace_path is not None:
        try:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            return
        except OSError:
            pass
    logging.getLogger(__name__).warning("LLM returned an empty answer twice: %s", question[:300])


def run_agent(
    defn: dict[str, Any], question: str, *, chunks: list[dict[str, Any]] | None = None,
    trace_path: str | Path | None = None,
) -> dict[str, Any]:
    """Answer one question, returning contract fields plus retrieved chunks."""
    documents = _chunks_for(defn, chunks)
    retrieval = defn.get("retrieval", {})
    top_k = max(1, int(retrieval.get("top_k", 5)))
    retrieved = BM25Retriever(documents).retrieve(question, top_k=top_k)
    enabled = _enabled_tools(defn)
    temperature = float(defn.get("temperature", 0.0))
    tool_results: list[dict[str, Any]] = []
    if enabled:
        plan = json_call(
            _render_tool_prompt(question, retrieved, enabled), ToolPlan, temperature=temperature
        )
        for request in plan.tool_calls:
            function = enabled.get(request.name)
            if function is None:
                continue
            try:
                result = function(**request.arguments)
                tool_results.append({"name": request.name, "result": result})
            except Exception as error:
                tool_results.append({"name": request.name, "error": str(error)[:500]})

    prompt = _render_prompt(defn, question, retrieved, {}, tool_results)
    answer = ""
    for attempt in range(2):
        answer = call(prompt, temperature=temperature)
        if answer.strip():
            break
        if attempt == 1:
            _log_empty_answer(trace_path, question)

    answer_tokens = set(tokenize(answer))
    overlapping = [
        chunk for chunk in retrieved
        if len(answer_tokens.intersection(tokenize(chunk.get("text", "")))) >= 2
    ]
    cited_chunks = (overlapping or retrieved[:1])[:2]
    citations = list(dict.fromkeys(
        (str(chunk.get("doc", "")), int(chunk.get("page", 1)))
        for chunk in cited_chunks if chunk.get("doc")
    ))
    return {
        "answer": answer.strip(),
        "citations": [{"doc": doc, "page": page} for doc, page in citations],
        "refused": any(phrase in answer.casefold() for phrase in REFUSAL_PHRASES),
        "retrieved_chunks": retrieved,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("definition", type=Path)
    args = parser.parse_args()
    with args.definition.open(encoding="utf-8") as stream:
        defn = yaml.safe_load(stream) or {}
    defn["_definition_dir"] = str(args.definition.resolve().parent)
    defn["_trace_path"] = str(args.definition.resolve().parent / "trace.jsonl")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            result = run_agent(defn, question, trace_path=defn.get("_trace_path"))
            print(f"Agent: {result['answer']}")
            if result["citations"]:
                print(f"Citations: {json.dumps(result['citations'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()