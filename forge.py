"""Build, evaluate, optimize, and report a document-grounded agent."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from evalgen import generate_eval_set
from generator import generate_agent
from groundguard import check_requirements
from ingest import load_documents
from intake import intake
from llm import set_trace_path
from optimizer import optimize
from report import write_reports
from tools import select_tools

ROOT = Path(__file__).resolve().parent


def _trace(path: Path, stage: str, status: str, **details: Any) -> None:
    event = {"time": datetime.now(timezone.utc).isoformat(), "stage": stage, "status": status, **details}
    try:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


def _stage(trace_path: Path, name: str, action: Callable[[], Any], fallback: Callable[[Exception], Any]) -> Any:
    try:
        result = action()
        _trace(trace_path, name, "ok")
        return result
    except Exception as error:
        _trace(trace_path, name, "error", error=str(error))
        print(f"[{name}] error: {error}")
        try:
            result = fallback(error)
            _trace(trace_path, name, "fallback", error=str(error))
            return result
        except Exception as fallback_error:
            _trace(trace_path, name, "fallback_error", error=str(fallback_error))
            print(f"[{name}] fallback error: {fallback_error}")
            return None


def _safe_requirements(brief: str) -> dict[str, Any]:
    return {"scope": brief[:1000], "audience": "General users", "tone": "Clear and professional",
            "must_answer": [], "must_refuse": [], "tools_needed": [], "clarifying_questions": []}


def _empty_eval(path: Path, trace_path: Path, error: Exception) -> list[dict[str, Any]]:
    reason = f"eval set has 0 cases because the LLM failed: {error}"
    path.write_text(json.dumps({"cases": [], "shortfall": reason}, indent=2) + "\n", encoding="utf-8")
    _trace(trace_path, "evalgen", "short", generated=0, shortfall=24, reason=reason)
    return []


def _evalgen_shortfall(trace_path: Path) -> str | None:
    try:
        events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    except (OSError, json.JSONDecodeError):
        return None
    return next((event.get("reason") for event in reversed(events)
                 if event.get("stage") == "evalgen" and event.get("status") == "short"), None)


def _fallback_definition(chunks: list[dict[str, Any]], tools: list[dict[str, str]], output: Path) -> dict[str, Any]:
    system_prompt = (ROOT / "prompts" / "fallback_agent.md").read_text(encoding="utf-8").strip()
    definition = {"system_prompt": system_prompt,
                  "chunking": {"chunk_size": 800, "overlap": 120}, "retrieval": {"method": "bm25", "top_k": 5},
                  "temperature": 0.2, "knowledge_base": chunks, "tools": tools,
                  "output_contract": {"answer": "string", "citations": [{"doc": "string", "page": "integer"}], "refused": "boolean"}}
    output.write_text(yaml.safe_dump(definition, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return definition


def run_forge(brief: str, docs: str | Path, name: str, *, auto: bool = False) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).name).strip("._") or "run"
    output = ROOT / "runs" / safe_name
    output.mkdir(parents=True, exist_ok=True)
    trace = output / "trace.jsonl"
    trace.write_text("", encoding="utf-8")
    set_trace_path(trace)
    chunks = _stage(
        trace, "ingest", lambda: load_documents(docs, exclude_names={"brief.txt"}), lambda error: []
    ) or []
    requirements = _stage(trace, "intake", lambda: intake(brief, docs, auto=auto), lambda error: _safe_requirements(brief))
    if requirements is None:
        requirements = _safe_requirements(brief)
    grounded = _stage(trace, "groundguard", lambda: check_requirements(requirements, chunks),
                      lambda error: {**requirements, "ungrounded": [
                          {"topic": topic, "reason": "Grounding stage failed; refusing by default."}
                          for topic in requirements.get("must_answer", [])],
                          "must_refuse": list(dict.fromkeys([*requirements.get("must_refuse", []), *requirements.get("must_answer", [])]))})
    if grounded is None:
        grounded = requirements
    requirements_path = output / "requirements.json"
    requirements_path.write_text(json.dumps(grounded, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tools = _stage(trace, "tool_selection", lambda: select_tools(brief, chunks), lambda error: []) or []
    definition_path = output / "agent.yaml"
    definition = _stage(trace, "generate", lambda: generate_agent(
        grounded, chunks, output_path=definition_path, selected_tools=tools),
        lambda error: _fallback_definition(chunks, tools, definition_path))
    if definition is None:
        definition = _fallback_definition(chunks, tools, definition_path)
    cases_path = output / "eval_set.json"
    cases = _stage(trace, "evalgen", lambda: generate_eval_set(
        chunks, output_path=cases_path, requirements=grounded, trace_path=trace),
                   lambda error: _empty_eval(cases_path, trace, error)) or []
    optimized = _stage(trace, "optimize", lambda: optimize(
        definition, cases, chunks, output, trace_path=trace),
                       lambda error: {"definition": definition, "evaluation": {"score": 0.0, "outcomes": [], "failures": []}, "history": []})
    if optimized is None:
        optimized = {"definition": definition, "evaluation": {"score": 0.0, "outcomes": [], "failures": []}, "history": []}
    _trace(trace, "optimizer_iterations", "complete", iterations=optimized.get("history", []))
    _stage(trace, "report", lambda: write_reports(output, evaluation=optimized["evaluation"],
            history=optimized["history"], requirements=grounded, definition=optimized["definition"],
            evalgen_shortfall=_evalgen_shortfall(trace)),
            lambda error: (None, None))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", required=True)
    parser.add_argument("--docs", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--auto", action="store_true")
    args = parser.parse_args()
    run_dir = run_forge(args.brief, args.docs, args.name, auto=args.auto)
    print(f"Run artifacts: {run_dir}")


if __name__ == "__main__":
    main()