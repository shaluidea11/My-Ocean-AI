"""Turn a brief and document set into bounded agent requirements."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ingest import load_documents
from llm import json_call

ROOT = Path(__file__).resolve().parent


class IntakeResult(BaseModel):
    scope: str = ""
    audience: str = "General users"
    tone: str = "Clear and professional"
    must_answer: list[str] = Field(default_factory=list)
    must_refuse: list[str] = Field(default_factory=list)
    tools_needed: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)


def intake(brief: str, docs: str | Path, *, auto: bool = False) -> dict[str, Any]:
    chunks = load_documents(docs, exclude_names={"brief.txt"})
    excerpts = "\n".join(
        f"[{chunk['doc']} p.{chunk['page']}] {chunk['text']}" for chunk in chunks[:20]
    )[:8000]
    template = (ROOT / "prompts" / "intake.md").read_text(encoding="utf-8")
    prompt = template.replace("{{brief}}", brief[:4000]).replace("{{docs}}", excerpts)
    prompt = prompt.replace("{{mode}}", "Use defaults and ask no questions." if auto else "Ask at most five useful questions.")
    result = json_call(prompt, IntakeResult)
    requirements = result.model_dump() if hasattr(result, "model_dump") else result.dict()
    requirements["must_answer"] = requirements["must_answer"][:20]
    explicit_topics = re.findall(
        r"\b(?:including|check|checking)\s+([^.;]+)", brief, flags=re.IGNORECASE
    )
    known_topics = {item.casefold() for item in requirements["must_answer"]}
    for topic in explicit_topics:
        normalized = topic.strip().rstrip(",")
        if normalized and normalized.casefold() not in known_topics:
            requirements["must_answer"].append(normalized[:300])
            known_topics.add(normalized.casefold())
    requirements["must_answer"] = requirements["must_answer"][:20]
    requirements["must_refuse"] = requirements["must_refuse"][:20]
    requirements["tools_needed"] = requirements["tools_needed"][:10]
    requirements["clarifying_questions"] = [] if auto else requirements["clarifying_questions"][:5]
    return requirements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", required=True)
    parser.add_argument("--docs", required=True)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = intake(args.brief, args.docs, auto=args.auto)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()