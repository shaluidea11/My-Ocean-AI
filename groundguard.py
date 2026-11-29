"""Flag brief topics that cannot be supported by retrieved document evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from llm import json_call
from retriever import BM25Retriever, tokenize

ROOT = Path(__file__).resolve().parent
QUERY_STOP_WORDS = {
    "a", "an", "and", "are", "be", "can", "could", "do", "does", "for", "from",
    "check", "employee", "employees", "how", "in", "is", "it", "of", "on", "or",
    "part", "parts", "shore", "should", "specific", "staff", "stock", "the", "to", "what",
    "when", "where", "which", "who", "why", "with",
}


class GroundingCheck(BaseModel):
    supported: bool = False
    reason: str = "No verifiable evidence was found."


def check_requirements(
    requirements: dict[str, Any], chunks: list[dict[str, Any]], *, top_k: int = 3
) -> dict[str, Any]:
    result = dict(requirements)
    retriever = BM25Retriever(chunks)
    template = (ROOT / "prompts" / "groundguard.md").read_text(encoding="utf-8")
    ungrounded: list[dict[str, str]] = []
    supported_topics: list[str] = []

    for topic in result.get("must_answer", []):
        evidence = retriever.retrieve(topic, top_k=top_k)
        key_terms = set(tokenize(topic)) - QUERY_STOP_WORDS
        score_threshold = evidence[0].get("score", 0.0) - 0.05 if evidence else 0.0
        matched_terms = {
            term
            for item in evidence
            if item.get("score", 0.0) >= score_threshold
            for term in key_terms.intersection(tokenize(item.get("text", "")))
        }
        if len(matched_terms) >= 2:
            supported_topics.append(topic)
            continue
        if not matched_terms:
            ungrounded.append({
                "topic": topic,
                "reason": "No key topic terms matched the top retrieved evidence.",
            })
            continue
        context = "\n".join(
            f"[{item['doc']} p.{item['page']}] {item['text']}" for item in evidence
        )[:5000]
        prompt = template.replace("{{topic}}", topic[:1000]).replace("{{evidence}}", context)
        check = json_call(prompt, GroundingCheck)
        if check.supported and evidence:
            supported_topics.append(topic)
        else:
            ungrounded.append({"topic": topic, "reason": check.reason})

    result["must_answer"] = supported_topics
    result["ungrounded"] = ungrounded
    result["must_refuse"] = list(dict.fromkeys(
        [*result.get("must_refuse", []), *(item["topic"] for item in ungrounded)]
    ))
    return result