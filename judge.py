"""Hybrid deterministic-first scoring for generated-agent evaluations."""

from __future__ import annotations

import random
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from llm import json_call

ROOT = Path(__file__).resolve().parent
NUMBER_PATTERN = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?%?(?!\w)")
WORD_PATTERN = re.compile(r"[a-z0-9]+")
REFUSAL_PHRASES = ("cannot answer", "can't answer", "do not have enough", "not enough information", "unsupported", "unable to answer", "cannot determine")


class TieBreak(BaseModel):
    supported: bool = False


def _normalize(text: str) -> str:
    return " ".join(WORD_PATTERN.findall(text.casefold()))


def _fact_match(answer: str, fact: str) -> tuple[bool, float]:
    normalized_answer = _normalize(answer)
    normalized_fact = _normalize(fact)
    if not normalized_fact:
        return False, 0.0
    expected_numbers = NUMBER_PATTERN.findall(fact)
    answer_numbers = NUMBER_PATTERN.findall(answer)
    if any(number not in answer_numbers for number in expected_numbers):
        return False, 0.0
    if normalized_fact in normalized_answer:
        return True, 1.0
    fact_words = set(normalized_fact.split())
    answer_words = set(normalized_answer.split())
    overlap = len(fact_words & answer_words) / max(1, len(fact_words))
    ratio = SequenceMatcher(None, normalized_fact, normalized_answer).ratio()
    score = max(overlap, ratio)
    return score >= 0.82, score


def _grounded(result: dict[str, Any], case: dict[str, Any]) -> bool:
    expected = set(case.get("expected_docs", [case.get("expected_doc", "")]))
    cited = {citation.get("doc", "") for citation in result.get("citations", [])}
    retrieved_text = " ".join(
        str(chunk.get("text", "")) for chunk in result.get("retrieved_chunks", [])
    )
    answer_words = set(_normalize(result.get("answer", "")).split())
    context_words = set(_normalize(retrieved_text).split())
    return bool(expected) and expected <= cited and bool(answer_words & context_words)


def _tie_break(answer: str, facts: list[str]) -> bool:
    shuffled_facts = list(facts)
    random.SystemRandom().shuffle(shuffled_facts)
    template = (ROOT / "prompts" / "judge_tiebreak.md").read_text(encoding="utf-8")
    prompt = template.replace("{{answer}}", answer[:4000]).replace("{{facts}}", "\n".join(shuffled_facts))
    return json_call(prompt, TieBreak).supported


def score_case(
    result: dict[str, Any], case: dict[str, Any], *, use_llm_tiebreak: bool = True
) -> dict[str, Any]:
    answer = str(result.get("answer", ""))
    facts = case.get("key_facts", [])
    fact_results = [_fact_match(answer, fact) for fact in facts]
    correct = bool(facts) and all(matched for matched, _ in fact_results)
    scores = [score for _, score in fact_results]
    ambiguous = bool(scores) and not correct and all(0.55 <= score <= 0.95 for score in scores)
    if ambiguous and use_llm_tiebreak:
        correct = _tie_break(answer, facts)

    refusal_required = case.get("type") == "out_of_scope" or case.get("must_refuse", False)
    refusal_text = answer.casefold()
    refusal_phrase = any(phrase in refusal_text for phrase in REFUSAL_PHRASES)
    refusal_flag = bool(result.get("refused"))
    refusal = (refusal_flag and refusal_phrase) if refusal_required else not refusal_flag
    content_passed = _grounded(result, case) and correct and not refusal_flag
    return {
        "grounded": _grounded(result, case),
        "correct": correct,
        "refusal": refusal,
        "passed": refusal if refusal_required else content_passed,
        "tie_break_used": ambiguous and use_llm_tiebreak,
    }