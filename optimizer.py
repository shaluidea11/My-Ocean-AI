"""Evaluate, classify, and apply one targeted agent fix per iteration."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from llm import json_call
from judge import score_case
from runner import run_agent

ROOT = Path(__file__).resolve().parent
MAX_ITERATIONS = 3
CATEGORIES = ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal")
WORD = re.compile(r"[a-z0-9]+")
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?%?(?!\w)")
STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "to", "of", "in", "on", "it", "this", "that", "from", "with", "as", "for", "i", "could", "cannot", "cant", "not", "find", "know", "enough", "information", "available", "source", "context", "answer", "unable"}


class RuleProposal(BaseModel):
    rule: str = "Answer only from supported evidence; otherwise refuse."


def _classify_failure(case: dict[str, Any], result: dict[str, Any], score: dict[str, Any]) -> tuple[str, str]:
    needs_refusal = case.get("type") == "out_of_scope" or case.get("must_refuse", False)
    if (needs_refusal and not score.get("refusal")) or (not needs_refusal and result.get("refused")):
        return "wrong_refusal", "Refusal behavior did not match the case requirement."

    expected = set(case.get("expected_docs", [case.get("expected_doc", "")])) - {""}
    retrieved = {chunk.get("doc", "") for chunk in result.get("retrieved_chunks", [])}
    if expected and not expected <= retrieved:
        return "retrieval_miss", "One or more expected documents were absent from retrieved top_k."

    answer = str(result.get("answer", ""))
    context = " ".join(str(chunk.get("text", "")) for chunk in result.get("retrieved_chunks", []))
    answer_numbers = set(NUMBER.findall(answer))
    context_numbers = set(NUMBER.findall(context))
    if answer_numbers - context_numbers:
        return "hallucination", "The answer contains a number absent from retrieved context."
    answer_words = set(WORD.findall(answer.casefold())) - STOP_WORDS
    context_words = set(WORD.findall(context.casefold())) - STOP_WORDS
    unsupported = answer_words - context_words
    if len(unsupported) >= 2 and len(unsupported) / max(1, len(answer_words)) >= 0.35:
        return "hallucination", "A substantial part of the answer is absent from retrieved context."
    return "prompt_defect", "Relevant context was available, but the answer, citation, or format failed evaluation."


def evaluate(
    definition: dict[str, Any], cases: list[dict[str, Any]], chunks: list[dict[str, Any]],
    trace_path: str | Path | None = None,
) -> dict[str, Any]:
    outcomes: list[dict[str, Any]] = []
    for index, case in enumerate(cases, 1):
        case_id = str(case.get("id", f"case_{index:02d}"))
        try:
            result = run_agent(definition, case.get("question", ""), chunks=chunks,
                               trace_path=trace_path)
        except Exception as error:
            result = {"answer": "", "citations": [], "refused": False, "retrieved_chunks": []}
            result["run_error"] = str(error)
        try:
            score = score_case(result, case)
        except Exception as error:
            score = {"passed": False, "grounded": False, "correct": False, "refusal": False}
            result["judge_error"] = str(error)
        category, reason = (None, "")
        if not score.get("passed"):
            category, reason = _classify_failure(case, result, score)
        outcomes.append({"case_id": case_id, "case": case, "result": result, "score": score,
                         "category": category, "reason": reason})
    failures = [item for item in outcomes if item["category"]]
    return {"score": (len(outcomes) - len(failures)) / max(1, len(outcomes)),
            "failures": failures, "outcomes": outcomes}


def _apply_fix(definition: dict[str, Any], category: str, failures: list[dict[str, Any]]) -> tuple[dict[str, Any], str, str]:
    changed = copy.deepcopy(definition)
    if category == "retrieval_miss":
        before = int(changed.get("retrieval", {}).get("top_k", 5))
        changed.setdefault("retrieval", {})["top_k"] = max(before + 1, before * 2)
        return changed, f"retrieval.top_k: {before} -> {changed['retrieval']['top_k']}", "Expected documents were missing from retrieved results."

    if category == "prompt_defect":
        template = (ROOT / "prompts" / "optimizer_prompt_rule.md").read_text(encoding="utf-8")
        cases = "\n".join(f"- {item['case_id']}: {item['reason']}" for item in failures[:8])
        prompt = template.replace("{{system_prompt}}", str(changed.get("system_prompt", ""))[:3000])
        prompt = prompt.replace("{{failures}}", cases)
        rule = json_call(prompt, RuleProposal).rule.strip().replace("\n", " ")[:300]
        rule = rule or "Answer directly, use the requested output format, and cite the supporting document."
        changed["system_prompt"] = (str(changed.get("system_prompt", "")).rstrip() + "\n" + rule).strip()
        return changed, f"appended one prompt rule: {rule}", "The context was available but answer quality or format failed."

    if category == "hallucination":
        rule = "Answer only from the retrieved context; if the context does not support an answer, refuse."
        if rule not in str(changed.get("system_prompt", "")):
            changed["system_prompt"] = (str(changed.get("system_prompt", "")).rstrip() + "\n" + rule).strip()
        temperature = float(changed.get("temperature", 0.2))
        changed["temperature"] = max(0.0, temperature - 0.1)
        return changed, f"added context-only rule; temperature: {temperature:g} -> {changed['temperature']:g}", "Answer content was not supported by retrieved context."

    refusal_needed = sum(
        item["case"].get("type") == "out_of_scope" or item["case"].get("must_refuse", False)
        for item in failures
    )
    answerable_refusals = len(failures) - refusal_needed
    rule = (
        "When retrieved evidence answers the question, answer it instead of refusing."
        if answerable_refusals >= refusal_needed
        else "Refuse questions that are outside scope or unsupported by retrieved evidence."
    )
    changed["system_prompt"] = (str(changed.get("system_prompt", "")).rstrip() + "\n" + rule).strip()
    return changed, f"appended refusal rule: {rule}", "Refusal behavior failed on one or more evaluation cases."


def _save_definition(path: Path, definition: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(definition, sort_keys=False, allow_unicode=True), encoding="utf-8")


def optimize(
    definition: dict[str, Any], cases: list[dict[str, Any]], chunks: list[dict[str, Any]],
    output_dir: str | Path, *, max_iterations: int = MAX_ITERATIONS,
    trace_path: str | Path | None = None,
) -> dict[str, Any]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    current = copy.deepcopy(definition)
    _save_definition(directory / "agent_v0.yaml", current)
    current_eval = evaluate(current, cases, chunks, trace_path)
    initial_score = current_eval["score"]
    history: list[dict[str, Any]] = []

    for iteration in range(1, min(MAX_ITERATIONS, max(0, max_iterations)) + 1):
        if current_eval["score"] >= 0.95 or not current_eval["failures"]:
            break
        counts = {category: sum(item["category"] == category for item in current_eval["failures"])
                  for category in CATEGORIES}
        largest = max(CATEGORIES, key=lambda category: counts[category])
        addressed = [item for item in current_eval["failures"] if item["category"] == largest]
        candidate, change, reason = _apply_fix(current, largest, addressed)
        _save_definition(directory / f"agent_v{iteration}.yaml", candidate)
        score_before = current_eval["score"]
        counts_before = counts
        candidate_eval = evaluate(candidate, cases, chunks, trace_path)
        reverted = candidate_eval["score"] < current_eval["score"]
        if not reverted:
            current, current_eval = candidate, candidate_eval
        history.append({
            "iteration": iteration, "category": largest, "change": change, "reason": reason,
            "failures_addressed": [item["case_id"] for item in addressed],
            "score_before": score_before,
            "score_after": candidate_eval["score"], "reverted": reverted,
            "category_failures_before": counts_before,
            "category_failures_after": {category: sum(item["category"] == category for item in (current_eval["failures"])) for category in CATEGORIES},
        })

    _save_definition(directory / "agent_final.yaml", current)
    (directory / "iteration_log.json").write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"definition": current, "evaluation": current_eval, "history": history}