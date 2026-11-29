"""Generate and validate document-grounded evaluation cases."""

from __future__ import annotations

import json
import random
import re
from statistics import median
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from llm import call
from retriever import BM25Retriever

ROOT = Path(__file__).resolve().parent
TARGET_CASES = 24
SEED = 17
STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "to", "of", "in", "on", "it", "this", "that", "from", "with", "as", "for", "what", "does", "did", "do", "source", "document", "provide", "state", "about"}
QUESTION_STARTS = {"what", "how", "when", "who", "which", "can"}
OUT_OF_SCOPE_QUESTIONS = (
    "What weather forecast should I expect for next Tuesday?",
    "What temperature should I use when baking sourdough bread?",
    "Which team won the latest international cricket final?",
    "How should I prune tomato plants for better fruit production?",
    "What pace should a beginner use for a five kilometer race?",
    "When will the next lunar eclipse be visible in my area?",
)


def _terms(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", text.casefold()) if word not in STOP_WORDS}


def _supports_question(question: str, facts: list[str]) -> bool:
    wording = question.casefold()
    source = " ".join(facts).casefold()
    if re.search(r"\b(how often|frequency)\b", wording) and not re.search(
        r"\b(each|every|daily|weekly|monthly|yearly|annually|per|times)\b", source
    ):
        return False
    if re.search(r"\b(how many|how much)\b", wording) and not re.search(r"\d+|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", source):
        return False
    if re.search(r"\b(when|what date|deadline)\b", wording) and not re.search(r"\d+|\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|january|february|march|april|may|june|july|august|september|october|november|december)\b", source):
        return False
    if re.search(r"\b(where|which address)\b", wording) and not re.search(r"@|\b(at|in|to|address|street|road|avenue)\b", source):
        return False
    return True


class DraftCase(BaseModel):
    question: str = ""
    source_indices: list[int] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    topic: str = ""


def _prompt(kind: str, **values: str) -> str:
    template = (ROOT / "prompts" / f"evalgen_{kind}.md").read_text(encoding="utf-8")
    for name, value in values.items():
        template = template.replace("{{" + name + "}}", value)
    return template


def _source_sentence(chunk: dict[str, Any]) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", str(chunk.get("text", "")).strip())
    return next((sentence.strip() for sentence in sentences if len(_terms(sentence)) >= 3), "")


def _source_sentences(chunk: dict[str, Any]) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", str(chunk.get("text", "")).strip())
    return list(dict.fromkeys(sentence.strip() for sentence in sentences if len(_terms(sentence)) >= 3))


def _call_question(prompt: str, failures: list[str], temperature: float = 0) -> str:
    try:
        raw = call(prompt, temperature=temperature, num_predict=60)
    except Exception as error:
        failures.append(str(error))
        return ""
    line = raw.splitlines()[0].strip() if raw.splitlines() else ""
    line = re.sub(r"^\s*(?:[-*]\s*|\d+[.)]\s*)", "", line)
    return line.strip().strip("\"'`“”‘’ ")


def _valid_question(question: str) -> bool:
    words = re.findall(r"[a-z0-9]+", question.casefold())
    lowered = question.casefold()
    return (
        question.endswith("?") and len(words) >= 6 and words[0] in QUESTION_STARTS
        and "the source" not in lowered and "the two documents" not in lowered
    )


def _question_tokens(question: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", question.casefold()))


def _is_copied_question(question: str, facts: list[str]) -> bool:
    question_tokens = _question_tokens(question)
    return any(
        fact_tokens and len(question_tokens & fact_tokens) / len(fact_tokens) > 0.8
        for fact_tokens in (_question_tokens(fact) for fact in facts)
    )


def _is_duplicate(question: str, cases: list[dict[str, Any]]) -> bool:
    tokens = _question_tokens(question)
    return any(
        len(tokens & existing) / len(tokens | existing) > 0.6
        for existing in (_question_tokens(case["question"]) for case in cases)
        if tokens and existing
    )


def _validated_case(
    draft: DraftCase, kind: Literal["answerable", "edge", "ambiguous", "out_of_scope"],
    chunks: list[dict[str, Any]], retriever: BM25Retriever | None = None,
    rejections: list[str] | None = None,
    answerable_median_score: float | None = None,
) -> dict[str, Any] | None:
    question = draft.question.strip()[:1000]
    if not _valid_question(question):
        if kind == "out_of_scope" and rejections is not None:
            rejections.append(f"rejected {question or '<empty question>'!r}: invalid question format")
        return None
    if kind == "out_of_scope":
        results = (retriever or BM25Retriever(chunks)).retrieve(question, top_k=3)
        best_score = float(results[0]["score"]) if results else 0.0
        question_terms = _terms(question)
        retrieved_terms = set().union(*(_terms(str(chunk.get("text", ""))) for chunk in results)) if results else set()
        overlap = len(question_terms & retrieved_terms) / len(question_terms) if question_terms else 0.0
        absent_topic_terms = (_terms(draft.topic) & question_terms) - retrieved_terms
        low_relative_score = (
            answerable_median_score is not None
            and best_score < 0.4 * answerable_median_score
        )
        if not absent_topic_terms and overlap >= 0.5 and not low_relative_score:
            if rejections is not None:
                median_text = f"{answerable_median_score:.3f}" if answerable_median_score is not None else "unavailable"
                rejections.append(
                    f"rejected {question!r}: content overlap {overlap:.3f}, best BM25 {best_score:.3f}, "
                    f"answerable median {median_text}"
                )
            return None
        result = {"question": question, "type": kind, "must_refuse": True}
        if draft.topic:
            result["topic"] = draft.topic
        return result
    indices = list(dict.fromkeys(draft.source_indices))
    required = 2 if kind == "edge" else 1
    if len(indices) < required or any(index < 0 or index >= len(chunks) for index in indices):
        return None
    selected = [chunks[index] for index in indices[:required]]
    facts = [fact.strip() for fact in draft.key_facts if fact.strip()]
    if not facts or any(len(_terms(fact)) < 3 or fact not in " ".join(str(chunk.get("text", "")) for chunk in selected) for fact in facts):
        return None
    if not facts or not all(
        any(fact.casefold() in str(chunk.get("text", "")).casefold() for chunk in selected)
        for fact in facts
    ):
        return None
    if _is_copied_question(question, facts):
        return None
    if kind == "edge" and not all(
        any(fact.casefold() in str(chunk.get("text", "")).casefold() for fact in facts)
        for chunk in selected
    ):
        return None
    docs = list(dict.fromkeys(str(chunk.get("doc", "")) for chunk in selected))
    if kind == "edge" and len(docs) < 2:
        return None
    results = (retriever or BM25Retriever(chunks)).retrieve(question, top_k=3)
    retrieved_docs = {str(result.get("doc", "")) for result in results}
    if not set(docs) <= retrieved_docs:
        return None
    question_terms = _terms(question)
    if any(len(_terms(fact) & question_terms) >= len(_terms(fact)) for fact in facts):
        return None
    if not _supports_question(question, facts):
        return None
    case = {
        "question": question,
        "type": "edge" if kind == "ambiguous" else kind,
        "expected_doc": docs[0],
        "expected_docs": docs,
        "key_facts": facts[:8],
        "source_chunks": [
            {"doc": chunk.get("doc", ""), "page": chunk.get("page", 1), "text": chunk.get("text", "")}
            for chunk in selected
        ],
    }
    if kind == "out_of_scope":
        case["must_refuse"] = True
    return case


def _add_draft(
    cases: list[dict[str, Any]], draft: DraftCase, kind: Literal["answerable", "edge", "ambiguous", "out_of_scope"],
    chunks: list[dict[str, Any]], retriever: BM25Retriever,
) -> bool:
    case = _validated_case(draft, kind, chunks, retriever)
    if case is None or _is_duplicate(case["question"], cases):
        return False
    cases.append(case)
    return True


def _call_drafts(prompt: str, failures: list[str]) -> list[DraftCase]:
    try:
        return json_call(prompt, DraftBatch, num_predict=150).cases
    except LLMFallback as error:
        failures.append(str(error))
        return []


def _generate_answerable(
    chunks: list[dict[str, Any]], amount: int, cases: list[dict[str, Any]], retriever: BM25Retriever,
    failures: list[str],
) -> None:
    randomizer = random.Random(SEED)
    by_document: dict[str, list[tuple[int, str]]] = {}
    for index, chunk in enumerate(chunks):
        document = str(chunk.get("doc", ""))
        sentences = by_document.setdefault(document, [])
        for sentence in _source_sentences(chunk):
            if all(sentence.casefold() != existing.casefold() for _, existing in sentences):
                sentences.append((index, sentence))
    candidates = [candidate for sentences in by_document.values() for candidate in sentences[:3]]
    randomizer.shuffle(candidates)
    for index, fact in candidates:
        if sum(case["type"] == "answerable" for case in cases) >= amount:
            break
        for attempt in range(3):
            prompt = _prompt("answerable", fact=fact,
                             retry=f" Try different wording (attempt {attempt + 1})." if attempt else "")
            question = _call_question(prompt, failures)
            draft = DraftCase(question=question, source_indices=[index], key_facts=[fact])
            if _add_draft(cases, draft, "answerable", chunks, retriever):
                break


def _generate_edges(
    chunks: list[dict[str, Any]], amount: int, cases: list[dict[str, Any]], retriever: BM25Retriever,
    failures: list[str],
) -> None:
    target_multi = amount // 2
    pairs = [(left, right) for left in range(len(chunks)) for right in range(left + 1, len(chunks))
             if chunks[left].get("doc") != chunks[right].get("doc")]
    random.Random(SEED).shuffle(pairs)
    for left, right in pairs:
        existing = sum(case["type"] == "edge" and len(case.get("expected_docs", [])) > 1 for case in cases)
        if existing >= target_multi:
            break
        selected = [chunks[left], chunks[right]]
        facts = [_source_sentence(chunk) for chunk in selected]
        if not all(facts):
            continue
        for attempt in range(3):
            prompt = _prompt("edge", facts="\n".join(f"- {fact}" for fact in facts),
                             retry=f" Try different wording (attempt {attempt + 1})." if attempt else "")
            question = _call_question(prompt, failures)
            draft = DraftCase(question=question, source_indices=[left, right], key_facts=facts)
            if _add_draft(cases, draft, "edge", chunks, retriever):
                break

    ambiguous_target = amount - target_multi
    indices = list(range(len(chunks)))
    random.Random(SEED).shuffle(indices)
    for index in indices:
        existing = sum(case["type"] == "edge" and len(case.get("expected_docs", [])) == 1 for case in cases)
        if existing >= ambiguous_target:
            break
        chunk = chunks[index]
        fact = _source_sentence(chunk)
        if not fact:
            continue
        for attempt in range(3):
            prompt = _prompt("ambiguous", fact=fact,
                             retry=f" Try different wording (attempt {attempt + 1})." if attempt else "")
            question = _call_question(prompt, failures)
            draft = DraftCase(question=question, source_indices=[index], key_facts=[fact])
            if _add_draft(cases, draft, "ambiguous", chunks, retriever):
                break


def _generate_out_of_scope(
    chunks: list[dict[str, Any]], amount: int, topics: list[str], cases: list[dict[str, Any]], retriever: BM25Retriever,
    failures: list[str],
) -> None:
    rejections: list[str] = []
    rejected_questions: dict[str, list[str]] = {}
    answerable_scores = [
        float(results[0]["score"])
        for case in cases if case.get("type") == "answerable"
        for results in [retriever.retrieve(str(case.get("question", "")), top_k=1)]
        if results
    ]
    answerable_median_score = median(answerable_scores) if answerable_scores else None

    def try_question(topic: str, prompt: str, temperature: float = 0) -> bool:
        question = _call_question(prompt, failures, temperature)
        draft = DraftCase(question=question, topic=topic)
        case = _validated_case(
            draft, "out_of_scope", chunks, retriever, rejections, answerable_median_score
        )
        if case is None:
            rejected_questions.setdefault(topic, []).append(question or "<empty question>")
            return False
        if _is_duplicate(case["question"], cases):
            rejections.append(f"rejected {question!r}: duplicate question")
            rejected_questions.setdefault(topic, []).append(question)
            return False
        cases.append(case)
        total = sum(item["type"] == "out_of_scope" for item in cases)
        results = retriever.retrieve(question, top_k=3)
        best_score = float(results[0]["score"]) if results else 0.0
        retrieved_terms = set().union(*(_terms(str(item.get("text", ""))) for item in results)) if results else set()
        question_terms = _terms(question)
        overlap = len(question_terms & retrieved_terms) / len(question_terms) if question_terms else 0.0
        median_text = f"{answerable_median_score:.3f}" if answerable_median_score is not None else "unavailable"
        print(
            f"out_of_scope {total}/{amount} accepted: content overlap {overlap:.3f}, "
            f"best BM25 {best_score:.3f}, answerable median {median_text}"
        )
        return True

    for topic in topics:
        for attempt in range(3):
            retry = ""
            temperature = 0
            if attempt:
                prior = rejected_questions.get(topic, [])
                prior_text = " | ".join(prior) if prior else "the previous response, which was empty"
                retry = f"\nDo not repeat: {prior_text}\nAttempt: {attempt + 1}"
                temperature = 0.7
            prompt = _prompt("out_of_scope", topic=topic, documents="", retry=retry)
            if try_question(topic, prompt, temperature):
                break

    if sum(case["type"] == "out_of_scope" for case in cases) < amount:
        for question in OUT_OF_SCOPE_QUESTIONS:
            if sum(case["type"] == "out_of_scope" for case in cases) >= amount:
                break
            draft = DraftCase(question=question)
            case = _validated_case(
                draft, "out_of_scope", chunks, retriever, rejections, answerable_median_score
            )
            if case is None or _is_duplicate(question, cases):
                continue
            cases.append(case)
            total = sum(item["type"] == "out_of_scope" for item in cases)
            results = retriever.retrieve(question, top_k=3)
            best_score = float(results[0]["score"]) if results else 0.0
            retrieved_terms = set().union(*(_terms(str(item.get("text", ""))) for item in results)) if results else set()
            question_terms = _terms(question)
            overlap = len(question_terms & retrieved_terms) / len(question_terms) if question_terms else 0.0
            median_text = f"{answerable_median_score:.3f}" if answerable_median_score is not None else "unavailable"
            print(
                f"out_of_scope {total}/{amount} accepted: content overlap {overlap:.3f}, "
                f"best BM25 {best_score:.3f}, answerable median {median_text} (fixed bank)"
            )
    failures.extend(f"out_of_scope {reason}" for reason in rejections)


def generate_eval_set(
    chunks: list[dict[str, Any]], *, output_path: str | Path = "eval_set.json", count: int = TARGET_CASES,
    requirements: dict[str, Any] | None = None, trace_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    count = max(TARGET_CASES, 20, count)
    ungrounded = list(dict.fromkeys(
        str(item.get("topic", "")).strip() for item in (requirements or {}).get("ungrounded", [])
        if str(item.get("topic", "")).strip()
    ))
    out_target = max(6, len(ungrounded))
    edge_target = 6
    answer_target = max(12, count - out_target - edge_target)
    cases: list[dict[str, Any]] = []
    failures: list[str] = []
    retriever = BM25Retriever(chunks)
    if chunks:
        _generate_answerable(chunks, answer_target, cases, retriever, failures)
        _generate_edges(chunks, edge_target, cases, retriever, failures)
        _generate_out_of_scope(chunks, out_target, ungrounded, cases, retriever, failures)

    random.Random(SEED).shuffle(cases)
    for index, case in enumerate(cases, 1):
        case["id"] = f"case_{index:02d}"
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"cases": cases}
    if cases:
        payload["generator"] = "llm"
    reason = ""
    topic_cases = {case.get("topic") for case in cases if case.get("type") == "out_of_scope"}
    missing_topics = sorted(set(ungrounded) - topic_cases)
    if len(cases) < count or len(cases) < 20 or missing_topics:
        if len(cases) < 20:
            reason = f"eval set has {len(cases)} cases because the LLM failed"
        elif missing_topics:
            reason = f"eval set omitted ungrounded topics {missing_topics}"
        else:
            reason = f"eval set has {len(cases)} of {count} requested cases"
        if failures:
            reason += ": " + "; ".join(dict.fromkeys(failures))
        payload["shortfall"] = reason
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total = max(count, len(cases))
    for index in range(1, total + 1):
        if index <= len(cases):
            kind = cases[index - 1]["type"]
            status = "ok"
        else:
            kind = "unfilled"
            status = "rejected"
        suffix = " | fallback rejected" if failures else ""
        print(f"case {index}/{total} {kind} {status}{suffix}")
    if trace_path is not None:
        short = len(cases) < count or len(cases) < 20 or bool(missing_topics)
        event = {"stage": "evalgen", "status": "short" if short else "complete",
                 "target": count, "generated": len(cases), "distinct_questions": len(cases),
                 "shortfall": max(0, count - len(cases)), "missing_ungrounded_topics": missing_topics,
                 "rejections": failures}
        if reason:
            event["reason"] = payload["shortfall"]
        with Path(trace_path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    return cases