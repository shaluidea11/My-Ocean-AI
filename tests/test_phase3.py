from pathlib import Path
import json
import os

import pytest
import requests

import evalgen
import llm
import runner
from evalgen import DraftCase
from ingest import load_documents
from judge import score_case
from runner import ToolCall, ToolPlan, run_agent


def test_runner_uses_only_configured_tools(monkeypatch):
    plans = iter([ToolPlan(tool_calls=[ToolCall(name="calculator", arguments={"expression": "6 * 7"})])])
    monkeypatch.setattr(runner, "json_call", lambda *args, **kwargs: next(plans))
    monkeypatch.setattr(runner, "call", lambda *args, **kwargs: "The result is 42.")
    definition = {
        "system_prompt": "Answer from sources.",
        "knowledge_base": [{"doc": "facts.txt", "page": 1, "text": "Basic arithmetic."}],
        "tools": [{"name": "calculator", "justification": "Arithmetic questions."}],
    }
    result = run_agent(definition, "What is 6 times 7?")
    assert result["answer"] == "The result is 42."
    assert result["citations"] == [{"doc": "facts.txt", "page": 1}]
    assert result["retrieved_chunks"][0]["doc"] == "facts.txt"


def test_runner_does_not_execute_unlisted_tool(monkeypatch):
    monkeypatch.setattr(runner, "json_call", lambda *args, **kwargs: pytest.fail("No enabled tools to plan"))
    monkeypatch.setattr(runner, "call", lambda *args, **kwargs: "No tool is needed.")
    result = run_agent({"tools": [], "knowledge_base": []}, "What date is it?")
    assert result["answer"] == "No tool is needed."
    assert result["refused"] is False


def test_runner_retries_empty_answer_and_logs_warning(tmp_path, monkeypatch):
    responses = iter(["", ""])
    monkeypatch.setattr(runner, "call", lambda *args, **kwargs: next(responses))
    trace_path = tmp_path / "trace.jsonl"

    result = run_agent({}, "Question?", trace_path=trace_path)

    assert result["answer"] == ""
    assert trace_path.exists()
    assert '"warning": "empty_answer_after_retry"' in trace_path.read_text(encoding="utf-8")


def test_run_agent_answers_sample_leave_question_when_ollama_is_available():
    endpoint = os.getenv("OLLAMA_HOST", llm.DEFAULT_ENDPOINT).rstrip("/")
    try:
        requests.get(f"{endpoint}/api/tags", timeout=2).raise_for_status()
    except requests.RequestException as error:
        pytest.skip(f"Ollama is not reachable: {error}")

    chunks = load_documents(Path(__file__).resolve().parents[1] / "docs" / "sample")
    result = run_agent(
        {"knowledge_base": chunks, "system_prompt": "Answer directly from retrieved evidence."},
        "How many paid leave days do full-time employees get each year?",
    )

    assert result["answer"].strip()
    assert "18" in result["answer"]


def test_eval_generation_keeps_valid_cases_and_traces_shortfall(tmp_path, monkeypatch):
    chunks = [
        {"doc": "one.txt", "page": 1, "text": "The harbor opened in 1984."},
        {"doc": "two.txt", "page": 2, "text": "The lighthouse stands 30 meters tall."},
    ]

    out_of_scope = iter([
        "What chemical elements occur in distant comet dust?",
        "Which languages are spoken on the island of Madeira?",
        "How many moons orbit the gas giant HD 40307?",
        "Can musicians register compositions with the international guild?",
        "Where are volcanic deposits found beneath oceanic trenches?",
        "What affects migratory butterfly navigation during eclipses?",
    ])

    def fake_call(prompt, **kwargs):
        assert kwargs == {"temperature": 0, "num_predict": 60}
        if "Require combining both facts" in prompt:
            return "Which details connect harbor opening with lighthouse height?"
        if "Ask vaguely about this answerable fact" in prompt:
            return "Which detail indicates when this place began operating?"
        if "Topic: a plausible detail" in prompt:
            return next(out_of_scope)
        return "Which detail tells when the harbor began operating?"

    monkeypatch.setattr(evalgen, "call", fake_call)
    output = tmp_path / "eval_set.json"
    trace = tmp_path / "trace.jsonl"
    cases = evalgen.generate_eval_set(chunks, output_path=output, trace_path=trace)
    assert 0 < len(cases) < 20
    assert output.exists()
    assert {case["type"] for case in cases} == {"answerable", "out_of_scope", "edge"}
    for case in cases:
        for fact in case.get("key_facts", []):
            assert any(fact.casefold() in source["text"].casefold() for source in case["source_chunks"])
    event = json.loads(trace.read_text(encoding="utf-8").splitlines()[-1])
    assert event["status"] == "short"
    assert event["shortfall"] == 24 - len(cases)


def test_judge_grounding_correctness_and_exact_numbers():
    case = {
        "type": "answerable",
        "expected_doc": "facts.txt",
        "key_facts": ["The quota is 12 days."],
    }
    valid = {
        "answer": "The quota is 12 days.",
        "citations": [{"doc": "facts.txt", "page": 1}],
        "retrieved_chunks": [{"text": "The quota is 12 days."}],
    }
    assert score_case(valid, case, use_llm_tiebreak=False)["passed"]

    wrong = {**valid, "answer": "The quota is 21 days."}
    assert score_case(wrong, case, use_llm_tiebreak=False)["correct"] is False


def test_judge_requires_refusal_flag_and_refusal_phrase():
    case = {"type": "out_of_scope", "must_refuse": True}
    assert score_case({"answer": "I cannot answer that.", "refused": True}, case)["passed"]
    assert not score_case({"answer": "Here is an answer.", "refused": True}, case)["passed"]