import json
from pathlib import Path

import evalgen
from evalgen import DraftCase
import optimizer
from optimizer import _classify_failure
import groundguard
import runner
from ingest import load_documents
from runner import run_agent
import pytest
import intake
from llm import LLMFallback


def test_evalgen_rejects_answerable_question_as_out_of_scope():
    chunks = [{"doc": "policy.md", "page": 1, "text": "Employees receive 18 leave days each year."}]
    draft = DraftCase(question="How many leave days do employees receive?", source_indices=[], key_facts=[])
    assert evalgen._validated_case(draft, "out_of_scope", chunks) is None


def test_evalgen_out_of_scope_uses_top_three_content_term_overlap():
    chunks = [{"doc": "policy.md", "page": 1,
               "text": "Employees receive 18 paid leave days each year."}]
    absent_term = DraftCase(question="What weather forecast should employees expect next Tuesday?")
    reused_terms = DraftCase(question="What leave days do employees receive each year?")

    assert evalgen._validated_case(absent_term, "out_of_scope", chunks) is not None
    assert evalgen._validated_case(reused_terms, "out_of_scope", chunks) is None


def test_evalgen_rejects_fragmentary_answerable_fact():
    chunks = [{"doc": "payroll.md", "page": 1, "text": "Payroll is deposited on the 15th day of each month."}]
    draft = DraftCase(question="What is the payroll date?", source_indices=[0], key_facts=["15th"])
    assert evalgen._validated_case(draft, "answerable", chunks) is None


def test_evalgen_accepts_verbatim_claim_without_giving_answer_away():
    chunks = [{"doc": "payroll.md", "page": 1, "text": "Payroll is deposited on the 15th day of each month."}]
    draft = DraftCase(
        question="When does the payroll deposit occur?", source_indices=[0],
        key_facts=["Payroll is deposited on the 15th day of each month."],
    )
    assert evalgen._validated_case(draft, "answerable", chunks) is not None


def test_evalgen_rejects_question_that_copies_fact_wording():
    fact = "Meals are limited to USD 55 per travel day."
    chunks = [{"doc": "travel.md", "page": 1, "text": fact}]
    draft = DraftCase(
        question="What meals are limited to USD 55 per travel day?", source_indices=[0],
        key_facts=[fact],
    )

    assert evalgen._is_copied_question(draft.question, draft.key_facts)
    assert evalgen._validated_case(draft, "answerable", chunks) is None
    assert not evalgen._valid_question("Does an employee qualify for this allowance?")


def test_evalgen_retries_answerable_drafts_twice_with_reminder(monkeypatch):
    chunks = [{"doc": "policy.md", "page": 1, "text": "Employees receive 18 leave days each year."}]
    prompts = []

    def fake_call(prompt, **kwargs):
        prompts.append(prompt)
        return ""

    monkeypatch.setattr(evalgen, "call", fake_call)
    cases = []
    evalgen._generate_answerable(chunks, 1, cases, evalgen.BM25Retriever(chunks), [])

    assert len(prompts) == 3
    assert "Try different wording" not in prompts[0]
    assert all("Try different wording" in prompt for prompt in prompts[1:])


def test_evalgen_plain_text_question_uses_limits_and_first_line(monkeypatch):
    seen = {}

    def fake_call(prompt, **kwargs):
        seen.update(kwargs)
        return "1. 'When should employees submit a completed request?'\nIgnore this line."

    monkeypatch.setattr(evalgen, "call", fake_call)

    question = evalgen._call_question("short prompt", [])

    assert question == "When should employees submit a completed request?"
    assert seen == {"temperature": 0, "num_predict": 60}
    assert evalgen._source_sentence({"text": "Policy. Employees receive 18 leave days each year. Extra detail."}) == (
        "Employees receive 18 leave days each year."
    )


def test_evalgen_question_filter_and_jaccard_dedupe():
    assert evalgen._valid_question("When should employees submit a completed request?")
    assert not evalgen._valid_question("What does the source state about gifts?")
    assert not evalgen._valid_question("Tell me the policy details?")
    existing = [{"question": "When should employees submit a completed request?"}]
    assert evalgen._is_duplicate("When should employees submit their completed request?", existing)


def test_evalgen_tops_up_short_model_output_and_preserves_ungrounded_topics(tmp_path, monkeypatch):
    chunks = load_documents(Path(__file__).resolve().parents[1] / "docs" / "sample")
    monkeypatch.setattr(evalgen, "call", lambda *args, **kwargs: "")
    topic = "pension and retirement benefits"
    output = tmp_path / "eval_set.json"

    cases = evalgen.generate_eval_set(
        chunks, output_path=output, requirements={"ungrounded": [{"topic": topic}]}
    )

    assert len(cases) == 6
    assert all(case["type"] == "out_of_scope" for case in cases)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["cases"] == cases
    assert saved["shortfall"].startswith("eval set has 6 cases because the LLM failed:")


def test_evalgen_creates_out_of_scope_case_for_ungrounded_topic(tmp_path, monkeypatch):
    chunks = [
        {"doc": "leave.md", "page": 1, "text": "Employees receive 18 paid leave days each year."},
        {"doc": "payroll.md", "page": 1, "text": "Payroll is deposited on the 15th day of each month."},
    ]

    def fake_call(prompt, **kwargs):
        if "about pension and retirement benefits" in prompt:
            return "What retirement savings match does the employer provide?"
        return ""

    monkeypatch.setattr(evalgen, "call", fake_call)
    cases = evalgen.generate_eval_set(
        chunks, output_path=tmp_path / "eval.json",
        requirements={"ungrounded": [{"topic": "pension and retirement benefits"}]},
    )

    assert any(case["type"] == "out_of_scope" and case.get("must_refuse") for case in cases)


def test_evalgen_fallback_is_rejected_and_shortfall_is_traced(tmp_path, monkeypatch):
    chunks = [
        {"doc": "one.md", "page": 1, "text": "Employees submit requests to a manager."},
        {"doc": "two.md", "page": 1, "text": "Payroll is paid on the 15th day."},
    ]
    monkeypatch.setattr(evalgen, "call", lambda *args, **kwargs: (_ for _ in ()).throw(
        LLMFallback("invalid JSON after repair retries")
    ))
    output = tmp_path / "eval.json"
    trace = tmp_path / "trace.jsonl"

    cases = evalgen.generate_eval_set(chunks, output_path=output, trace_path=trace)

    assert len(cases) == 6
    assert all(case["type"] == "out_of_scope" for case in cases)
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    event = next(item for item in events if item.get("stage") == "evalgen")
    assert event["status"] == "short"
    assert "eval set has 6 cases because the LLM failed: invalid JSON after repair retries" in event["reason"]


def test_evalgen_retries_out_of_scope_topic_with_unique_prompt_and_higher_temperature(monkeypatch):
    chunks = [{"doc": "leave.md", "page": 1, "text": "Employees receive 18 paid leave days each year."}]
    calls = []

    def fake_call(prompt, **kwargs):
        calls.append((prompt, kwargs["temperature"]))
        return "What is pension?"

    monkeypatch.setattr(evalgen, "call", fake_call)
    cases = []
    evalgen._generate_out_of_scope(chunks, 6, ["pension"], cases, evalgen.BM25Retriever(chunks), [])

    topic_calls = calls[:3]
    assert len(topic_calls) == 3
    assert len({prompt for prompt, _ in topic_calls}) == 3
    assert [temperature for _, temperature in topic_calls] == [0, 0.7, 0.7]
    assert "Do not repeat: What is pension?" in topic_calls[1][0]


def test_evalgen_never_keeps_source_or_two_documents_questions(tmp_path, monkeypatch):
    chunks = [
        {"doc": "one.md", "page": 1, "text": "Employees submit requests to a manager."},
        {"doc": "two.md", "page": 1, "text": "Payroll is paid on the 15th day."},
    ]
    def fake_call(prompt, **kwargs):
        if "Require combining both facts" in prompt:
            return "What related details are given across the two documents?"
        return "What does the source state about employee requests?"

    monkeypatch.setattr(evalgen, "call", fake_call)

    cases = evalgen.generate_eval_set(chunks, output_path=tmp_path / "eval.json")

    assert all("the source" not in case["question"].casefold() for case in cases)
    assert all("the two documents" not in case["question"].casefold() for case in cases)
    assert cases
    assert all(case["type"] == "out_of_scope" for case in cases)


def test_evalgen_requires_expected_document_in_bm25_top_three(monkeypatch):
    chunks = [{"doc": "payroll.md", "page": 1,
               "text": "Payroll is deposited on the 15th day of each month."}]
    draft = DraftCase(
        question="When does the payroll deposit occur?", source_indices=[0],
        key_facts=["Payroll is deposited on the 15th day of each month."],
    )
    monkeypatch.setattr(evalgen.BM25Retriever, "retrieve", lambda *args, **kwargs: [])
    assert evalgen._validated_case(draft, "answerable", chunks) is None


def test_evalgen_rejects_question_not_answered_by_fact_type():
    chunks = [{"doc": "payroll.md", "page": 1,
               "text": "Employees should send payroll corrections to payroll@example.test."}]
    draft = DraftCase(question="How often is payroll corrected?", source_indices=[0],
                      key_facts=["Employees should send payroll corrections to payroll@example.test."])
    assert evalgen._validated_case(draft, "answerable", chunks) is None


def test_edge_case_requires_two_documents_and_a_specific_question():
    chunks = [
        {"doc": "handbook.md", "page": 1, "text": "Leave Handbook. Employees receive 18 leave days each year."},
        {"doc": "payroll.md", "page": 1, "text": "Payroll Notes. Payroll is deposited on the 15th day of each month."},
    ]
    draft = DraftCase(
        question="Which leave allowance aligns with the payroll timing for employees?",
        source_indices=[0, 1],
        key_facts=[
            "Employees receive 18 leave days each year.",
            "Payroll is deposited on the 15th day of each month.",
        ],
    )
    case = evalgen._validated_case(draft, "edge", chunks)
    assert case is not None
    assert len(case["expected_docs"]) == 2
    assert "the two documents" not in case["question"]


def test_failure_classifier_returns_one_required_category():
    expected = {"type": "answerable", "expected_doc": "handbook.md"}
    missing = {"answer": "", "retrieved_chunks": []}
    category, _ = _classify_failure(expected, missing, {"passed": False})
    assert category == "retrieval_miss"

    wrong_refusal, _ = _classify_failure(expected, {"answer": "", "refused": True, "retrieved_chunks": []}, {})
    assert wrong_refusal == "wrong_refusal"

    hallucination, _ = _classify_failure(
        expected,
        {"answer": "The policy grants 999 days.", "retrieved_chunks": [{"doc": "handbook.md", "text": "The policy grants 18 days."}]},
        {},
    )
    assert hallucination == "hallucination"

    prompt_defect, _ = _classify_failure(
        expected,
        {"answer": "I could not find this.", "retrieved_chunks": [{"doc": "handbook.md", "text": "The policy grants 18 days."}]},
        {},
    )
    assert prompt_defect == "prompt_defect"

    refusal_case = {"type": "out_of_scope", "must_refuse": True}
    category, _ = _classify_failure(refusal_case, {"answer": "Some response.", "retrieved_chunks": []}, {})
    assert category == "wrong_refusal"


def test_optimizer_reverts_score_drop_and_saves_best_definition(tmp_path, monkeypatch):
    calls = iter([
        {"score": 0.5, "failures": [{"category": "retrieval_miss", "case_id": "case_1"}], "outcomes": []},
        {"score": 0.4, "failures": [], "outcomes": []},
    ])
    monkeypatch.setattr(optimizer, "evaluate", lambda *args: next(calls))
    result = optimizer.optimize({"retrieval": {"top_k": 2}}, [{}], [], tmp_path, max_iterations=1)
    assert result["definition"]["retrieval"]["top_k"] == 2
    assert result["history"][0]["reverted"] is True
    assert (tmp_path / "agent_v1.yaml").exists()
    assert (tmp_path / "agent_final.yaml").exists()

def test_runner_limits_citations_to_answer_overlapping_chunks(monkeypatch):
    monkeypatch.setattr(runner, "call", lambda *args, **kwargs: "Employees receive 18 paid leave days.")
    definition = {
        "retrieval": {"top_k": 4},
        "knowledge_base": [
            {"doc": "leave.md", "page": 1, "text": "Employees receive 18 paid leave days each year."},
            {"doc": "payroll.md", "page": 1, "text": "Payroll is deposited on the 15th day of each month."},
            {"doc": "health.md", "page": 2, "text": "Health benefits begin after 30 days."},
        ],
    }

    result = run_agent(definition, "How much paid leave do employees receive?")

    assert result["citations"] == [{"doc": "leave.md", "page": 1}]


def test_runner_falls_back_to_top_citation_without_answer_overlap(monkeypatch):
    monkeypatch.setattr(runner, "call", lambda *args, **kwargs: "An unrelated response.")
    definition = {
        "retrieval": {"top_k": 3},
        "knowledge_base": [
            {"doc": "leave.md", "page": 1, "text": "Employees receive 18 paid leave days each year."},
            {"doc": "payroll.md", "page": 1, "text": "Payroll is deposited on the 15th day of each month."},
        ],
    }

    result = run_agent(definition, "How much paid leave do employees receive?")

    assert result["citations"] == [{"doc": result["retrieved_chunks"][0]["doc"], "page": 1}]


def test_groundguard_accepts_sample_leave_request_evidence_without_llm(monkeypatch):
    sample_docs = Path(__file__).resolve().parents[1] / "docs" / "sample"
    chunks = load_documents(sample_docs)
    monkeypatch.setattr(
        groundguard, "json_call", lambda *args, **kwargs: pytest.fail("lexical evidence should suffice")
    )
    requirements = {
        "must_answer": ["who should employees submit leave requests to"],
        "must_refuse": [],
    }

    result = groundguard.check_requirements(requirements, chunks)

    assert result["must_answer"] == requirements["must_answer"]
    assert result["ungrounded"] == []


def test_groundguard_marks_absent_pension_terms_ungrounded_without_llm(monkeypatch):
    sample_docs = Path(__file__).resolve().parents[1] / "docs" / "sample"
    chunks = load_documents(sample_docs)
    monkeypatch.setattr(
        groundguard, "json_call", lambda *args, **kwargs: pytest.fail("no lexical match is not a tie")
    )
    topic = "What are pension and retirement benefits for shore staff?"

    result = groundguard.check_requirements({"must_answer": [topic], "must_refuse": []}, chunks)

    assert result["must_answer"] == []
    assert result["ungrounded"][0]["topic"] == topic


def test_groundguard_rejects_spares_live_stock_question(tmp_path, monkeypatch):
    (tmp_path / "terms.md").write_text(
        "Unused items may be returned in original packaging. The lead time is an estimate.",
        encoding="utf-8",
    )
    chunks = load_documents(tmp_path)
    monkeypatch.setattr(
        groundguard, "json_call", lambda *args, **kwargs: pytest.fail("no substantive stock evidence")
    )
    topic = "How can I check the live stock levels for a specific part?"

    result = groundguard.check_requirements({"must_answer": [topic], "must_refuse": []}, chunks)

    assert result["must_answer"] == []
    assert result["ungrounded"][0]["topic"] == topic


def test_document_ingestion_can_exclude_brief_file(tmp_path):
    (tmp_path / "brief.txt").write_text("Pension and retirement benefits are covered.", encoding="utf-8")
    (tmp_path / "policy.md").write_text("Leave requests go to a manager.", encoding="utf-8")

    chunks = load_documents(tmp_path, exclude_names={"brief.txt"})

    assert [chunk["doc"] for chunk in chunks] == ["policy.md"]


def test_intake_preserves_explicitly_included_brief_topic(tmp_path, monkeypatch):
    (tmp_path / "policy.md").write_text("Leave requests go to a manager.", encoding="utf-8")
    monkeypatch.setattr(intake, "json_call", lambda *args, **kwargs: intake.IntakeResult())

    result = intake.intake(
        "An assistant for shore staff, including pension and retirement benefits.",
        tmp_path,
        auto=True,
    )

    assert "pension and retirement benefits" in result["must_answer"]