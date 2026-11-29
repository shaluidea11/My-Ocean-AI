from judge import score_case


def test_judge_passes_correct_and_rejects_wrong_answer():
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