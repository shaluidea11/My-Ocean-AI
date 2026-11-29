from pydantic import BaseModel

import llm
from ingest import load_documents
from retriever import BM25Retriever


class Result(BaseModel):
    answer: str


def test_smoke_ingest_retrieve_and_validate(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "animals.txt").write_text(
        "Coral reefs support many fish. Kelp forests shelter sea otters.", encoding="utf-8"
    )

    chunks = load_documents(docs, chunk_size=32, overlap=5)
    assert chunks and all(set(chunk) == {"doc", "page", "text"} for chunk in chunks)
    assert BM25Retriever(chunks).retrieve("sea otters", top_k=1)[0]["doc"] == "animals.txt"

    outputs = iter(['{"answer":', '{"answer":"supported"}'])
    monkeypatch.setattr(llm, "call", lambda *args, **kwargs: next(outputs))
    assert llm.json_call("Return a short answer", Result).answer == "supported"


def test_llm_does_not_cache_empty_or_unvalidated_response(tmp_path, monkeypatch):
    class FakeResponse:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

        def json(self):
            return {"response": self.text}

    monkeypatch.setattr(llm, "ROOT", tmp_path)
    outputs = iter(["", '{"answer":"unvalidated"}'])
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: FakeResponse(next(outputs)))
    schema_json = llm._schema_json(Result)

    assert llm.call("plain prompt") == ""
    assert not llm._cache_path("plain prompt", llm.DEFAULT_MODEL, None, 0.0).exists()

    assert llm.call("structured prompt", output_schema=schema_json) == '{"answer":"unvalidated"}'
    assert not llm._cache_path("structured prompt", llm.DEFAULT_MODEL, schema_json, 0.0).exists()