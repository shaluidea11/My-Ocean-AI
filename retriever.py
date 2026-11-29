"""Deterministic BM25 retrieval over ingested document chunks."""

from __future__ import annotations

import re
from typing import Any, Iterable

from rank_bm25 import BM25Okapi

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    def __init__(self, chunks: Iterable[dict[str, Any]]) -> None:
        self.chunks = [dict(chunk) for chunk in chunks]
        self.tokens = [tokenize(chunk.get("text", "")) for chunk in self.chunks]
        self.index = BM25Okapi(self.tokens) if self.chunks else None

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k <= 0 or self.index is None:
            return []
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:top_k]
        return [{**self.chunks[index], "score": float(scores[index])} for index in ranked]