"""Tests for the optional relevance filter in :class:`Retrieval_Service` (Step 3)
and its no-answer consequence in :class:`Query_Service` (Step 3 + existing D1).

Fully deterministic and offline: retrieval is exercised against a tiny fake
vector store that returns a fixed, pre-ranked list of
:class:`~src.models.RetrievedChunk` so the filter's behavior is isolated from
Chroma. The embedding provider is a stub (fixed dimension). No real model, no
network, no ``chroma_db/``.

Covers:
    * min_relevance_score=None returns the ranked list UNCHANGED (regression).
    * All chunks pass; some pass; none pass -> [] ; nothing retrieved -> [].
    * The direction is ``>=`` (a chunk exactly at the floor is kept).
    * Rank order is preserved and the top-k cap is respected.
    * No-answer: when the floor empties retrieval, Query_Service returns the
      no-answer sentinel with empty citations and does NOT call the LLM.
"""

from __future__ import annotations

import pytest

from src.config import Config
from src.embeddings.base import EmbeddingProvider
from src.llm.base import LLMProvider
from src.models import Chunk, RetrievedChunk
from src.query import NO_ANSWER_RESPONSE, Query_Service
from src.retrieval import Retrieval_Service

_DIM = 4
_PROVIDER = "stub-provider"
_MODEL = "stub-model"


class _StubEmbeddingProvider(EmbeddingProvider):
    """Deterministic embedding provider; never loads a model or hits the network."""

    @property
    def provider_name(self) -> str:
        return _PROVIDER

    @property
    def model_name(self) -> str:
        return _MODEL

    @property
    def dimension(self) -> int:
        return _DIM

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * _DIM for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * _DIM


class _FakeVectorStore:
    """Duck-typed vector store returning a fixed, pre-ranked chunk list.

    Mirrors the subset of the :class:`VectorStore` surface the retrieval service
    uses: ``count``, ``list_documents``, ``query``. ``query`` honors ``top_k`` by
    slicing the pre-ranked list (as the real store caps results) so the top-k
    cap can be asserted. All returned chunks carry the active provenance so the
    compatibility gate passes.
    """

    def __init__(self, scored: list[tuple[int, float]]) -> None:
        # scored: list of (page_number, score) in rank order.
        self._items = [
            RetrievedChunk(
                chunk=Chunk(
                    document_name="doc.pdf",
                    page_number=page,
                    section=None,
                    chunk_text=f"chunk-{page}",
                ),
                score=score,
                embedding_provider=_PROVIDER,
                embedding_model=_MODEL,
            )
            for page, score in scored
        ]

    def count(self) -> int:
        return len(self._items)

    def list_documents(self):
        from src.models import DocumentRecord
        from datetime import datetime, timezone

        # One compatible document record so the compatibility gate passes.
        return [
            DocumentRecord(
                document_id="doc-1",
                document_name="doc.pdf",
                document_hash="hash-1",
                page_count=len(self._items),
                chunk_count=len(self._items),
                embedding_provider=_PROVIDER,
                embedding_model=_MODEL,
                ingested_at=datetime.now(timezone.utc),
            )
        ]

    def query(self, query_embedding, top_k):
        return self._items[: max(top_k, 0)]


def _config(min_relevance_score=None, top_k=10) -> Config:
    return Config(
        embedding_provider=_PROVIDER,
        embedding_model=_MODEL,
        top_k=top_k,
        min_relevance_score=min_relevance_score,
    )


def _service(scored, *, min_relevance_score=None, top_k=10) -> Retrieval_Service:
    return Retrieval_Service(
        _config(min_relevance_score=min_relevance_score, top_k=top_k),
        _FakeVectorStore(scored),
        _StubEmbeddingProvider(),
    )


# ---------------------------------------------------------------------------
# Filter behavior
# ---------------------------------------------------------------------------


def test_none_threshold_returns_unchanged_regression() -> None:
    """min_relevance_score=None returns the exact ranked list (no filtering)."""
    scored = [(1, 0.9), (2, 0.5), (3, 0.1)]
    service = _service(scored, min_relevance_score=None)

    result = service.retrieve("q")

    assert [r.chunk.page_number for r in result] == [1, 2, 3]
    assert [r.score for r in result] == [0.9, 0.5, 0.1]


def test_all_chunks_pass() -> None:
    """A low floor keeps every chunk, in order."""
    scored = [(1, 0.9), (2, 0.5), (3, 0.3)]
    service = _service(scored, min_relevance_score=0.2)

    result = service.retrieve("q")

    assert [r.chunk.page_number for r in result] == [1, 2, 3]


def test_some_chunks_pass_order_preserved() -> None:
    """A middle floor keeps only high-scoring chunks, preserving rank order."""
    scored = [(1, 0.9), (2, 0.5), (3, 0.1)]
    service = _service(scored, min_relevance_score=0.5)

    result = service.retrieve("q")

    # 0.9 and 0.5 survive (>= 0.5); 0.1 is dropped. Order preserved.
    assert [r.chunk.page_number for r in result] == [1, 2]


def test_direction_is_greater_or_equal() -> None:
    """A chunk whose score exactly equals the floor is KEPT (>=, not >)."""
    scored = [(1, 0.5)]
    service = _service(scored, min_relevance_score=0.5)

    result = service.retrieve("q")

    assert [r.chunk.page_number for r in result] == [1]


def test_no_chunks_pass_returns_empty() -> None:
    """A high floor removes everything -> []."""
    scored = [(1, 0.4), (2, 0.2)]
    service = _service(scored, min_relevance_score=0.9)

    assert service.retrieve("q") == []


def test_nothing_retrieved_returns_empty() -> None:
    """An empty store returns [] (the floor is irrelevant)."""
    service = _service([], min_relevance_score=0.5)
    assert service.retrieve("q") == []


def test_top_k_cap_respected_before_filter() -> None:
    """The top-k cap applies; the floor then filters within the capped set."""
    scored = [(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6)]
    # top_k=2 caps to the first two; floor 0.5 keeps both.
    service = _service(scored, min_relevance_score=0.5, top_k=2)

    result = service.retrieve("q")

    assert [r.chunk.page_number for r in result] == [1, 2]


# ---------------------------------------------------------------------------
# No-answer consequence through Query_Service (LLM must NOT be called)
# ---------------------------------------------------------------------------


class _RaisingLLM(LLMProvider):
    """LLM stub that fails the test if ``generate`` is ever called."""

    @property
    def provider_name(self) -> str:
        return "stub-llm"

    @property
    def model_name(self) -> str:
        return "stub-llm-model"

    def generate(self, prompt: str) -> str:  # pragma: no cover - must not run
        raise AssertionError("LLM must not be called when retrieval is empty")


def test_filter_emptied_retrieval_yields_no_answer_without_llm() -> None:
    """When the floor empties retrieval, Query_Service returns the sentinel.

    The LLM would raise if invoked, proving it is never called (R8.4, R9.3).
    """
    # All chunks score below the floor -> retrieval returns [].
    scored = [(1, 0.3), (2, 0.2)]
    retrieval = _service(scored, min_relevance_score=0.9)
    query_service = Query_Service(
        _config(min_relevance_score=0.9),
        retrieval_service=retrieval,
        llm_provider=_RaisingLLM(),
    )

    response = query_service.answer("a real question")

    assert response.answer == NO_ANSWER_RESPONSE
    assert response.citations == []
