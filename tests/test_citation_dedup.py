"""Tests for citation deduplication in :class:`Response_Formatter` (Step 4).

Deterministic and offline. The formatter is a pure transformation from
``(answer, chunks)`` to a :class:`~src.models.QueryResponse`; these tests build
:class:`~src.models.RetrievedChunk` lists directly.

Covers:
    * Duplicate ``(document_name, page_number)`` collapses to ONE citation,
      keeping the FIRST (highest-ranked) chunk's excerpt.
    * Different pages stay separate; different documents stay separate.
    * The surviving excerpt is grounded in (equals) the retrieved chunk's text.
    * The no-answer sentinel branch is unchanged (empty citations).
    * Citation validity (as computed by the eval harness) still holds after
      dedup.
"""

from __future__ import annotations

from src.models import Chunk, RetrievedChunk
from src.query import NO_ANSWER_RESPONSE, Response_Formatter


def _retrieved(document: str, page: int, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            document_name=document, page_number=page, section=None, chunk_text=text
        ),
        score=score,
        embedding_provider="stub-provider",
        embedding_model="stub-model",
    )


def test_duplicate_doc_page_collapses_keeping_first_excerpt() -> None:
    """Two chunks with the same (doc, page) produce ONE citation (first excerpt)."""
    chunks = [
        _retrieved("a.pdf", 1, "highest ranked excerpt", 0.9),
        _retrieved("a.pdf", 1, "lower ranked excerpt", 0.4),
    ]

    response = Response_Formatter().format("some answer", chunks)

    assert len(response.citations) == 1
    citation = response.citations[0]
    assert citation.document == "a.pdf"
    assert citation.page == 1
    # The FIRST (highest-ranked) chunk's text is kept.
    assert citation.excerpt == "highest ranked excerpt"


def test_different_pages_stay_separate() -> None:
    """Same document but different pages produce distinct citations."""
    chunks = [
        _retrieved("a.pdf", 1, "page one", 0.9),
        _retrieved("a.pdf", 2, "page two", 0.8),
    ]

    response = Response_Formatter().format("answer", chunks)

    assert len(response.citations) == 2
    assert {(c.document, c.page) for c in response.citations} == {("a.pdf", 1), ("a.pdf", 2)}


def test_different_documents_stay_separate() -> None:
    """Same page number in different documents produce distinct citations."""
    chunks = [
        _retrieved("a.pdf", 1, "from a", 0.9),
        _retrieved("b.pdf", 1, "from b", 0.8),
    ]

    response = Response_Formatter().format("answer", chunks)

    assert len(response.citations) == 2
    assert {(c.document, c.page) for c in response.citations} == {("a.pdf", 1), ("b.pdf", 1)}


def test_excerpt_is_grounded_in_a_retrieved_chunk() -> None:
    """Every emitted excerpt equals the text of one of the input chunks."""
    chunks = [
        _retrieved("a.pdf", 1, "excerpt one", 0.9),
        _retrieved("a.pdf", 1, "dup should be dropped", 0.5),
        _retrieved("b.pdf", 3, "excerpt two", 0.7),
    ]
    texts = {c.chunk.chunk_text for c in chunks}

    response = Response_Formatter().format("answer", chunks)

    for citation in response.citations:
        assert citation.excerpt in texts


def test_no_answer_sentinel_still_empty_citations() -> None:
    """The no-answer branch is unchanged: sentinel answer -> no citations."""
    chunks = [_retrieved("a.pdf", 1, "ignored", 0.9)]

    response = Response_Formatter().format(f"  {NO_ANSWER_RESPONSE}  ", chunks)

    assert response.answer == NO_ANSWER_RESPONSE
    assert response.citations == []


def test_citation_validity_holds_after_dedup() -> None:
    """Deduped citations still trace to an in-context chunk (citation_validity)."""
    import os
    import sys

    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _EVAL = os.path.join(_ROOT, "eval")
    if _EVAL not in sys.path:
        sys.path.insert(0, _EVAL)
    from run_eval import citation_validity  # noqa: E402

    chunks = [
        _retrieved("a.pdf", 1, "grounded text alpha", 0.9),
        _retrieved("a.pdf", 1, "duplicate dropped", 0.5),
        _retrieved("b.pdf", 2, "grounded text beta", 0.7),
    ]
    response = Response_Formatter().format("an answer", chunks)

    assert citation_validity(
        response.answer, response.citations, chunks, NO_ANSWER_RESPONSE
    ) is True
