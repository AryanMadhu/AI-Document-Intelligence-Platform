"""Tests for cosine-space configuration and score semantics (Task 17A, Step 1).

All stores are created under a pytest ``tmp_path`` directory — never the real
``chroma_db/`` — mirroring the existing vectorstore tests. Embeddings are plain
stub vectors; no embedding model is loaded and no network is used.

Covers:
    * A new collection created by :class:`VectorStore` reports the cosine space
      via its authoritative ``configuration`` (not ``metadata``).
    * Score semantics under cosine: identical direction -> score ~ 1.0,
      orthogonal -> score ~ 0.0, and ranking is correct (closer-in-direction
      vectors score higher).
"""

from __future__ import annotations

import pytest

from src.models import Chunk
from src.vectorstore import VectorStore

# Import the authoritative space reader from the migration script (importable
# without running main()).
import os
import sys

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from migrate_to_cosine import read_collection_space  # noqa: E402


def _make_store(tmp_path) -> VectorStore:
    """Create an isolated cosine VectorStore under ``tmp_path``."""
    return VectorStore(persist_path=str(tmp_path), collection_name="documents")


def _chunk(name: str = "doc.pdf", page: int = 1, text: str = "t") -> Chunk:
    return Chunk(document_name=name, page_number=page, section=None, chunk_text=text)


def _add(store: VectorStore, chunks, embeddings) -> None:
    store.add_chunks(
        "doc-1",
        chunks,
        embeddings,
        document_hash="hash-1",
        embedding_provider="sentence-transformers",
        embedding_model="all-MiniLM-L6-v2",
        page_count=1,
    )


def test_new_collection_configuration_reports_cosine(tmp_path) -> None:
    """A VectorStore-created collection's actual space is cosine (via configuration)."""
    store = _make_store(tmp_path)
    space = read_collection_space(store._collection)  # noqa: SLF001
    assert space == "cosine"


def test_identical_vector_scores_near_one(tmp_path) -> None:
    """Querying with the same direction as a stored vector yields score ~ 1.0."""
    store = _make_store(tmp_path)
    _add(store, [_chunk(text="same")], [[1.0, 0.0, 0.0]])

    retrieved = store.query([1.0, 0.0, 0.0], top_k=1)

    assert len(retrieved) == 1
    # Cosine similarity of a vector with itself is 1.0 -> score = 1 - 0 = 1.
    assert retrieved[0].score == pytest.approx(1.0, abs=1e-5)


def test_orthogonal_vector_scores_near_zero(tmp_path) -> None:
    """An orthogonal stored vector scores ~ 0.0 under cosine."""
    store = _make_store(tmp_path)
    _add(store, [_chunk(text="orthogonal")], [[0.0, 1.0, 0.0]])

    retrieved = store.query([1.0, 0.0, 0.0], top_k=1)

    assert len(retrieved) == 1
    # Orthogonal cosine similarity is 0.0 -> score = 1 - 1 = 0.
    assert retrieved[0].score == pytest.approx(0.0, abs=1e-5)


def test_ranking_prefers_more_similar_direction(tmp_path) -> None:
    """A vector closer in direction to the query ranks above an orthogonal one."""
    store = _make_store(tmp_path)
    chunks = [
        _chunk(page=1, text="aligned"),
        _chunk(page=2, text="orthogonal"),
    ]
    embeddings = [
        [1.0, 0.0, 0.0],   # identical direction to the query
        [0.0, 1.0, 0.0],   # orthogonal to the query
    ]
    _add(store, chunks, embeddings)

    retrieved = store.query([1.0, 0.0, 0.0], top_k=2)

    assert len(retrieved) == 2
    # Non-increasing score order, and the aligned chunk (page 1) is first.
    assert retrieved[0].score >= retrieved[1].score
    assert retrieved[0].chunk.page_number == 1
    assert retrieved[0].score == pytest.approx(1.0, abs=1e-5)
    assert retrieved[1].score == pytest.approx(0.0, abs=1e-5)
