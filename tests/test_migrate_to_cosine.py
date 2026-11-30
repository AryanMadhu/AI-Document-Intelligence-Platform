"""Tests for the cosine migration script (scripts/migrate_to_cosine.py).

The script's core copy/verify functions are importable WITHOUT running
``main()`` (live work is guarded behind ``if __name__ == '__main__'``). Every
collection here is created under a pytest ``tmp_path`` directory via a direct
``chromadb.PersistentClient`` — never the real ``chroma_db/`` and never the app
default store. No embedding model is loaded (vectors are plain stub lists) and
no network is used.

Covers:
    * Happy path: seed an L2 source, migrate, and assert the cosine target
      matches on count / ids / document text / metadata / dimension / vectors,
      with the target's actual space == cosine. Source stays intact.
    * Idempotent resume: pre-seed the target with only SOME ids, rerun the copy,
      and assert it completes with no duplicates/corruption.
    * Wrong-metric target: an existing L2 target makes the open FAIL LOUDLY
      (raises MigrationError) and leaves the target untouched.
"""

from __future__ import annotations

import os
import sys

import pytest

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from migrate_to_cosine import (  # noqa: E402
    MigrationError,
    copy_missing_records,
    open_target_cosine,
    read_collection_space,
    run_migration,
    verify_migration,
)

import chromadb  # noqa: E402

_DIM = 4


def _client(tmp_path):
    return chromadb.PersistentClient(path=str(tmp_path))


def _seed_source(client, name="documents", *, space=None):
    """Create a source collection and add a small multi-doc corpus.

    ``space=None`` leaves Chroma on its default (L2), modeling the legacy store.
    """
    metadata = None if space is None else {"hnsw:space": space}
    collection = client.get_or_create_collection(
        name=name, embedding_function=None, metadata=metadata
    )
    ids = ["d1:0", "d1:1", "d2:0"]
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    documents = ["text one", "text two", "text three"]
    metadatas = [
        {"document_id": "d1", "document_name": "a.pdf", "page_number": 1},
        {"document_id": "d1", "document_name": "a.pdf", "page_number": 2},
        {"document_id": "d2", "document_name": "b.pdf", "page_number": 1},
    ]
    collection.add(
        ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
    )
    return collection


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_migration_copies_faithfully_to_cosine(tmp_path) -> None:
    """A full migration produces a verified cosine copy; source is untouched."""
    client = _client(tmp_path)
    source = _seed_source(client)
    target = open_target_cosine(client, "documents_cosine")

    report = run_migration(source, target, batch_size=2)

    assert report["passed"] is True
    assert report["failures"] == []
    assert report["copied"] == 3
    assert report["target_count"] == 3
    assert report["target_space"] == "cosine"
    assert verify_migration(source, target) == []

    # Source remains intact (same count, still exists).
    assert source.count() == 3

    # Spot-check text + metadata + vector round-trip for one id.
    got = target.get(ids=["d1:0"], include=["embeddings", "metadatas", "documents"])
    assert got["documents"][0] == "text one"
    assert got["metadatas"][0]["document_name"] == "a.pdf"
    assert list(got["embeddings"][0]) == [1.0, 0.0, 0.0, 0.0]


def test_target_space_is_cosine_via_configuration(tmp_path) -> None:
    """The target's actual configured space is cosine (authoritative read)."""
    client = _client(tmp_path)
    _seed_source(client)
    target = open_target_cosine(client, "documents_cosine")
    assert read_collection_space(target) == "cosine"


# ---------------------------------------------------------------------------
# Idempotent / resumable
# ---------------------------------------------------------------------------


def test_resume_after_partial_copy_completes_without_duplicates(tmp_path) -> None:
    """A partially-populated target resumes to completeness with no duplicates."""
    client = _client(tmp_path)
    source = _seed_source(client)
    target = open_target_cosine(client, "documents_cosine")

    # Simulate an interrupted run: copy only ONE id into the target by hand.
    partial = source.get(ids=["d1:0"], include=["embeddings", "metadatas", "documents"])
    target.add(
        ids=partial["ids"],
        embeddings=partial["embeddings"],
        metadatas=partial["metadatas"],
        documents=partial["documents"],
    )
    assert target.count() == 1

    # Rerun the copy: only the two missing ids should be added.
    copied = copy_missing_records(source, target, batch_size=2)
    assert copied == 2
    assert target.count() == 3

    # No duplicates (ids are a set-equal match) and verification passes.
    assert set(target.get(include=[])["ids"]) == {"d1:0", "d1:1", "d2:0"}
    assert verify_migration(source, target) == []

    # A THIRD run copies nothing (fully idempotent).
    assert copy_missing_records(source, target, batch_size=2) == 0
    assert target.count() == 3


# ---------------------------------------------------------------------------
# Wrong-metric target fails loudly, untouched
# ---------------------------------------------------------------------------


def test_existing_l2_target_fails_loudly_and_is_untouched(tmp_path) -> None:
    """An existing non-cosine target raises MigrationError and is not modified."""
    client = _client(tmp_path)
    _seed_source(client)

    # Pre-create the target with an explicit L2 space and one record.
    l2_target = client.get_or_create_collection(
        name="documents_cosine",
        embedding_function=None,
        metadata={"hnsw:space": "l2"},
    )
    l2_target.add(
        ids=["x:0"],
        embeddings=[[0.0, 0.0, 0.0, 1.0]],
        documents=["pre-existing"],
        metadatas=[{"document_id": "x", "document_name": "x.pdf", "page_number": 1}],
    )
    assert read_collection_space(l2_target) == "l2"

    with pytest.raises(MigrationError):
        open_target_cosine(client, "documents_cosine")

    # The incompatible target is left exactly as it was (not deleted/modified).
    reopened = client.get_collection("documents_cosine")
    assert reopened.count() == 1
    assert read_collection_space(reopened) == "l2"
    assert reopened.get(ids=["x:0"])["documents"][0] == "pre-existing"


# -------------------------------------------------------------------------
# Dry-run strict read-only (via main()) — never creates/modifies the target
# -------------------------------------------------------------------------

from migrate_to_cosine import main, open_target_readonly  # noqa: E402


def _list_names(client):
    return [c if isinstance(c, str) else c.name for c in client.list_collections()]


def test_open_target_readonly_missing_returns_none_and_creates_nothing(tmp_path) -> None:
    """open_target_readonly returns None for a missing target and creates nothing."""
    client = _client(tmp_path)
    _seed_source(client)  # creates the source + chroma.sqlite3
    assert open_target_readonly(client, "documents_cosine") is None
    # The target was NOT created as a side effect.
    assert "documents_cosine" not in _list_names(client)


def test_dry_run_missing_target_does_not_create_it(tmp_path) -> None:
    """main(--dry-run) with a missing target reports it and creates nothing (exit 0)."""
    client = _client(tmp_path)
    _seed_source(client)
    before = set(_list_names(client))
    assert "documents_cosine" not in before

    rc = main(["--db-path", str(tmp_path), "--dry-run"])
    assert rc == 0

    # Re-open a fresh client to be sure nothing was persisted.
    after = set(_list_names(_client(tmp_path)))
    assert "documents_cosine" not in after
    assert after == before


def test_dry_run_existing_compatible_target_not_modified(tmp_path) -> None:
    """main(--dry-run) with an existing cosine target does not modify it (exit 0)."""
    client = _client(tmp_path)
    source = _seed_source(client)
    # Pre-create a compatible cosine target and fully populate it (all 3 records)
    # so a dry-run verification PASSES (exit 0) without any writes.
    target = open_target_cosine(client, "documents_cosine")
    copy_missing_records(source, target)
    assert target.count() == 3
    before_ids = set(target.get(include=[])["ids"])

    rc = main(["--db-path", str(tmp_path), "--dry-run"])
    assert rc == 0

    # Unchanged: same count, same ids, still cosine (dry-run made no writes).
    reopened = _client(tmp_path).get_collection("documents_cosine")
    assert reopened.count() == 3
    assert read_collection_space(reopened) == "cosine"
    assert set(reopened.get(include=[])["ids"]) == before_ids


def test_dry_run_incompatible_target_reports_and_is_untouched(tmp_path) -> None:
    """main(--dry-run) with an L2 target reports the problem (exit 3), unmodified."""
    client = _client(tmp_path)
    _seed_source(client)
    l2_target = client.get_or_create_collection(
        name="documents_cosine",
        embedding_function=None,
        metadata={"hnsw:space": "l2"},
    )
    l2_target.add(
        ids=["x:0"],
        embeddings=[[0.0, 0.0, 0.0, 1.0]],
        documents=["pre-existing"],
        metadatas=[{"document_id": "x", "document_name": "x.pdf", "page_number": 1}],
    )
    assert read_collection_space(l2_target) == "l2"

    rc = main(["--db-path", str(tmp_path), "--dry-run"])
    assert rc == 3

    reopened = _client(tmp_path).get_collection("documents_cosine")
    assert reopened.count() == 1
    assert read_collection_space(reopened) == "l2"
    assert reopened.get(ids=["x:0"])["documents"][0] == "pre-existing"


def test_real_run_creates_and_copies_via_main(tmp_path) -> None:
    """main() without --dry-run performs the real migration (PASS, exit 0)."""
    client = _client(tmp_path)
    _seed_source(client)
    assert "documents_cosine" not in _list_names(client)

    rc = main(["--db-path", str(tmp_path)])
    assert rc == 0

    reopened = _client(tmp_path).get_collection("documents_cosine")
    assert reopened.count() == 3
    assert read_collection_space(reopened) == "cosine"


# -------------------------------------------------------------------------
# open_target_readonly exception narrowing (missing vs unexpected error)
# -------------------------------------------------------------------------

from chromadb.errors import InternalError, NotFoundError  # noqa: E402


class _RaisingClient:
    """Minimal duck-typed client whose get_collection raises a chosen error.

    No real Chroma DB, no filesystem, no network - fully deterministic.
    """

    def __init__(self, exc) -> None:
        self._exc = exc
        self.calls = 0

    def get_collection(self, name):
        self.calls += 1
        raise self._exc


def test_open_target_readonly_notfound_returns_none() -> None:
    """A genuine NotFoundError is interpreted as 'missing' -> None."""
    client = _RaisingClient(NotFoundError("Collection [documents_cosine] does not exist"))
    assert open_target_readonly(client, "documents_cosine") is None
    assert client.calls == 1


def test_open_target_readonly_propagates_unexpected_error() -> None:
    """An unexpected Chroma error (NOT NotFound) is NOT swallowed as 'missing'.

    It must propagate so a database/connection/config failure can never be
    misread as 'target collection does not exist'.
    """
    client = _RaisingClient(InternalError("disk I/O error"))
    with pytest.raises(InternalError):
        open_target_readonly(client, "documents_cosine")
    assert client.calls == 1


def test_open_target_readonly_propagates_generic_non_chroma_error() -> None:
    """Even a plain RuntimeError (not a Chroma error) propagates, not swallowed."""
    client = _RaisingClient(RuntimeError("unexpected"))
    with pytest.raises(RuntimeError):
        open_target_readonly(client, "documents_cosine")
