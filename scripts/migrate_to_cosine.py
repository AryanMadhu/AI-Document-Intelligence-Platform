#!/usr/bin/env python3
"""Migrate an existing Chroma collection to a NEW cosine-space collection.

Copies every record from a SOURCE collection (default ``documents``) into a
TARGET collection (default ``documents_cosine``) that is configured with the
cosine HNSW distance space — WITHOUT re-embedding. The stored vectors,
metadata and document text are read from the source via
``get(include=["embeddings","metadatas","documents"])`` and written verbatim to
the target, so no embedding model is ever invoked and no network call is made.

Run from the repository root with the project venv::

    .venv\\Scripts\\python.exe scripts\\migrate_to_cosine.py            # real migrate
    .venv\\Scripts\\python.exe scripts\\migrate_to_cosine.py --dry-run  # verify only

Import safety: importing this module runs NOTHING. The core copy/verify
functions are pure enough to be unit-tested against a ``tmp_path`` store; the
live orchestration (opening the real DB, writing, printing a report) is confined
to :func:`main` behind the ``if __name__ == "__main__"`` guard, mirroring
``eval/run_eval.py``.

Safety invariants (all enforced):
    * The SOURCE collection is treated as READ-ONLY. It is never deleted,
      renamed, or modified by any path in this script.
    * The TARGET is created/opened with ``metadata={"hnsw:space": "cosine"}``.
      After opening, its ACTUAL space is read from ``target.configuration``
      (authoritative — ``metadata`` may not reflect the real HNSW space) and
      asserted to be cosine. If an existing target has a NON-cosine space (or is
      otherwise incompatible) the script FAILS LOUDLY and exits non-zero — it
      NEVER auto-deletes or auto-"fixes" a target (Chroma refuses to change a
      collection's distance function once created, so auto-fix is impossible
      anyway; deleting live data to recover is not acceptable).
    * The copy is IDEMPOTENT / RESUMABLE: only source ids missing from the
      target are copied (skip-existing), so a rerun after an interruption
      neither duplicates nor corrupts records.

Rollback semantics (read before cutover):
    (a) PRE-cutover rollback is LOSSLESS. While the app still reads/writes the
        original ``documents`` collection, the target ``documents_cosine`` is a
        pure side copy; abandoning the migration is as simple as not cutting
        over (and, if desired, deleting the side copy manually — this script
        will not).
    (b) POST-cutover rollback is NOT automatically lossless. Once the app has
        been pointed at ``documents_cosine`` and has written new uploads or
        processed deletes against it, the original ``documents`` collection is
        STALE (it is missing those changes). Recovery is therefore a
        FORWARD operation: either re-run this migration forward (from the now-
        authoritative cosine collection into a fresh collection) or re-apply the
        intervening changes by hand. There is no automatic "revert to documents"
        because that would silently lose post-cutover writes.
    (c) This script NEVER deletes a target to recover. A wrong/incompatible
        target is reported and left untouched for a human to inspect.

Secrets are never printed. This script prints only counts, ids, document names,
and the pass/fail report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "chroma_db"

# Elementwise vector-equality tolerance. The copy is verbatim so vectors should
# be exactly equal, but a tiny tolerance absorbs any float round-trip noise.
_VECTOR_TOLERANCE = 1e-6

_COSINE_SPACE = "cosine"


class MigrationError(RuntimeError):
    """Raised on any hard safety/verification failure (fails loudly, non-zero exit).

    The message is descriptive but value-free of secrets (it may name collection
    names, ids, document names and counts, which are not secrets).
    """


# ===========================================================================
# Space inspection (authoritative via configuration, NOT metadata).
# ===========================================================================


def read_collection_space(collection: Any) -> str:
    """Return a collection's ACTUAL configured HNSW distance space.

    Reads ``collection.configuration`` (then ``collection.configuration_json``)
    — the authoritative source — rather than ``collection.metadata``, which may
    not reflect the real HNSW space. Returns ``"unknown"`` when it cannot be
    determined (never raises), so callers decide how strict to be.

    Args:
        collection: A Chroma collection object.

    Returns:
        The configured space string (e.g. ``"cosine"``/``"l2"``) or
        ``"unknown"``.
    """
    for attr in ("configuration", "configuration_json"):
        config_obj = getattr(collection, attr, None)
        if config_obj is None:
            continue
        space = _extract_space(config_obj)
        if space is not None:
            return space
    return "unknown"


def _extract_space(config_obj: Any) -> str | None:
    """Extract the HNSW ``space`` from a Chroma configuration object or mapping."""
    if isinstance(config_obj, dict):
        hnsw = config_obj.get("hnsw")
        if isinstance(hnsw, dict) and hnsw.get("space"):
            return str(hnsw["space"])
        if config_obj.get("space"):
            return str(config_obj["space"])
        if config_obj.get("hnsw:space"):
            return str(config_obj["hnsw:space"])
        return None
    hnsw = getattr(config_obj, "hnsw", None)
    if hnsw is not None:
        space = getattr(hnsw, "space", None)
        if space:
            return str(space)
    space = getattr(config_obj, "space", None)
    if space:
        return str(space)
    return None


# ===========================================================================
# Collection open/create helpers.
# ===========================================================================


def open_target_cosine(client: Any, target_name: str) -> Any:
    """Create or open the TARGET collection and assert its space is cosine.

    The target is opened with ``metadata={"hnsw:space": "cosine"}`` and
    ``embedding_function=None`` (we only ever write explicit vectors). Right
    after opening, the ACTUAL configured space is read from
    ``target.configuration`` and asserted to equal ``cosine``.

    Fail-loud contract: if the target already EXISTS with a non-cosine space,
    this raises :class:`MigrationError` and does NOT delete or modify it (Chroma
    refuses to convert the distance function of an existing collection, so an
    auto-fix is impossible; deleting live data to recover is not acceptable).

    Args:
        client: A Chroma client.
        target_name: Name of the target collection.

    Returns:
        The opened target collection (guaranteed cosine).

    Raises:
        MigrationError: If the target's actual space is not cosine.
    """
    target = client.get_or_create_collection(
        name=target_name,
        embedding_function=None,
        metadata={"hnsw:space": _COSINE_SPACE},
    )
    space = read_collection_space(target)
    if space != _COSINE_SPACE:
        raise MigrationError(
            f"target collection {target_name!r} has distance space {space!r}, "
            f"not {_COSINE_SPACE!r}. An existing collection's distance function "
            "cannot be changed, and this script will NOT delete or modify it. "
            "Choose a different --target name or remove the incompatible "
            "collection manually before migrating."
        )
    return target


def open_target_readonly(client: Any, target_name: str) -> Any | None:
    """Open an EXISTING target WITHOUT ever creating it (dry-run safe).

    Uses ``client.get_collection`` (never ``get_or_create_collection``), so a
    missing target yields ``None`` rather than being created. Used only by the
    dry-run path, which must have zero side effects on the database.

    Args:
        client: A Chroma client.
        target_name: Name of the target collection.

    Returns:
        The existing target collection, or ``None`` if it genuinely does not
        exist (Chroma's ``NotFoundError``).

    Raises:
        Exception: Any NON-``NotFoundError`` error from Chroma (e.g. a database,
            connection, or configuration failure) propagates unchanged rather than
            being misread as "collection missing".
    """
    try:
        return client.get_collection(target_name)
    except Exception as exc:  # noqa: BLE001 - narrowed below to NotFoundError only
        # Import lazily so importing this module stays side-effect-free (mirrors
        # the deferred ``import chromadb`` in ``main``). Catch ONLY the genuine
        # "collection does not exist" error; any other Chroma/database error
        # (InternalError, InvalidArgumentError, connection/config failures, …)
        # is re-raised so it is never silently misread as "target missing".
        from chromadb.errors import NotFoundError

        if isinstance(exc, NotFoundError):
            return None
        raise


# ===========================================================================
# Core copy (idempotent / resumable) + verification. Importable by tests.
# ===========================================================================


def _all_ids(collection: Any) -> list[str]:
    """Return every record id in ``collection`` (ids are always returned)."""
    got = collection.get(include=[])
    return list(got.get("ids") or [])


def copy_missing_records(
    source: Any,
    target: Any,
    *,
    batch_size: int = 500,
) -> int:
    """Copy records present in ``source`` but missing from ``target``.

    Idempotent / resumable: computes the set difference ``source_ids -
    target_ids`` and copies only those ids, so a rerun after an interruption
    neither duplicates nor corrupts records. Copies in batches read via
    ``get(include=["embeddings","metadatas","documents"], limit, offset)`` and
    writes them with ``add(ids=..., embeddings=..., metadatas=...,
    documents=...)`` — documents are ALWAYS included so the text round-trips.

    The source is only READ here; it is never mutated.

    Args:
        source: The source collection (read-only).
        target: The cosine target collection to copy into.
        batch_size: Number of source records to page per batch.

    Returns:
        The number of records copied (``0`` when the target is already
        complete).

    Raises:
        MigrationError: If a batch returns fewer embeddings/documents than ids
            (a malformed source read), to avoid writing partial records.
    """
    source_ids = set(_all_ids(source))
    target_ids = set(_all_ids(target))
    missing = source_ids - target_ids
    if not missing:
        return 0

    copied = 0
    offset = 0
    while True:
        batch = source.get(
            limit=batch_size,
            offset=offset,
            include=["embeddings", "metadatas", "documents"],
        )
        ids = batch.get("ids") or []
        if not ids:
            break

        embeddings = batch.get("embeddings")
        metadatas = batch.get("metadatas")
        documents = batch.get("documents")

        # Filter this page down to the ids still missing from the target.
        sel_ids: list[str] = []
        sel_embeddings: list[Any] = []
        sel_metadatas: list[Any] = []
        sel_documents: list[Any] = []
        for i, record_id in enumerate(ids):
            if record_id not in missing:
                continue
            if embeddings is None or i >= len(embeddings):
                raise MigrationError(
                    f"source record {record_id!r} has no embedding; refusing to "
                    "copy a partial record."
                )
            sel_ids.append(record_id)
            sel_embeddings.append(embeddings[i])
            sel_metadatas.append(metadatas[i] if metadatas is not None else None)
            sel_documents.append(documents[i] if documents is not None else None)

        if sel_ids:
            target.add(
                ids=sel_ids,
                embeddings=sel_embeddings,
                metadatas=sel_metadatas,
                documents=sel_documents,
            )
            copied += len(sel_ids)

        offset += len(ids)
        if len(ids) < batch_size:
            break

    return copied


def _grouped_by_document_id(metadatas: list[dict[str, Any]]) -> dict[str, int]:
    """Count records per ``document_id`` from a list of metadata dicts."""
    counts: dict[str, int] = {}
    for meta in metadatas:
        doc_id = str((meta or {}).get("document_id", ""))
        counts[doc_id] = counts.get(doc_id, 0) + 1
    return counts


def _vectors_equal(a: Any, b: Any, tolerance: float = _VECTOR_TOLERANCE) -> bool:
    """Return whether two vectors are elementwise equal within ``tolerance``."""
    if a is None or b is None:
        return a is b
    if len(a) != len(b):
        return False
    return all(abs(float(x) - float(y)) <= tolerance for x, y in zip(a, b))


def verify_migration(
    source: Any,
    target: Any,
    *,
    vector_tolerance: float = _VECTOR_TOLERANCE,
) -> list[str]:
    """Verify the target is a faithful cosine copy of the source (hard gates).

    Checks, in order (collecting every failure so the report is complete):

    * target space == cosine (authoritative ``configuration`` read),
    * equal total record count,
    * identical id sets,
    * equal per-``document_id`` chunk counts,
    * for every shared id: equal document TEXT, equal metadata, equal embedding
      DIMENSION, and elementwise VECTOR equality within ``vector_tolerance``.

    Args:
        source: The source collection (read-only).
        target: The cosine target collection.
        vector_tolerance: Elementwise tolerance for vector equality.

    Returns:
        A list of human-readable failure strings. An EMPTY list means every gate
        passed (PASS). The caller decides how to surface failures (the CLI
        treats a non-empty list as a FAIL and exits non-zero).
    """
    failures: list[str] = []

    space = read_collection_space(target)
    if space != _COSINE_SPACE:
        failures.append(f"target space is {space!r}, expected {_COSINE_SPACE!r}")

    src = source.get(include=["embeddings", "metadatas", "documents"])
    tgt = target.get(include=["embeddings", "metadatas", "documents"])

    src_ids = list(src.get("ids") or [])
    tgt_ids = list(tgt.get("ids") or [])

    if len(src_ids) != len(tgt_ids):
        failures.append(
            f"record count mismatch: source={len(src_ids)} target={len(tgt_ids)}"
        )

    src_id_set, tgt_id_set = set(src_ids), set(tgt_ids)
    if src_id_set != tgt_id_set:
        only_src = sorted(src_id_set - tgt_id_set)[:10]
        only_tgt = sorted(tgt_id_set - src_id_set)[:10]
        failures.append(
            f"id sets differ: missing_in_target={only_src} "
            f"extra_in_target={only_tgt}"
        )

    src_metas = src.get("metadatas") or []
    tgt_metas = tgt.get("metadatas") or []
    src_counts = _grouped_by_document_id(src_metas)
    tgt_counts = _grouped_by_document_id(tgt_metas)
    if src_counts != tgt_counts:
        failures.append(
            f"per-document_id chunk counts differ: source={src_counts} "
            f"target={tgt_counts}"
        )

    # Build per-id lookups on the target for field-by-field comparison.
    src_docs = src.get("documents") or []
    tgt_docs = tgt.get("documents") or []
    src_embs = src.get("embeddings")
    tgt_embs = tgt.get("embeddings")

    tgt_index = {record_id: i for i, record_id in enumerate(tgt_ids)}

    for i, record_id in enumerate(src_ids):
        if record_id not in tgt_index:
            continue  # already reported via id-set diff
        j = tgt_index[record_id]

        src_doc = src_docs[i] if i < len(src_docs) else None
        tgt_doc = tgt_docs[j] if j < len(tgt_docs) else None
        if src_doc != tgt_doc:
            failures.append(f"document text differs for id {record_id!r}")

        src_meta = src_metas[i] if i < len(src_metas) else None
        tgt_meta = tgt_metas[j] if j < len(tgt_metas) else None
        if src_meta != tgt_meta:
            failures.append(f"metadata differs for id {record_id!r}")

        src_vec = src_embs[i] if src_embs is not None and i < len(src_embs) else None
        tgt_vec = tgt_embs[j] if tgt_embs is not None and j < len(tgt_embs) else None
        src_dim = None if src_vec is None else len(src_vec)
        tgt_dim = None if tgt_vec is None else len(tgt_vec)
        if src_dim != tgt_dim:
            failures.append(
                f"embedding dimension differs for id {record_id!r}: "
                f"source={src_dim} target={tgt_dim}"
            )
        elif not _vectors_equal(src_vec, tgt_vec, vector_tolerance):
            failures.append(f"vector values differ for id {record_id!r}")

    return failures


def retrieval_sanity_check(target: Any, *, samples: int = 2) -> list[str]:
    """Run a couple of queries on the target and check cosine-range scores.

    Uses stored vectors from the target itself as query vectors (so no embedding
    model is needed). Querying a vector with itself should rank that record at
    (near) the top. Under cosine space Chroma returns a distance in roughly
    ``[0, 2]``; a self-query distance should be near ``0``. This is a light
    smoke check, not a hard verification gate.

    Args:
        target: The cosine target collection.
        samples: How many stored vectors to probe with.

    Returns:
        A list of human-readable warning strings (empty when the check is
        clean). Returns an empty list when the target has no stored vectors.
    """
    warnings: list[str] = []
    got = target.get(limit=max(samples, 1), include=["embeddings"])
    vectors = got.get("embeddings")
    if vectors is None or len(vectors) == 0:
        return warnings

    for vector in list(vectors)[:samples]:
        if vector is None:
            continue
        result = target.query(query_embeddings=[list(vector)], n_results=1)
        distances = (result.get("distances") or [[]])[0]
        if not distances:
            warnings.append("a sanity query returned no results")
            continue
        distance = float(distances[0])
        # Cosine distance range is ~[0, 2]; a self-query should be near 0.
        if not (-1e-6 <= distance <= 2.0 + 1e-6):
            warnings.append(
                f"sanity query distance {distance:.6f} outside expected cosine "
                "range [0, 2]"
            )
    return warnings


def run_migration(
    source: Any,
    target: Any,
    *,
    batch_size: int = 500,
    dry_run: bool = False,
    vector_tolerance: float = _VECTOR_TOLERANCE,
) -> dict[str, Any]:
    """Copy (unless dry-run) then verify, returning a structured report.

    Args:
        source: The source collection (read-only).
        target: The cosine target collection (already asserted cosine by the
            caller via :func:`open_target_cosine`).
        batch_size: Copy batch size.
        dry_run: When ``True``, skip the copy entirely and only verify/report the
            current state (no writes).
        vector_tolerance: Elementwise vector-equality tolerance for verification.

    Returns:
        A report dict: ``{"copied", "source_count", "target_count",
        "target_space", "failures", "sanity_warnings", "dry_run", "passed"}``.
        ``passed`` is ``True`` iff there were zero verification failures.
    """
    copied = 0
    if not dry_run:
        copied = copy_missing_records(source, target, batch_size=batch_size)

    failures = verify_migration(source, target, vector_tolerance=vector_tolerance)
    sanity_warnings = retrieval_sanity_check(target)

    return {
        "copied": copied,
        "source_count": int(source.count()),
        "target_count": int(target.count()),
        "target_space": read_collection_space(target),
        "failures": failures,
        "sanity_warnings": sanity_warnings,
        "dry_run": dry_run,
        "passed": len(failures) == 0,
    }


# ===========================================================================
# LIVE ENTRY POINT (nothing heavy runs at import time).
# ===========================================================================


def main(argv: list[str] | None = None) -> int:
    """Open the real DB, run the migration, print a PASS/FAIL report.

    Returns:
        ``0`` on PASS, non-zero on any guard/verification failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    parser.add_argument("--source", default="documents")
    parser.add_argument("--target", default="documents_cosine")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify/report only; make NO writes to the target.",
    )
    args = parser.parse_args(argv)

    db = args.db_path if args.db_path.is_absolute() else ROOT / args.db_path
    db = db.resolve()

    # Guard: refuse a path without chroma.sqlite3 (mirrors inspect_chroma.py) so
    # a misspelled path can't silently create an empty DB.
    if not db.is_dir() or not (db / "chroma.sqlite3").is_file():
        print(
            f"ERROR: {db} does not contain chroma.sqlite3. Check the configured "
            "Chroma path.",
            file=sys.stderr,
        )
        return 2

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    try:
        import chromadb
    except ImportError:
        print(
            "ERROR: chromadb is unavailable. Run with the project's .venv Python.",
            file=sys.stderr,
        )
        return 2

    client = chromadb.PersistentClient(path=str(db))

    # Open the SOURCE read-only in practice (we only ever call get/count on it).
    try:
        source = client.get_collection(args.source)
    except Exception as exc:  # noqa: BLE001 - surface a clear message
        print(
            f"ERROR: could not open source collection {args.source!r}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    # DRY-RUN PATH: strictly read-only. NEVER call get_or_create_collection;
    # open the target with get_collection so a missing target is reported, not
    # created. A present target is inspected (metric + count) but never modified.
    if args.dry_run:
        target = open_target_readonly(client, args.target)
        if target is None:
            print(
                f"Database: {db}\n"
                f"Source:   {args.source} (read-only; {source.count()} records)\n"
                f"Target:   {args.target} (does NOT exist)\n"
                f"Mode:     DRY-RUN (no writes)\n"
            )
            print(
                f"Target collection {args.target!r} does not exist. A REAL "
                "migration would CREATE it with cosine space and copy "
                f"{source.count()} record(s) into it. Nothing was created."
            )
            print("\nRESULT: DRY-RUN — no target exists yet; nothing modified.")
            return 0

        space = read_collection_space(target)
        print(
            f"Database: {db}\n"
            f"Source:   {args.source} (read-only; {source.count()} records)\n"
            f"Target:   {args.target} (exists; space: {space}; "
            f"{target.count()} records)\n"
            f"Mode:     DRY-RUN (no writes)\n"
        )
        if space != _COSINE_SPACE:
            print(
                f"FAIL: existing target {args.target!r} has distance space "
                f"{space!r}, not {_COSINE_SPACE!r}. A real migration would refuse "
                "it; nothing was modified.",
                file=sys.stderr,
            )
            return 3
        # Compatible existing target: verify-only (run_migration with dry_run
        # skips all copying — no writes).
        report = run_migration(
            source, target, batch_size=args.batch_size, dry_run=True
        )
    else:
        # REAL PATH (unchanged): open/create the TARGET and assert cosine (fails
        # loudly on a wrong-metric existing target; never deletes or modifies it).
        try:
            target = open_target_cosine(client, args.target)
        except MigrationError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 3

        print(
            f"Database: {db}\n"
            f"Source:   {args.source} (read-only; {source.count()} records)\n"
            f"Target:   {args.target} (space: {read_collection_space(target)})\n"
            f"Mode:     migrate\n"
        )

        try:
            report = run_migration(
                source,
                target,
                batch_size=args.batch_size,
                dry_run=False,
            )
        except MigrationError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 3

    print(f"Copied this run:  {report['copied']}")
    print(f"Source count:     {report['source_count']}")
    print(f"Target count:     {report['target_count']}")
    print(f"Target space:     {report['target_space']}")
    if report["sanity_warnings"]:
        print("Sanity warnings:")
        for warning in report["sanity_warnings"]:
            print(f"  - {warning}")

    if report["passed"]:
        print("\nRESULT: PASS — target is a faithful cosine copy of the source.")
        print("NOTE: no cutover performed. The app still uses the source "
              "collection. See the module docstring for rollback semantics.")
        return 0

    print("\nRESULT: FAIL — verification found mismatches:", file=sys.stderr)
    for failure in report["failures"]:
        print(f"  - {failure}", file=sys.stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
