"""Structural validation and a reproducible record of the active dataset state (Phase 4D).

Reads the active relevance dataset (public + private), its split manifests and
the live Chroma collection (read-only, via ``retrieval_baseline.read_collection_info``,
which uses ``get_collection``), checks the dataset's structure, and writes two
JSON reports: a public one (aggregates only) and a private one (adds private
file hashes and private-only counts).

What this report is NOT:

* Structural validity is NOT owner approval. ``owner_approved`` is reported
  separately and is true only when every private question's ``review_status`` is
  "approved". This script never changes a status.
* The dataset is NOT frozen or final (``frozen`` is always false).
* The held-out split is held out, not blind: the dataset author has seen it.

No model, embedding or network access. Console output carries counts,
booleans, file names and public hashes only; never private question IDs,
text, answers, evidence, document names, tags or private hashes. Reports are
written exclusively (open mode "x") and are never overwritten.

Leak scan rule: private-only tag names that also occur as whole words in public
evidence spans (public corpus text) are exempt, since they reveal nothing private;
private question IDs and private document names are never exempt.

    python eval/dataset_report.py --manifest eval/split_manifest_public_v5r2.json \\
        --manifest eval/private/split_manifest_private_v5r2.json \\
        --targets eval/split_targets_v5r2.json \\
        --public-out eval/dataset_validation_v5r2.json \\
        --private-out eval/private/dataset_validation_v5r2_private.json

Exit codes: 0 valid, 1 a check failed (reports still written), 2 input or
output error, 4 unexpected error.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

REPORT_VERSION = 1
DEFAULT_REVISION = "v5r2"
DEFAULT_COLLECTION = "documents_cosine"
PENDING_STATUS = "draft-pending-owner-verification"
APPROVED_STATUS = "approved"
VOLATILE_KEYS = ("generated_at", "test_summary", "content_digest")
STATUS_NOTE = (
    "Structural validation is not owner approval. The dataset is not frozen or final. "
    "The held-out split is held out, not blind."
)


class ReportError(Exception):
    """Report problem. Messages carry counts and flag names only."""


# ---------------------------------------------------------------------------
# Module loading (eval/ is not a package)
# ---------------------------------------------------------------------------

_MODULES: dict[str, Any] = {}


def _module(name: str, filename: str) -> Any:
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(name, _PROJECT_ROOT / "eval" / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def _rb() -> Any:
    return _module("eval_rb_for_dataset_report", "retrieval_baseline.py")


def _ds() -> Any:
    ds = _module("eval_ds_for_dataset_report", "dataset_splits.py")
    ds._RB = _rb()  # one copy so exception classes match
    return ds


def _bv() -> Any:
    return _module("eval_bv_for_dataset_report", "build_relevance_v5.py")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def content_digest(report: dict[str, Any]) -> str:
    """sha256[:16] of the report without its volatile keys (time, test summary, digest)."""
    stable = {k: v for k, v in report.items() if k not in VOLATILE_KEYS}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _id_pattern(token: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])")


def _tags(questions: list[dict[str, Any]]) -> set[str]:
    tags: set[str] = set()
    for q in questions:
        if _nonempty(q.get("fact_cluster")):
            tags.add(q["fact_cluster"])
        for ev in q.get("evidence", []):
            if _nonempty(ev.get("group")):
                tags.add(ev["group"])
        tags.update(n for n in (q.get("components") or {}) if _nonempty(n))
    return tags


def private_markers(dataset: dict[str, Any]) -> dict[str, list[str]]:
    """Private question IDs, private-only tags and private-only document names."""
    files = dataset["question_files"]
    private_q = [q for q in dataset["questions"] if files.get(q["id"]) == "private"]
    public_q = [q for q in dataset["questions"] if files.get(q["id"]) != "private"]

    def docs(questions: list[dict[str, Any]]) -> set[str]:
        return {ev["doc"] for q in questions for ev in q["evidence"]}

    public_span_text = "\n".join(
        ev["span"] for q in public_q for ev in q["evidence"] if isinstance(ev.get("span"), str)
    )
    strict: list[str] = []
    in_public_corpus: list[str] = []
    for tag in sorted(_tags(private_q) - _tags(public_q)):
        (in_public_corpus if _id_pattern(tag).search(public_span_text) else strict).append(tag)

    return {
        "ids": sorted(q["id"] for q in private_q),
        "tags": strict,
        "tags_in_public_corpus": in_public_corpus,
        "docs": sorted(docs(private_q) - docs(public_q)),
    }


def scan_text(text: str, markers: dict[str, list[str]]) -> dict[str, int]:
    """Count distinct private markers found in a text (counts only, never the markers)."""
    return {
        "private_ids": sum(1 for t in markers["ids"] if _id_pattern(t).search(text)),
        "private_tags": sum(1 for t in markers["tags"] if _id_pattern(t).search(text)),
        "private_docs": sum(1 for d in markers["docs"] if d in text),
    }


def _count(values: Any) -> dict[str, int]:
    return dict(sorted(Counter("none" if v is None else v for v in values).items()))


def _splits_by_category(
    questions: list[dict[str, Any]], splits: dict[str, str], splits_order: tuple[str, ...]
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {s: {} for s in splits_order}
    for q in questions:
        bucket = out[splits[q["id"]]]
        bucket[q["category"]] = bucket.get(q["category"], 0) + 1
    return {s: dict(sorted(v.items())) for s, v in out.items()}


# ---------------------------------------------------------------------------
# Pure core
# ---------------------------------------------------------------------------


def build_reports(
    dataset: dict[str, Any],
    records: list[Any],
    collection_name: str,
    credits: dict[str, Any],
    clusters: list[dict[str, Any]],
    manifest: dict[str, Any],
    targets: Any,
    raw_questions: list[Any],
    file_hashes: dict[str, str],
    revision: str,
    generated_at: str,
    test_summary: str | None,
    public_texts: dict[str, str] | None = None,
    validator: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (public_report, private_report). No I/O.

    ``raw_questions`` are the question dicts as read from the files (their
    ``review_status`` is counted, never changed). ``file_hashes`` keys starting
    with ``public_`` (and ``targets``) go to the public report; everything else
    is private-only. Raises SplitError when splits/leakage validation fails and
    ReportError when the public report would contain private markers.
    """
    rb, ds, bv = _rb(), _ds(), _bv()
    if not isinstance(manifest, dict) or not isinstance(manifest.get("questions"), dict):
        raise ReportError("manifest must contain a 'questions' object")
    if not isinstance(targets, dict):
        raise ReportError("targets must map category -> {split: count}")

    questions = dataset["questions"]
    files = dataset["question_files"]
    split_names = tuple(rb.SPLITS)

    # Raises SplitError on leakage, inconsistent manifest or misplaced locked questions.
    summary = ds.validate_splits(dataset, clusters, manifest)
    splits, _ = ds.resolve_splits(dataset, manifest)
    multi_chunk_problems = ds.check_multi_chunk(dataset, credits)

    all_ids = {q["id"] for q in questions}
    ooc = [q for q in questions if q["category"] == rb.OUT_OF_CORPUS]
    pcs = [q for q in questions if q["category"] == rb.PREMISE_CORRECTION]
    answerable = [q for q in questions if q["category"] not in rb.SEPARATELY_SCORED]
    personal_adjacent = [q for q in ooc if q.get("type") == "personal-adjacent"]
    locked = ds.locked_ids(dataset)

    manifest_entries = manifest["questions"]
    agree = all(
        manifest_entries[q["id"]].get("split") == q["split"]
        for q in questions
        if q.get("split") is not None and q["id"] in manifest_entries
    )

    live_fingerprint = bv.corpus_fingerprint(records, collection_name)
    fingerprint_matches = all(f.get("corpus_version") == live_fingerprint for f in dataset["files"])

    with_components = [q for q in questions if q.get("components") is not None]
    components_valid = all(
        sid in {ev["id"] for ev in q["evidence"] if ev.get("grade") == 2}
        for q in with_components
        for ids in q["components"].values()
        for sid in ids
    )
    multi_part = [q for q in questions if q.get("multi_part") is True]
    multi_part_ok = all(len(q.get("components") or {}) >= 2 for q in multi_part)

    # Targets: informational only.
    deviation: dict[str, dict[str, int]] = {}
    actual = summary["counts"]
    for category in sorted(set(targets) | {c for s in actual.values() for c in s}):
        wanted = targets.get(category, {})
        if not isinstance(wanted, dict):
            raise ReportError("targets must map category -> {split: count}")
        for split in split_names:
            diff = actual[split].get(category, 0) - int(wanted.get(split, 0))
            if diff:
                deviation.setdefault(category, {})[split] = diff

    # Owner review (counts only; statuses are never modified).
    statuses = _count(
        q.get("review_status") if isinstance(q, dict) and _nonempty(q.get("review_status")) else "missing"
        for q in raw_questions
        if isinstance(q, dict) and files.get(q.get("id")) == "private"
    )
    total = sum(statuses.values())
    pending = statuses.get(PENDING_STATUS, 0)
    approved = statuses.get(APPROVED_STATUS, 0)
    owner_review = {
        "scope": "private",
        "pending": pending,
        "approved": approved,
        "other": total - pending - approved,
        "total": total,
    }
    owner_approved = total > 0 and approved == total

    # Leak scan of the public files.
    markers = private_markers(dataset)
    scans = {name: scan_text(text, markers) for name, text in sorted((public_texts or {}).items())}
    public_files_clean = all(v == 0 for s in scans.values() for v in s.values())

    totals_summary = rb.summarize_dataset(dataset)
    spans_total = totals_summary["spans"]
    checks = {
        "spans_all_credited": len(credits["span_chunks"]) == spans_total,
        "no_partial_overlaps": len(credits["partials"]) == 0,
        "multi_chunk_ok": multi_chunk_problems == [],
        "splits_valid": True,  # validate_splits raised otherwise
        "manifest_split_agrees": agree,
        "manifest_covers_all_questions": set(manifest_entries) == all_ids,
        "corpus_fingerprint_matches": fingerprint_matches,
        "no_legacy_category_labels": not any(q["category"] in rb.CATEGORY_MAP_V4_TO_V5 for q in questions),
        "locked_in_development": all(splits[qid] == "development" for qid in locked),
        "answerable_fields_ok": all(_nonempty(q.get("expected_answer")) for q in answerable),
        "ooc_fields_ok": all(
            _nonempty(q.get("ooc_reason")) and q.get("expected") == "refuse" and not q["evidence"] for q in ooc
        ),
        "premise_correction_fields_ok": all(
            q.get("expected") == "correct-premise"
            and q.get("type") == "false-premise"
            and _nonempty(q.get("expected_behavior"))
            and len(q["evidence"]) >= 1
            for q in pcs
        ),
        "components_valid": components_valid,
        "multi_part_has_components": multi_part_ok,
        "premise_correction_separate": not any(
            q["category"] == rb.OUT_OF_CORPUS and q.get("type") == "false-premise" for q in questions
        ),
        "personal_adjacent_ok": all(q.get("expected") == "refuse" and not q["evidence"] for q in personal_adjacent),
        "public_files_clean": public_files_clean,
    }

    public_hashes = {k: v for k, v in sorted(file_hashes.items()) if k.startswith("public_") or k == "targets"}
    private_hashes = {k: v for k, v in sorted(file_hashes.items()) if k not in public_hashes}

    public: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "part": "public",
        "revision": revision,
        "generated_at": generated_at,
        "test_summary": test_summary,
        "validator": dict(sorted((validator or {}).items())),
        "dataset_schema_versions": {f["label"]: f["version"] for f in dataset["files"]},
        "corpus": {
            "collection": collection_name,
            "records": len(records),
            "fingerprint": live_fingerprint,
            "fingerprint_matches": fingerprint_matches,
        },
        "file_hashes": public_hashes,
        "counts": {
            "questions": len(questions),
            "spans": spans_total,
            "grade2_spans": totals_summary["grade2_spans"],
            "grade1_spans": totals_summary["grade1_spans"],
            "spans_credited": len(credits["span_chunks"]),
            "partial_overlaps": len(credits["partials"]),
            "clusters": summary["clusters"],
            "multi_question_clusters": len(summary["multi_question_clusters"]),
            "by_category": dict(sorted(totals_summary["questions_by_category"].items())),
            "by_type": _count(q.get("type") for q in questions),
            "spans_by_provenance": dict(sorted(totals_summary["spans_by_provenance"].items())),
            "locked": len(locked),
            "answerable": len(answerable),
        },
        "splits": {
            "totals": {s: sum(actual[s].values()) for s in split_names},
            "by_category": {s: dict(sorted(actual[s].items())) for s in split_names},
        },
        "targets_deviation": deviation,
        "category_mapping_v4_to_v5": dict(rb.CATEGORY_MAP_V4_TO_V5),
        "out_of_corpus": {"count": len(ooc), "personal_adjacent": len(personal_adjacent)},
        "premise_correction": {
            "count": len(pcs),
            "by_split": _count(splits[q["id"]] for q in pcs),
        },
        "components": {"questions_with_components": len(with_components), "multi_part_questions": len(multi_part)},
        "checks": checks,
        "owner_review": owner_review,
        "status": {
            "structurally_valid": all(checks.values()),
            "owner_approved": owner_approved,
            "frozen": False,
            "note": STATUS_NOTE,
        },
        "public_leak_scan": {
            "files": scans,
            "public_files_clean": public_files_clean,
            "exempt_tags_in_public_corpus": len(markers["tags_in_public_corpus"]),
            "exemption_rule": (
                "private tag names that also occur as whole words in public evidence spans "
                "(public corpus text) are not counted as leaks; private question IDs and "
                "private document names are never exempt"
            ),
        },
    }
    public["content_digest"] = content_digest(public)

    # The public report itself must be clean.
    text = json.dumps(public, indent=2)
    own = scan_text(text, markers)
    hash_hits = sum(1 for h in private_hashes.values() for n in (64, 16, 12) if h and h[:n] in text)
    if any(own.values()) or hash_hits:
        raise ReportError("internal error: the public report contains private markers")

    private = copy.deepcopy(public)
    private.pop("content_digest")
    private["part"] = "private"
    private["file_hashes"] = dict(sorted(file_hashes.items()))
    private["owner_review_statuses"] = statuses
    private_questions = [q for q in questions if files.get(q["id"]) == "private"]
    private["private_counts"] = {
        "by_file": _count(files[q["id"]] for q in questions),
        "questions": len(private_questions),
        "by_category": _count(q["category"] for q in private_questions),
        "by_type": _count(q.get("type") for q in private_questions),
        "by_split": _count(splits[q["id"]] for q in private_questions),
        "by_split_and_category": _splits_by_category(private_questions, splits, split_names),
    }
    private["content_digest"] = content_digest(private)
    return public, private


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _sha256_file(path: str | Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        raise ReportError("an input file is missing or unreadable") from None


def _read_text(path: str | Path, label: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReportError(f"{label} file not found") from None
    except (OSError, ValueError):
        raise ReportError(f"{label} file unreadable") from None


def _read_json(path: str | Path, label: str) -> Any:
    try:
        return json.loads(_read_text(path, label))
    except ValueError:
        raise ReportError(f"{label} file is not valid JSON") from None


def _has_private_segment(parts: tuple[str, ...]) -> bool:
    return any(p.lower() == "private" for p in parts)


def check_output_paths(public_out: str | Path, private_out: str | Path) -> tuple[Path, Path]:
    """Refuse unsafe output locations before anything else happens."""
    pub, priv = Path(public_out).resolve(), Path(private_out).resolve()
    if _has_private_segment(pub.parts):
        raise ReportError("--public-out must not be inside a 'private' directory")
    if not _has_private_segment(priv.parent.parts):
        raise ReportError("--private-out must be inside a 'private' directory")
    if pub == priv:
        raise ReportError("--public-out and --private-out must differ")
    for flag, path in (("--public-out", pub), ("--private-out", priv)):
        if path.exists():
            raise ReportError(f"{flag} already exists; refusing to overwrite")
    return pub, priv


def write_json_exclusive(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(data, indent=2) + "\n")
    except FileExistsError:
        raise ReportError("output file already exists; refusing to overwrite") from None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Structural validation report for the active relevance dataset.")
    p.add_argument("--revision", default=DEFAULT_REVISION)
    p.add_argument("--public", default=None, help="public dataset (default eval/relevance_set_public_<revision>.json)")
    p.add_argument("--private", default=None, help="private dataset (default eval/private/relevance_set_private_<revision>.json)")
    p.add_argument("--manifest", action="append", required=True, help="split manifest part (repeatable)")
    p.add_argument("--targets", required=True)
    p.add_argument("--public-overlay", default=None)
    p.add_argument("--private-overlay", default=None)
    p.add_argument("--owner-review", default=None, help="file that is hashed only, never read for content")
    p.add_argument("--persist-path", default=None, help="Chroma directory (default chroma_db)")
    p.add_argument("--collection", default=DEFAULT_COLLECTION)
    p.add_argument("--public-out", required=True)
    p.add_argument("--private-out", required=True)
    p.add_argument("--test-summary", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return _run(args)
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        if isinstance(exc, ReportError) or name in ("DatasetError", "CollectionError", "SplitError"):
            message = str(exc)
            try:
                rb = _rb()
                private_path = (
                    Path(args.private)
                    if args.private
                    else _PROJECT_ROOT / "eval" / "private" / f"relevance_set_private_{args.revision}.json"
                )
                message = rb.redact_private_ids(message, rb.private_ids_from_file(private_path))
            except Exception:  # noqa: BLE001 - redaction is best effort
                pass
            print(f"error: {name}: {message}", file=sys.stderr)
            return 2
        print(f"error: unexpected {name}", file=sys.stderr)
        return 4


def _run(args: argparse.Namespace) -> int:
    # Path checks first: nothing (dataset, Chroma) is touched if they fail.
    public_out, private_out = check_output_paths(args.public_out, args.private_out)

    rb, ds = _rb(), _ds()
    rev = args.revision
    public_path = Path(args.public) if args.public else _PROJECT_ROOT / "eval" / f"relevance_set_public_{rev}.json"
    private_path = (
        Path(args.private) if args.private else _PROJECT_ROOT / "eval" / "private" / f"relevance_set_private_{rev}.json"
    )
    persist = Path(args.persist_path) if args.persist_path else _PROJECT_ROOT / "chroma_db"

    dataset = rb.load_dataset(public_path, private_path)
    info = rb.read_collection_info(persist, args.collection)
    credits = rb.derive_credits(dataset, info.records, rb.make_pdf_page_text_fn(_PROJECT_ROOT))
    clusters = ds.compute_fact_clusters(dataset, credits["span_locations"])
    manifest = ds.load_manifests(args.manifest)
    targets = _read_json(args.targets, "targets")

    raw: list[Any] = []
    for label, path in (("public", public_path), ("private", private_path)):
        data = _read_json(path, f"{label} dataset")
        raw.extend(data["questions"])

    hashes = {"public_dataset": _sha256_file(public_path), "private_dataset": _sha256_file(private_path)}
    public_texts = {public_path.name: _read_text(public_path, "public dataset")}
    manifest_kinds: dict[str, list[str]] = {"public": [], "private": []}
    for m in args.manifest:
        manifest_kinds["private" if _has_private_segment(Path(m).resolve().parent.parts) else "public"].append(m)
    for kind, paths in manifest_kinds.items():
        for i, m in enumerate(paths, 1):
            hashes[f"{kind}_manifest" if len(paths) == 1 else f"{kind}_manifest_{i}"] = _sha256_file(m)
            if kind == "public":
                public_texts[Path(m).name] = _read_text(m, "public manifest")
    hashes["targets"] = _sha256_file(args.targets)
    public_texts[Path(args.targets).name] = _read_text(args.targets, "targets")
    if args.public_overlay:
        hashes["public_overlay"] = _sha256_file(args.public_overlay)
        public_texts[Path(args.public_overlay).name] = _read_text(args.public_overlay, "public overlay")
    if args.private_overlay:
        hashes["private_overlay"] = _sha256_file(args.private_overlay)
    if args.owner_review:
        hashes["owner_review"] = _sha256_file(args.owner_review)

    validator = {
        "script": "eval/dataset_report.py",
        "script_sha256_16": _sha256_file(Path(__file__))[:16],
        "retrieval_baseline_sha256_16": _sha256_file(_PROJECT_ROOT / "eval" / "retrieval_baseline.py")[:16],
        "dataset_splits_sha256_16": _sha256_file(_PROJECT_ROOT / "eval" / "dataset_splits.py")[:16],
    }
    public, private = build_reports(
        dataset, info.records, info.name, credits, clusters, manifest, targets, raw, hashes, rev,
        datetime.now(timezone.utc).isoformat(timespec="seconds"), args.test_summary,
        public_texts=public_texts, validator=validator,
    )

    write_json_exclusive(public_out, public)
    write_json_exclusive(private_out, private)

    counts, status = public["counts"], public["status"]
    totals = public["splits"]["totals"]
    print(f"revision={rev}")
    print(f"questions={counts['questions']} spans={counts['spans']} clusters={counts['clusters']}")
    print("splits " + " ".join(f"{s}={totals[s]}" for s in rb.SPLITS))
    print(
        f"structurally_valid={status['structurally_valid']} owner_approved={status['owner_approved']} "
        f"pending={public['owner_review']['pending']}"
    )
    print(f"corpus_fingerprint_matches={public['corpus']['fingerprint_matches']}")
    print(f"public_files_clean={public['public_leak_scan']['public_files_clean']}")
    print(f"wrote {public_out.name}")
    print("wrote private report")
    return 0 if status["structurally_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
