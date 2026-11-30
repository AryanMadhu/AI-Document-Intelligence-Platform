"""Build the schema-v5 relevance datasets (Phase 4C).

The frozen version-4 files are read and never modified. Each part (public,
private) has an overlay supplying the v5 fields for its locked original
questions plus its new questions. Splits for new questions are assigned by
whole fact cluster with ``dataset_splits.assign_splits`` (salted and
deterministic); locked questions stay in development. Outputs are validated
in a temporary folder first and then created exclusively (never overwritten).

    python eval/build_relevance_v5.py --salt SALT

Reads the production collection read-only (get_collection) and the public
PDFs for span validation and the corpus fingerprint. No model is loaded.
Console output carries IDs and counts only. Error messages and console output
never name private question or evidence IDs; they are redacted to "[private]".
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Callable

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

DEFAULTS = {
    "public_base": "eval/relevance_set_public.json",
    "private_base": "eval/relevance_set_private.json",
    "public_overlay": "eval/relevance_v5_public_overlay.json",
    "private_overlay": "eval/private/relevance_v5_private_overlay.json",
    "targets": "eval/split_targets_v5.json",
    "public_out": "eval/relevance_set_public_v5.json",
    "private_out": "eval/private/relevance_set_private_v5.json",
    "persist_path": "chroma_db",
}
DEFAULT_COLLECTION = "documents_cosine"
OVERLAY_FIELDS = (
    "type", "expected_answer", "ooc_reason", "expected_behavior", "multi_part",
    "review_status", "fact_cluster", "variant_of", "rationale",
    "question", "components", "time_sensitive",
)
QUESTION_IDENTITY = ("id", "category", "question", "expected", "all_chunks_irrelevant")
EVIDENCE_IDENTITY = ("id", "doc", "page", "grade", "span", "group")
MIN_PRIVATE_TEXT = 6


class BuildError(Exception):
    """Build problem. Messages carry IDs and counts only."""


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
    return _module("eval_rb_for_build_v5", "retrieval_baseline.py")


def _ds() -> Any:
    ds = _module("eval_ds_for_build_v5", "dataset_splits.py")
    ds._RB = _rb()
    return ds


def _raise_if(problems: list[str], what: str) -> None:
    if problems:
        shown = "; ".join(problems[:25])
        extra = "" if len(problems) <= 25 else f" (+{len(problems) - 25} more)"
        raise BuildError(f"{len(problems)} {what} problem(s): {shown}{extra}")


def read_json(path: str | Path, label: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BuildError(f"{label} file not found") from None
    except ValueError:
        raise BuildError(f"{label} file is not valid JSON") from None


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------


def apply_locked_overlay(question: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    """Add v5 fields to a locked question without touching its original fields."""
    q = copy.deepcopy(question)
    if not isinstance(entry, dict):
        raise BuildError(f"{q['id']}: overlay entry must be an object")
    unknown = sorted(set(entry) - set(OVERLAY_FIELDS))
    if unknown:
        raise BuildError(f"{q['id']}: unknown overlay fields {unknown}")
    if "question" in entry and entry["question"] != q["question"]:
        q["v4_question"] = q["question"]  # original wording kept verbatim
    for key in OVERLAY_FIELDS:
        if key != "rationale" and key in entry:
            q[key] = copy.deepcopy(entry[key])
    mapped = _rb().CATEGORY_MAP_V4_TO_V5.get(q["category"])
    if mapped:
        q["v4_category"] = q["category"]  # historical label kept for comparisons
        q["category"] = mapped
    rationale = entry.get("rationale", {})
    evidence_ids = [ev["id"] for ev in q["evidence"]]
    stray = sorted(set(rationale) - set(evidence_ids))
    if stray:
        raise BuildError(f"{q['id']}: rationale given for unknown evidence {stray}")
    for ev in q["evidence"]:
        if ev["id"] in rationale:
            ev["rationale"] = rationale[ev["id"]]
    q["locked"] = True
    q["split"] = "development"
    return q


def merge_part(
    base: dict[str, Any], overlay: dict[str, Any], label: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    problems: list[str] = []
    locked = overlay.get("locked_questions", {})
    base_ids = [q["id"] for q in base["questions"]]
    problems += [f"{label}: no overlay entry for locked question {qid}" for qid in base_ids if qid not in locked]
    problems += [f"{label}: overlay entry for unknown question {qid}" for qid in sorted(set(locked) - set(base_ids))]
    new = overlay.get("new_questions", [])
    seen: set[str] = set()
    for q in new:
        qid = q.get("id") if isinstance(q, dict) else None
        if not isinstance(qid, str) or not qid:
            problems.append(f"{label}: a new question has no id")
        elif "split" in q or "locked" in q:
            problems.append(f"{qid}: new questions must not set split or locked")
        elif qid in base_ids or qid in seen:
            problems.append(f"{qid}: duplicate question id")
        if isinstance(qid, str):
            seen.add(qid)
    _raise_if(problems, "overlay")
    questions = [apply_locked_overlay(q, locked[q["id"]]) for q in base["questions"]]
    questions += [copy.deepcopy(q) for q in new]
    header = {k: copy.deepcopy(v) for k, v in base.items() if k != "questions"}
    header.update(copy.deepcopy(overlay.get("header", {})))
    header["version"] = 5
    return header, questions


def check_locked_identity(
    base_questions: list[dict[str, Any]], merged_questions: list[dict[str, Any]]
) -> list[str]:
    """Problems if any original field of a locked question changed."""
    problems = []
    merged = {q["id"]: q for q in merged_questions}
    for b in base_questions:
        m = merged.get(b["id"])
        if m is None:
            problems.append(f"{b['id']}: locked question missing from output")
            continue
        category_map = _rb().CATEGORY_MAP_V4_TO_V5
        for key in QUESTION_IDENTITY:
            original = m.get("v4_" + key, m.get(key)) if key in ("question", "category") else m.get(key)
            if b.get(key) != original:
                problems.append(f"{b['id']}: locked field {key} changed")
        if m.get("category") != category_map.get(b.get("category"), b.get("category")):
            problems.append(f"{b['id']}: locked category does not follow the v4-to-v5 mapping")
        if "v4_question" in m and not (isinstance(m.get("question"), str) and m["question"].strip()):
            problems.append(f"{b['id']}: revised question wording is empty")
        if len(b["evidence"]) != len(m["evidence"]):
            problems.append(f"{b['id']}: locked evidence count changed")
            continue
        for be, me in zip(b["evidence"], m["evidence"]):
            for key in EVIDENCE_IDENTITY:
                if be.get(key) != me.get(key):
                    problems.append(f"{be['id']}: locked evidence field {key} changed")
        if m.get("locked") is not True or m.get("split") != "development":
            problems.append(f"{b['id']}: locked question is not locked to development")
    return problems


def sanitize_public_header(
    header: dict[str, Any], private_question_ids: set[str], private_retired: set[str]
) -> dict[str, Any]:
    """Drop private question IDs from the public header (retired IDs, group definitions)."""
    h = copy.deepcopy(header)
    h["retired_span_ids"] = [x for x in h.get("retired_span_ids", []) if x not in private_retired]
    metrics = h.get("metrics")
    if isinstance(metrics, dict) and isinstance(metrics.get("group_recall_at_k"), dict):
        groups = metrics["group_recall_at_k"]
        kept = {k: v for k, v in groups.items() if k not in private_question_ids}
        if len(kept) != len(groups):
            kept["private_questions"] = "Group definitions for private questions are kept in the private file only."
        metrics["group_recall_at_k"] = kept
    return h


def privacy_problems(public_text: str, private_part: dict[str, Any]) -> list[str]:
    """Problems if private IDs, document names, tags, spans or answers appear in public text."""
    rb = _rb()
    problems = []
    questions = private_part.get("questions", [])
    for q in questions:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(q['id'])}(?![A-Za-z0-9])", public_text):
            problems.append("privacy: a private question id appears in the public file")
            break
    for doc in private_part.get("canonical_sources", {}):
        if doc in public_text:
            problems.append("privacy: a private document name appears in the public file")
            break
    tags = {ev.get("group") for q in questions for ev in q.get("evidence", []) if ev.get("group")}
    tags |= {q.get("fact_cluster") for q in questions if q.get("fact_cluster")}
    tags |= {name for q in questions for name in (q.get("components") or {})}
    for tag in sorted(t for t in tags if isinstance(t, str) and re.search(r"[_-]", t)):
        if tag in public_text:
            problems.append("privacy: a private group or fact-cluster tag appears in the public file")
            break
    padded = f" {rb.normalize_n2(public_text)} "
    texts = [ev.get("span", "") for q in questions for ev in q.get("evidence", [])]
    texts += [q["expected_answer"] for q in questions if isinstance(q.get("expected_answer"), str)]
    for text in texts:
        n2 = rb.normalize_n2(text)
        if len(n2) >= MIN_PRIVATE_TEXT and f" {n2} " in padded:
            problems.append("privacy: private evidence or answer text appears in the public file")
            break
    return problems


def corpus_fingerprint(records: list[Any], collection_name: str) -> str:
    h = hashlib.sha256()
    for r in sorted(records, key=lambda r: r.chunk_id):
        digest = hashlib.sha256(r.text.encode("utf-8")).hexdigest()
        h.update(f"{r.chunk_id}\t{digest}\n".encode("utf-8"))
    return f"{collection_name}; {len(records)} chunks; chunk-text sha256 {h.hexdigest()[:12]}"


def span_counts(questions: list[dict[str, Any]]) -> dict[str, int]:
    spans = [ev for q in questions for ev in q["evidence"]]
    return {
        "questions": len(questions),
        "spans": len(spans),
        "grade2_spans": sum(1 for e in spans if e["grade"] == 2),
        "grade1_spans": sum(1 for e in spans if e["grade"] == 1),
    }


_REDACTED_ERRORS = ("BuildError", "DatasetError", "SplitError", "CollectionError", "EvaluationError")


def _ids_of(items: Any) -> set[str]:
    """String ids of a list of question-like dicts. Never raises."""
    if not isinstance(items, (list, tuple)):
        return set()
    return {q["id"] for q in items if isinstance(q, dict) and isinstance(q.get("id"), str) and q["id"]}


def private_ids_for_build(private_base: Any, private_overlay: Any, extra: Any = ()) -> set[str]:
    """Best effort, never raises: every private question id known to a build."""
    ids: set[str] = set()
    try:
        if isinstance(private_base, dict):
            ids |= _ids_of(private_base.get("questions"))
        if isinstance(private_overlay, dict):
            ids |= _ids_of(private_overlay.get("new_questions"))
            locked = private_overlay.get("locked_questions")
            if isinstance(locked, dict):
                ids |= {k for k in locked if isinstance(k, str) and k}
            else:
                ids |= _ids_of(locked)
        ids |= {i for i in (extra or ()) if isinstance(i, str) and i}
    except Exception:  # noqa: BLE001
        pass
    return ids


def build(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Keyword-only wrapper around ``_build_impl`` that redacts private IDs in errors."""
    private_ids = private_ids_for_build(kwargs.get("private_base"), kwargs.get("private_overlay"))
    try:
        return _build_impl(**kwargs)
    except Exception as exc:
        if type(exc).__name__ not in _REDACTED_ERRORS:
            raise
        message = str(exc)
        redacted = _rb().redact_private_ids(message, private_ids)
        if redacted == message:
            raise
        try:
            new_exc = type(exc)(redacted)
        except Exception:  # noqa: BLE001
            raise exc from None
        raise new_exc from None


def _build_impl(
    *,
    public_base: dict[str, Any],
    private_base: dict[str, Any],
    public_overlay: dict[str, Any],
    private_overlay: dict[str, Any],
    targets: Any,
    salt: str,
    records: list[Any],
    pdf_page_text_fn: Callable[[str, int], str],
    collection_name: str,
    pinned_splits: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Merge, validate spans, assign splits and check privacy. Returns (public, private, summary).

    ``pinned_splits`` (question id -> split) fixes the splits of non-locked
    questions from an earlier revision so a rebuild cannot reshuffle them;
    conflicts with fact clusters raise instead of silently moving questions.
    """
    rb, ds = _rb(), _ds()
    for base, label in ((public_base, "public"), (private_base, "private")):
        if base.get("version") != 4:
            raise BuildError(f"{label} base must be the frozen version-4 file")
    pub_header, pub_q = merge_part(public_base, public_overlay, "public")
    priv_header, priv_q = merge_part(private_base, private_overlay, "private")
    _raise_if(
        check_locked_identity(public_base["questions"], pub_q)
        + check_locked_identity(private_base["questions"], priv_q),
        "locked-baseline",
    )
    pub_header = sanitize_public_header(
        pub_header, {q["id"] for q in priv_q}, set(private_base.get("retired_span_ids", []))
    )
    fingerprint = corpus_fingerprint(records, collection_name)
    for header in (pub_header, priv_header):
        header["corpus_version"] = fingerprint
    all_q = pub_q + priv_q
    known_ids = {q["id"] for q in all_q}
    unknown_pins = sorted(set(pinned_splits or {}) - known_ids)
    _raise_if([f"{qid}: pinned question is not in the dataset" for qid in unknown_pins], "pinning")
    for q in all_q:
        if not q.get("locked") and q["id"] in (pinned_splits or {}):
            q["split"] = pinned_splits[q["id"]]
    sources = {**pub_header["canonical_sources"], **priv_header["canonical_sources"]}
    dataset = {
        "questions": all_q,
        "canonical_sources": sources,
        "question_files": {**{q["id"]: "public" for q in pub_q}, **{q["id"]: "private" for q in priv_q}},
        "question_versions": {q["id"]: 5 for q in all_q},
        "files": [],
    }
    credits = rb.derive_credits(dataset, records, pdf_page_text_fn)
    _raise_if(ds.check_multi_chunk(dataset, credits), "multi-chunk")
    clusters = ds.compute_fact_clusters(dataset, credits["span_locations"])
    assignment, remaining = ds.assign_splits(dataset, clusters, targets, salt)
    for q in all_q:
        q["split"] = assignment[q["id"]]
    summary = ds.validate_splits(dataset, clusters)
    combined = span_counts(all_q)
    pub_header["counts"] = combined
    priv_header["counts"] = combined
    pub_header["part_counts"] = span_counts(pub_q)
    priv_header["part_counts"] = span_counts(priv_q)
    public = {**pub_header, "questions": pub_q}
    private = {**priv_header, "questions": priv_q}
    _raise_if(privacy_problems(json.dumps(public, ensure_ascii=False), private), "privacy")
    return public, private, {
        "counts": summary["counts"],
        "clusters": len(clusters),
        "multi_question_clusters": len(summary["multi_question_clusters"]),
        "remaining": remaining,
        "spans": combined,
        "spans_credited": len(credits["span_chunks"]),
        "partial_overlaps": len(credits["partials"]),
        "corpus_version": fingerprint,
    }


def write_exclusive(path: str | Path, data: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(target, "x", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
    except FileExistsError:
        raise BuildError("output file already exists; refusing to overwrite") from None
    return target


def revalidate(public_path: Path, private_path: Path, records: list[Any], pdf_fn: Callable[[str, int], str]) -> dict[str, Any]:
    """Strict reload: schema v5 validation, span credit, multi-chunk and leakage checks."""
    rb, ds = _rb(), _ds()
    data = rb.load_dataset(public_path, private_path)
    credits = rb.derive_credits(data, records, pdf_fn)
    _raise_if(ds.check_multi_chunk(data, credits), "multi-chunk")
    clusters = ds.compute_fact_clusters(data, credits["span_locations"])
    return ds.validate_splits(data, clusters)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve(value: str | None, default: str) -> Path:
    return Path(value) if value else _PROJECT_ROOT / default


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the schema-v5 relevance datasets.")
    parser.add_argument("--salt", required=True)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--pin-public", default=None, help="earlier public v5 file whose splits are kept")
    parser.add_argument("--pin-private", default=None, help="earlier private v5 file whose splits are kept")
    parser.add_argument("--unpin", action="append", default=[], help="question id whose split may follow its cluster")
    for key in DEFAULTS:
        parser.add_argument("--" + key.replace("_", "-"), dest=key, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    private_ids: set[str] = set()
    try:
        paths = {key: _resolve(getattr(args, key), default) for key, default in DEFAULTS.items()}
        private_ids = set(_rb().private_ids_from_file(paths["private_base"]))
        for key in ("public_out", "private_out"):
            if paths[key].exists():
                raise BuildError(f"{key} already exists; refusing to overwrite")
        rb = _rb()
        rb.load_dataset(paths["public_base"], paths["private_base"])
        inputs = {
            key: read_json(paths[key], key.replace("_", " "))
            for key in ("public_base", "private_base", "public_overlay", "private_overlay", "targets")
        }
        private_ids |= private_ids_for_build(inputs["private_base"], inputs["private_overlay"])
        pinned: dict[str, str] = {}
        for pin_path in (args.pin_public, args.pin_private):
            if pin_path:
                earlier = read_json(pin_path, "pinned revision")
                pinned.update({q["id"]: q["split"] for q in earlier["questions"] if not q.get("locked")})
                if pin_path == args.pin_private:
                    private_ids |= _ids_of(earlier["questions"])
        stray_unpin = sorted(set(args.unpin) - set(pinned))
        if stray_unpin:
            raise BuildError(_rb().redact_private_ids(
                f"unpin ids not found in the pinned revision: {stray_unpin}", private_ids))
        earlier_splits = dict(pinned)
        for qid in args.unpin:
            pinned.pop(qid, None)
        info = rb.read_collection_info(paths["persist_path"], args.collection)
        pdf_fn = rb.make_pdf_page_text_fn(_PROJECT_ROOT)
        public, private, summary = build(
            public_base=inputs["public_base"],
            private_base=inputs["private_base"],
            public_overlay=inputs["public_overlay"],
            private_overlay=inputs["private_overlay"],
            targets=inputs["targets"],
            salt=args.salt,
            records=info.records,
            pdf_page_text_fn=pdf_fn,
            collection_name=info.name,
            pinned_splits=pinned or None,
        )
        def _changed(q: dict[str, Any]) -> bool:
            return q["id"] in earlier_splits and earlier_splits[q["id"]] != q["split"]

        moved = sorted(
            f"{q['id']}: {earlier_splits[q['id']]} -> {q['split']}" for q in public["questions"] if _changed(q)
        )
        private_moved = sum(1 for q in private["questions"] if _changed(q))
        if private_moved:
            moved.append(f"{private_moved} private question(s) moved")
        paths["private_out"].parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=paths["private_out"].parent) as tmp:
            tmp_pub = write_exclusive(Path(tmp) / "public.json", public)
            tmp_priv = write_exclusive(Path(tmp) / "private.json", private)
            revalidate(tmp_pub, tmp_priv, info.records, pdf_fn)
        write_exclusive(paths["public_out"], public)
        write_exclusive(paths["private_out"], private)
        final = revalidate(paths["public_out"], paths["private_out"], info.records, pdf_fn)
    except BuildError as exc:
        print(_rb().redact_private_ids(f"error: {exc}", private_ids), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - never echo details (may contain private data)
        if type(exc).__name__ in ("DatasetError", "CollectionError", "EvaluationError", "SplitError"):
            print(_rb().redact_private_ids(f"error: {type(exc).__name__}: {exc}", private_ids), file=sys.stderr)
            return 2
        frames = traceback.extract_tb(exc.__traceback__)
        where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown"
        print(f"error: unexpected {type(exc).__name__} at {where}", file=sys.stderr)
        return 4
    print(f"corpus_version: {summary['corpus_version']}")
    print(
        f"spans: total={summary['spans']['spans']} grade2={summary['spans']['grade2_spans']} "
        f"grade1={summary['spans']['grade1_spans']} credited={summary['spans_credited']} "
        f"partial_overlaps={summary['partial_overlaps']}"
    )
    print(f"questions={final['questions']} clusters={final['clusters']} multi_question_clusters={len(final['multi_question_clusters'])}")
    for split in ("development", "validation", "holdout"):
        per = final["counts"][split]
        detail = " ".join(f"{k}={v}" for k, v in sorted(per.items())) or "-"
        print(f"{split}: total={sum(per.values())} {detail}")
    for category, quota in sorted(summary["remaining"].items()):
        off = {s: n for s, n in quota.items() if n != 0}
        if off:
            print(f"quota not met exactly for {category}: {off} (positive = short, negative = over)")
    if args.pin_public or args.pin_private:
        print(_rb().redact_private_ids(
            f"pinned splits kept: {len(pinned)}; unpinned: {sorted(args.unpin) or 'none'}", private_ids))
        print("split changes versus the pinned revision: " + ("; ".join(moved) if moved else "none"))
    print(f"wrote {paths['public_out'].name} and {paths['private_out'].name}")
    print("leakage: none detected; privacy checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
