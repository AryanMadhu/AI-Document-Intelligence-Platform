"""Retrieval-only baseline evaluator (Task 17D.2).

Evaluates the *actual* application retrieval path
(``Retrieval_Service.retrieve()``) against the combined public + private
relevance datasets, and ALSO produces a full diagnostic ranking of every chunk
in the collection using the SAME query embedding. No LLM is ever called.

Design
------
* Dataset: ``load_dataset`` merges the public and (optional) private JSON files
  in memory and validates them. Messages carry IDs and counts only.
* Chunk credit: ``derive_credits`` maps each evidence span to the indexed
  chunks that wholly contain it (N2 normalization, exact whole-word match, the
  span must match exactly once in its canonical page text). Partial overlaps are
  reported and never credited.
* Collection: ``read_collection_info`` opens the collection read-only with
  ``get_collection`` (never ``get_or_create_collection``), reads the distance
  metric and the chunk records (id + document/page/text).
* Same embedding: ``make_caching_provider`` wraps the real embedding provider so
  the application path and the diagnostic ranking share one query vector.
* Metrics: ``evaluate_ranking`` / ``aggregate_results`` (pure functions).
* Reports: ``write_reports`` writes timestamped JSON + Markdown containing IDs,
  ranks, scores, grades and aggregates only. Never question text, span text,
  chunk text or document names.

Split selection
---------------
Only one split is evaluated per run. The default is ``development``;
``--split validation`` selects the validation split; the held-out split needs
both ``--split holdout`` and ``--allow-holdout``. Version-4 files carry no
split field and are treated as development (the locked baseline), so the
historical default run is unchanged. The selection is recorded in the report
under ``split_selection``. The holdout split is held out, not blind: the
dataset author has seen every question.

Heavy imports (chromadb, PyMuPDF, sentence-transformers) are lazy so importing
this module is cheap and safe in tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# Allow `python eval/retrieval_baseline.py` from the project root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

SCHEMA_VERSION = 1
DEFAULT_COLLECTION = "documents_cosine"
DEFAULT_PERSIST_PATH = "chroma_db"
DEFAULT_PUBLIC = "eval/relevance_set_public.json"
DEFAULT_PRIVATE = "eval/relevance_set_private.json"
DEFAULT_OUTPUT_DIR = "eval/results"

# Schema-version-specific categories. Version 4 keeps its historical labels
# byte-for-byte; version 5 renames personal-name -> named-entity and adds the
# separately scored premise-correction category.
CATEGORIES_V4 = ("benchmark", "personal-name", "personal-fact", "other-docs", "out-of-corpus")
CATEGORIES_V5 = (
    "benchmark", "named-entity", "personal-fact", "other-docs", "out-of-corpus", "premise-correction",
)
CATEGORIES = CATEGORIES_V4  # historical alias (version-4 labels)
CATEGORY_MAP_V4_TO_V5 = {"personal-name": "named-entity"}
OUT_OF_CORPUS = "out-of-corpus"
PREMISE_CORRECTION = "premise-correction"
# Categories excluded from the ordinary answerable aggregates (reported on their own).
SEPARATELY_SCORED = (OUT_OF_CORPUS, PREMISE_CORRECTION)
EXPECTED_VALUES = ("answer", "refuse", "correct-premise")
PREMISE_TYPES = ("false-premise",)
SOURCE_TYPES = ("pdf_reextraction", "reconstructed_from_chunks")
SUPPORTED_VERSIONS = (4, 5)
QUESTION_TYPES = ("direct", "paraphrased", "indirect", "identifier", "multi-chunk")
OOC_TYPES = ("general", "near-domain", "false-premise", "personal-adjacent")
SPLITS = ("development", "validation", "holdout")
DEFAULT_SPLIT = "development"
HOLDOUT = "holdout"
MODES = ("strict", "lenient")
MODE_MIN_GRADE = {"strict": 2, "lenient": 1}
MIN_STITCH_OVERLAP = 20
PARTIAL_PRECISION = 4

NOTES = (
    "Scores are cosine similarities (1 - cosine distance). They are NOT calibrated "
    "probabilities; out-of-corpus scores must not be read as relevance probabilities.",
    "Chunk-level metrics (first relevant rank, MRR, recall@k, irrelevant@k) count whole "
    "chunks. Evidence recall@k counts evidence SPANS contained in the top-k chunks. "
    "The two are different quantities.",
    "strict = grade 2 only; lenient = grade >= 1. A chunk's grade is the highest grade "
    "among the spans it wholly contains; chunks with no contained span are grade 0.",
    "MRR uses reciprocal rank 0 when no relevant chunk appears in the ranking, over "
    "non-out-of-corpus questions that have at least one relevant chunk in the mode.",
    "Spans on reconstructed_from_chunks documents were validated against the indexed "
    "chunk text, not independently against the original PDFs.",
    "No threshold, reranking or score adjustment is applied by this evaluator.",
    "Premise-correction questions are excluded from the answerable and out-of-corpus "
    "aggregates; their retrieval of the correcting evidence is reported separately.",
    "Component coverage is retrieval-level only: a component is fully covered when all "
    "of its grade-2 spans are in the top-k chunks; a question is complete only when every "
    "component is fully covered. Generated answers are not scored here.",
    "Version-5 category named-entity corresponds to version-4 personal-name.",
)


class DatasetError(Exception):
    """Dataset or span-validation problem. Messages carry IDs/counts only."""


class CollectionError(Exception):
    """Collection missing, unreadable or not cosine. Messages are value-free."""


class EvaluationError(Exception):
    """Inconsistency detected while evaluating. Messages are value-free."""


PRIVATE_PLACEHOLDER = "[private]"
_PLACEHOLDER_RUN = re.compile(r"(?:\[private\])(?:, \[private\])+")


def redact_private_ids(text: str, private_ids: Any) -> str:
    """Replace private question IDs (and ``.sN`` evidence IDs) with a placeholder.

    Runs of adjacent placeholders joined by ", " collapse to ``[N private]``.
    """
    ids = [i for i in (private_ids or ()) if isinstance(i, str) and i]
    if not ids:
        return text
    for qid in sorted(set(ids), key=lambda i: (-len(i), i)):
        pattern = r"(?<![A-Za-z0-9_-])" + re.escape(qid) + r"(?:\.s\d+)?" + r"(?![A-Za-z0-9_-])"
        text = re.sub(pattern, PRIVATE_PLACEHOLDER, text)
    return _PLACEHOLDER_RUN.sub(lambda m: f"[{m.group(0).count(PRIVATE_PLACEHOLDER)} private]", text)


def private_ids_of(dataset: dict[str, Any]) -> set[str]:
    """IDs of the questions that came from the private file."""
    return {qid for qid, label in (dataset.get("question_files") or {}).items() if label == "private"}


def private_ids_from_file(path: Any) -> set[str]:
    """Best effort: every question id in a private dataset file. Never raises."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return {q["id"] for q in data.get("questions", []) if isinstance(q, dict) and isinstance(q.get("id"), str)}
    except Exception:  # noqa: BLE001
        return set()


@dataclass
class ChunkRecord:
    """One indexed chunk as stored in the collection."""

    chunk_id: str
    document_name: str
    page_number: int
    text: str


@dataclass
class CollectionInfo:
    """Read-only description of the collection under evaluation."""

    name: str
    metric: str
    metric_source: str
    records: list[ChunkRecord]

    @property
    def count(self) -> int:
        return len(self.records)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def normalize_n2(text: str) -> str:
    """N2: NFKD, drop combining marks, lowercase, non-[a-z0-9] -> space, collapse."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = stripped.lower()
    chars = [ch if ("a" <= ch <= "z" or "0" <= ch <= "9") else " " for ch in lowered]
    return " ".join("".join(chars).split())


# ---------------------------------------------------------------------------
# Dataset loading and validation
# ---------------------------------------------------------------------------


def _read_dataset_file(label: str, path: str | Path) -> tuple[dict[str, Any], str]:
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        raise DatasetError(f"{label} dataset file not found") from None
    except OSError as exc:
        raise DatasetError(f"{label} dataset file unreadable ({type(exc).__name__})") from None
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError as exc:  # includes UnicodeDecodeError
        raise DatasetError(f"{label} dataset is not valid UTF-8 JSON ({type(exc).__name__})") from None
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("questions"), list)
        or not isinstance(data.get("canonical_sources"), dict)
    ):
        raise DatasetError(f"{label} dataset is missing 'questions' or 'canonical_sources'")
    return data, hashlib.sha256(raw).hexdigest()[:12]


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_question_extensions(
    q: dict[str, Any],
    qid: str,
    version: int,
    is_ooc: bool,
    problems: list[str],
    variant_refs: list[tuple[str, str]],
    is_pc: bool = False,
) -> None:
    """Phase 4B/4C fields: optional in version 4, required in version 5. IDs-only messages."""
    required = version >= 5
    qtype = q.get("type")
    allowed_types = OOC_TYPES if is_ooc else (PREMISE_TYPES if is_pc else QUESTION_TYPES)
    if qtype is None:
        if required:
            problems.append(f"{qid}: type is required for version 5")
    elif qtype not in allowed_types:
        problems.append(f"{qid}: invalid question type")
    elif is_ooc and required and qtype == "false-premise":
        problems.append(f"{qid}: false-premise questions must use the premise-correction category in version 5")
    if is_ooc:
        if q.get("expected_answer") is not None:
            problems.append(f"{qid}: out-of-corpus question must not have expected_answer")
        reason = q.get("ooc_reason")
        if reason is None:
            if required:
                problems.append(f"{qid}: ooc_reason is required for version 5")
        elif not _nonempty_str(reason):
            problems.append(f"{qid}: invalid ooc_reason")
    else:
        answer = q.get("expected_answer")
        if answer is None:
            if required:
                problems.append(f"{qid}: expected_answer is required for version 5")
        elif not _nonempty_str(answer):
            problems.append(f"{qid}: invalid expected_answer")
        if q.get("ooc_reason") is not None:
            problems.append(f"{qid}: ooc_reason is only allowed on out-of-corpus questions")
    split = q.get("split")
    if split is None:
        if required:
            problems.append(f"{qid}: split is required for version 5")
    elif split not in SPLITS:
        problems.append(f"{qid}: invalid split")
    cluster = q.get("fact_cluster")
    if cluster is not None and not _nonempty_str(cluster):
        problems.append(f"{qid}: invalid fact_cluster")
    multi = q.get("multi_part")
    if multi is not None and not isinstance(multi, bool):
        problems.append(f"{qid}: multi_part must be true or false")
    behavior = q.get("expected_behavior")
    if behavior is None:
        if is_pc and required:
            problems.append(f"{qid}: expected_behavior is required for premise-correction questions")
    elif not (is_ooc or is_pc):
        problems.append(f"{qid}: expected_behavior is only allowed on out-of-corpus and premise-correction questions")
    elif not _nonempty_str(behavior):
        problems.append(f"{qid}: invalid expected_behavior")
    time_sensitive = q.get("time_sensitive")
    if time_sensitive is not None and not isinstance(time_sensitive, bool):
        problems.append(f"{qid}: time_sensitive must be true or false")
    locked = q.get("locked")
    if locked is not None:
        if not isinstance(locked, bool):
            problems.append(f"{qid}: locked must be true or false")
        elif locked and split is not None and split != "development":
            problems.append(f"{qid}: locked question must be in development")
    variant = q.get("variant_of")
    if variant is not None:
        if _nonempty_str(variant):
            variant_refs.append((qid, variant))
        else:
            problems.append(f"{qid}: invalid variant_of")
    evidence = q.get("evidence")
    if qtype == "multi-chunk" and isinstance(evidence, list) and len(evidence) < 2:
        problems.append(f"{qid}: multi-chunk question needs at least two evidence spans")
    components = q.get("components")
    if components is not None:
        grade2 = {
            ev.get("id") for ev in (evidence if isinstance(evidence, list) else [])
            if isinstance(ev, dict) and ev.get("grade") == 2
        }
        if not isinstance(components, dict) or not components:
            problems.append(f"{qid}: components must be a non-empty object")
        else:
            seen_spans: set[str] = set()
            for name, span_ids in components.items():
                if not _nonempty_str(name) or not isinstance(span_ids, list) or not span_ids:
                    problems.append(f"{qid}: invalid component")
                    continue
                for sid in span_ids:
                    if sid not in grade2:
                        problems.append(f"{qid}: component spans must be grade-2 evidence of the question")
                    elif sid in seen_spans:
                        problems.append(f"{qid}: a span belongs to more than one component")
                    seen_spans.add(sid)
    if required and multi is True and (not isinstance(components, dict) or len(components) < 2):
        problems.append(f"{qid}: multi_part question needs at least two components in version 5")


def load_dataset(
    public_path: str | Path, private_path: str | Path | None = None
) -> dict[str, Any]:
    """Load and validate the public (+ optional private) datasets, combined in memory.

    Supports schema versions 4 and 5. Version 4 (the original 24 questions)
    needs none of the Phase 4B fields; any that are present are validated.
    Version 5 requires ``corpus_version`` per file and, per question, ``type``,
    ``split`` and either ``expected_answer`` (answerable) or ``ooc_reason``
    (out-of-corpus), plus a ``rationale`` on every evidence span.

    Returns a dict with ``questions`` (dataset order, public first),
    ``canonical_sources``, ``files`` (label, short sha256, question count,
    version, corpus_version), ``question_files`` (id -> file label) and
    ``question_versions`` (id -> schema version). Raises DatasetError listing
    problems by ID only.
    """
    parts: list[tuple[str, str | Path]] = [("public", public_path)]
    if private_path is not None:
        parts.append(("private", private_path))

    problems: list[str] = []
    entries: list[tuple[Any, int, str]] = []
    sources: dict[str, Any] = {}
    retired: set[str] = set()
    files: list[dict[str, Any]] = []

    for label, path in parts:
        data, digest = _read_dataset_file(label, path)
        version = data.get("version", 4)
        if isinstance(version, bool) or version not in SUPPORTED_VERSIONS:
            problems.append(f"{label}: unsupported dataset version")
            version = 4
        corpus_version = data.get("corpus_version")
        if corpus_version is None:
            if version >= 5:
                problems.append(f"{label}: corpus_version is required for version 5")
        elif not _nonempty_str(corpus_version):
            problems.append(f"{label}: invalid corpus_version")
            corpus_version = None
        for doc, src in data["canonical_sources"].items():
            if doc in sources and sources[doc] != src:
                problems.append(f"{label}: conflicting canonical_sources for a document")
            sources[doc] = src
        retired.update(str(x) for x in data.get("retired_span_ids", []) if isinstance(x, str))
        files.append(
            {
                "label": label,
                "sha256_12": digest,
                "questions": len(data["questions"]),
                "version": version,
                "corpus_version": corpus_version,
            }
        )
        entries.extend((q, version, label) for q in data["questions"])

    for doc, src in sources.items():
        if (
            not isinstance(src, dict)
            or src.get("type") not in SOURCE_TYPES
            or (src.get("type") == "pdf_reextraction" and not isinstance(src.get("path"), str))
        ):
            problems.append("a canonical_sources entry is invalid")

    questions: list[Any] = []
    question_files: dict[str, str] = {}
    question_versions: dict[str, int] = {}
    seen_questions: set[str] = set()
    seen_evidence: set[str] = set()
    variant_refs: list[tuple[str, str]] = []
    for q, version, label in entries:
        questions.append(q)
        qid = q.get("id") if isinstance(q, dict) else None
        if not isinstance(qid, str) or not qid:
            problems.append("a question has no valid id")
            continue
        if qid in seen_questions:
            problems.append(f"{qid}: duplicate question id")
            continue
        seen_questions.add(qid)
        question_files[qid] = label
        question_versions[qid] = version
        category = q.get("category")
        is_ooc = category == OUT_OF_CORPUS
        is_pc = category == PREMISE_CORRECTION
        allowed_categories = CATEGORIES_V5 if version >= 5 else CATEGORIES_V4
        if category not in allowed_categories:
            if version >= 5 and category in CATEGORY_MAP_V4_TO_V5:
                problems.append(f"{qid}: category was renamed in version 5 (see CATEGORY_MAP_V4_TO_V5)")
            else:
                problems.append(f"{qid}: invalid category")
        if not isinstance(q.get("question"), str) or not q["question"].strip():
            problems.append(f"{qid}: missing question text")
        expected = q.get("expected")
        if expected not in EXPECTED_VALUES:
            problems.append(f"{qid}: invalid expected")
        elif category in allowed_categories:
            if is_pc:
                if expected != "correct-premise":
                    problems.append(f"{qid}: expected must be 'correct-premise' for premise-correction questions")
            elif expected != ("refuse" if is_ooc else "answer"):
                problems.append(f"{qid}: expected must be 'refuse' for out-of-corpus questions and 'answer' otherwise")
        _validate_question_extensions(q, qid, version, is_ooc, problems, variant_refs, is_pc)
        evidence = q.get("evidence")
        if not isinstance(evidence, list):
            problems.append(f"{qid}: evidence must be a list")
            continue
        if is_ooc and evidence:
            problems.append(f"{qid}: out-of-corpus question must have no evidence")
        if not is_ooc and not evidence:
            problems.append(f"{qid}: question has no evidence")
        for ev in evidence:
            eid = ev.get("id") if isinstance(ev, dict) else None
            if not isinstance(eid, str) or not eid:
                problems.append(f"{qid}: an evidence entry has no valid id")
                continue
            if eid in seen_evidence:
                problems.append(f"{eid}: duplicate evidence id")
                continue
            seen_evidence.add(eid)
            if not eid.startswith(qid + "."):
                problems.append(f"{eid}: evidence id does not belong to question {qid}")
            if eid in retired:
                problems.append(f"{eid}: retired evidence id present")
            grade = ev.get("grade")
            if isinstance(grade, bool) or grade not in (1, 2):
                problems.append(f"{eid}: invalid grade")
            span = ev.get("span")
            if not isinstance(span, str) or not span.strip():
                problems.append(f"{eid}: missing span")
            elif span.startswith("@@"):
                problems.append(f"{eid}: placeholder span")
            page = ev.get("page")
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                problems.append(f"{eid}: invalid page")
            doc = ev.get("doc")
            if not isinstance(doc, str) or doc not in sources:
                problems.append(f"{eid}: doc has no canonical_sources entry")
            group = ev.get("group")
            if group is not None and not isinstance(group, str):
                problems.append(f"{eid}: invalid group")
            rationale = ev.get("rationale")
            if rationale is None:
                if version >= 5:
                    problems.append(f"{eid}: rationale is required for version 5")
            elif not _nonempty_str(rationale):
                problems.append(f"{eid}: invalid rationale")

    for qid, target in variant_refs:
        if target == qid:
            problems.append(f"{qid}: variant_of refers to itself")
        elif target not in seen_questions:
            problems.append(f"{qid}: variant_of refers to an unknown question")

    if problems:
        private_ids = {
            q["id"] for q, _, label in entries
            if label == "private" and isinstance(q, dict) and isinstance(q.get("id"), str)
        }
        problems = [redact_private_ids(p, private_ids) for p in problems]
        shown = "; ".join(problems[:25])
        extra = "" if len(problems) <= 25 else f" (+{len(problems) - 25} more)"
        raise DatasetError(f"{len(problems)} dataset problem(s): {shown}{extra}")

    return {
        "questions": questions,
        "canonical_sources": sources,
        "files": files,
        "question_files": question_files,
        "question_versions": question_versions,
    }


def summarize_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    """Counts only: questions, spans, grades, categories and provenance."""
    spans = [ev for q in dataset["questions"] for ev in q["evidence"]]
    by_category: dict[str, int] = {}
    for q in dataset["questions"]:
        by_category[q["category"]] = by_category.get(q["category"], 0) + 1
    provenance: dict[str, int] = {}
    for ev in spans:
        kind = dataset["canonical_sources"][ev["doc"]]["type"]
        provenance[kind] = provenance.get(kind, 0) + 1
    return {
        "files": dataset["files"],
        "questions": len(dataset["questions"]),
        "spans": len(spans),
        "grade2_spans": sum(1 for ev in spans if ev["grade"] == 2),
        "grade1_spans": sum(1 for ev in spans if ev["grade"] == 1),
        "questions_by_category": by_category,
        "spans_by_provenance": provenance,
    }


def question_split(question: dict[str, Any], version: int) -> str | None:
    """Split of a question: its ``split`` field, else development for the locked v4 baseline."""
    split = question.get("split")
    if split is not None:
        return split
    return DEFAULT_SPLIT if version == 4 else None


def select_split(dataset: dict[str, Any], split: str, allow_holdout: bool = False) -> dict[str, Any]:
    """Return a new dataset containing only the questions of ``split``.

    The holdout split is refused unless ``allow_holdout`` is set. The input is
    never mutated. Messages carry IDs and counts only.
    """
    if split not in SPLITS:
        raise DatasetError("invalid split name; expected one of " + ", ".join(SPLITS))
    if split == HOLDOUT and not allow_holdout:
        raise DatasetError("holdout access is refused unless explicitly allowed (--split holdout --allow-holdout)")
    if allow_holdout and split != HOLDOUT:
        raise DatasetError("--allow-holdout is only valid with --split holdout")

    versions = dataset["question_versions"]
    assigned: list[tuple[dict[str, Any], str]] = []
    missing: list[str] = []
    for q in dataset["questions"]:
        found = question_split(q, versions[q["id"]])
        if found is None:
            missing.append(str(q["id"]))
        else:
            assigned.append((q, found))
    if missing:
        private_ids = private_ids_of(dataset)
        shown = redact_private_ids(", ".join(missing[:25]), private_ids)
        extra = "" if len(missing) <= 25 else f" (+{len(missing) - 25} more)"
        raise DatasetError(f"{len(missing)} question(s) have no split: {shown}{extra}")

    selected = [q for q, found in assigned if found == split]
    if not selected:
        raise DatasetError("no questions in the selected split")
    ids = {q["id"] for q in selected}
    excluded = {s: sum(1 for _, found in assigned if found == s) for s in SPLITS if s != split}
    result = dict(dataset)
    result["questions"] = selected
    result["question_files"] = {k: v for k, v in dataset["question_files"].items() if k in ids}
    result["question_versions"] = {k: v for k, v in versions.items() if k in ids}
    result["split_selection"] = {
        "split": split,
        "holdout_access": split == HOLDOUT,
        "questions_selected": len(selected),
        "questions_total": len(assigned),
        "excluded_by_split": excluded,
        "note": "The held-out split is not blind: the dataset author has seen every question.",
    }
    return result


# ---------------------------------------------------------------------------
# Span -> chunk credit derivation
# ---------------------------------------------------------------------------


def _chunk_order_key(record: ChunkRecord) -> tuple[int, str]:
    try:
        return (int(record.chunk_id.rsplit(":", 1)[1]), record.chunk_id)
    except (IndexError, ValueError):
        return (0, record.chunk_id)


def stitch_chunks(texts: list[str]) -> str:
    """Stitch normalized chunk texts by overlap (largest j >= 20 with t.endswith(c[:j]))."""
    if not texts:
        raise ValueError("no chunks")
    stitched = texts[0]
    for chunk in texts[1:]:
        limit = min(len(stitched), len(chunk))
        for j in range(limit, MIN_STITCH_OVERLAP - 1, -1):
            if stitched.endswith(chunk[:j]):
                stitched += chunk[j:]
                break
        else:
            raise ValueError("no overlap")
    return stitched


def _canonical_page(
    source: dict[str, Any],
    page: int,
    page_chunks: list[ChunkRecord],
    pdf_page_text_fn: Callable[[str, int], str],
) -> tuple[str | None, str | None]:
    if source["type"] == "pdf_reextraction":
        try:
            raw = pdf_page_text_fn(source["path"], page)
        except Exception as exc:  # noqa: BLE001 - report type only, never details
            return None, f"canonical page text unavailable ({type(exc).__name__})"
        if not isinstance(raw, str):
            return None, "canonical page text unavailable"
        return normalize_n2(raw), None
    if not page_chunks:
        return None, "no indexed chunks for the page"
    try:
        return stitch_chunks([normalize_n2(r.text) for r in page_chunks]), None
    except ValueError:
        return None, "chunks could not be stitched"


def _word_matches(text: str, span: str) -> tuple[int, int]:
    """Return (count, first_index_in_text) of whole-word occurrences of span.

    The search runs on a space-padded copy. The needle's leading space aligns with
    the padded text's leading space, so the found position equals the zero-based
    index of the span's first character in the UNPADDED text. ``-1`` if absent.
    """
    padded = f" {text} "
    needle = f" {span} "
    pos = padded.find(needle)
    first = pos
    count = 0
    while pos != -1:
        count += 1
        pos = padded.find(needle, pos + 1)
    return count, first


def derive_credits(
    dataset: dict[str, Any],
    records: list[ChunkRecord],
    pdf_page_text_fn: Callable[[str, int], str],
) -> dict[str, Any]:
    """Credit each span to the chunks that wholly contain it.

    Returns ``span_chunks`` (span id -> chunk ids), ``chunk_grades``
    (question id -> {chunk id: grade}), ``partials`` (reported, never
    credited) and ``span_locations`` (span id -> doc, page and the span's
    start/end offsets in the N2 canonical page text). Missing, ambiguous, uncovered or unlocatable spans raise
    DatasetError (IDs only).
    """
    by_page: dict[tuple[str, int], list[ChunkRecord]] = {}
    for record in records:
        by_page.setdefault((record.document_name, record.page_number), []).append(record)
    for chunks in by_page.values():
        chunks.sort(key=_chunk_order_key)
    chunk_n2 = {r.chunk_id: normalize_n2(r.text) for r in records}

    span_chunks: dict[str, list[str]] = {}
    chunk_grades: dict[str, dict[str, int]] = {}
    partials: list[dict[str, Any]] = []
    span_locations: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    page_cache: dict[tuple[str, int], tuple[str | None, str | None]] = {}
    unlocatable_reported: set[str] = set()

    for question in dataset["questions"]:
        grades = chunk_grades.setdefault(question["id"], {})
        for ev in question["evidence"]:
            sid = ev["id"]
            key = (ev["doc"], ev["page"])
            page_chunks = by_page.get(key, [])
            if key not in page_cache:
                page_cache[key] = _canonical_page(
                    dataset["canonical_sources"][ev["doc"]], ev["page"], page_chunks, pdf_page_text_fn
                )
            text, error = page_cache[key]
            if text is None:
                problems.append(f"{sid}: {error}")
                continue
            span = normalize_n2(ev["span"])
            if not span:
                problems.append(f"{sid}: span empty after normalization")
                continue
            count, start = _word_matches(text, span)
            if count == 0:
                problems.append(f"{sid}: missing")
                continue
            if count > 1:
                problems.append(f"{sid}: ambiguous ({count} matches)")
                continue
            end = start + len(span)
            credited: list[str] = []
            for record in page_chunks:
                cn = chunk_n2[record.chunk_id]
                cs = text.find(cn)
                if cs == -1 or text.find(cn, cs + 1) != -1:
                    # Not found, or found more than once: never guess a location.
                    if record.chunk_id not in unlocatable_reported:
                        unlocatable_reported.add(record.chunk_id)
                        reason = (
                            "not locatable"
                            if cs == -1
                            else "location is ambiguous (appears more than once)"
                        )
                        problems.append(f"{record.chunk_id}: chunk {reason} in canonical page text")
                    continue
                ce = cs + len(cn)
                if cs <= start and end <= ce:
                    credited.append(record.chunk_id)
                else:
                    overlap = min(end, ce) - max(start, cs)
                    if overlap > 0:
                        partials.append(
                            {
                                "question_id": question["id"],
                                "span_id": sid,
                                "chunk_id": record.chunk_id,
                                "overlap_fraction": round(overlap / len(span), PARTIAL_PRECISION),
                            }
                        )
            if not credited:
                problems.append(f"{sid}: uncovered (no chunk wholly contains the span)")
                continue
            span_chunks[sid] = credited
            span_locations[sid] = {"doc": ev["doc"], "page": ev["page"], "start": start, "end": end}
            for chunk_id in credited:
                grades[chunk_id] = max(grades.get(chunk_id, 0), ev["grade"])

    if problems:
        shown = "; ".join(problems[:25])
        extra = "" if len(problems) <= 25 else f" (+{len(problems) - 25} more)"
        raise DatasetError(f"{len(problems)} span problem(s): {shown}{extra}")

    return {
        "span_chunks": span_chunks,
        "chunk_grades": chunk_grades,
        "partials": partials,
        "span_locations": span_locations,
    }


def make_pdf_page_text_fn(root: Path) -> Callable[[str, int], str]:
    """Return fn(relative_pdf_path, page) -> raw page text via the app's PDF_Parser."""
    cache: dict[str, dict[int, str]] = {}

    def fn(rel_path: str, page: int) -> str:
        if rel_path not in cache:
            from src.ingestion.pdf_parser import PDF_Parser  # lazy: imports PyMuPDF

            path = Path(rel_path)
            if not path.is_absolute():
                path = root / path
            pages = PDF_Parser().parse(path.read_bytes(), path.name)
            cache[rel_path] = {p.page_number: p.text for p in pages}
        return cache[rel_path][page]

    return fn


# ---------------------------------------------------------------------------
# Collection access (read-only) and chunk-id resolution
# ---------------------------------------------------------------------------


def _read_metric(collection: Any) -> tuple[str, str]:
    config = getattr(collection, "configuration_json", None)
    if isinstance(config, dict):
        hnsw = config.get("hnsw")
        if isinstance(hnsw, dict) and isinstance(hnsw.get("space"), str):
            return hnsw["space"], "configuration_json.hnsw.space"
    metadata = getattr(collection, "metadata", None)
    if isinstance(metadata, dict) and isinstance(metadata.get("hnsw:space"), str):
        return metadata["hnsw:space"], "collection.metadata.hnsw:space"
    return "unknown", "unavailable"


def read_collection_info(
    persist_path: str | Path,
    collection_name: str,
    client_factory: Callable[[str], Any] | None = None,
) -> CollectionInfo:
    """Open an EXISTING collection read-only and read metric + chunk records.

    Uses ``get_collection`` only (never get_or_create_collection) and refuses a
    non-existent persist directory so nothing is created on a typo.
    """
    if not Path(persist_path).is_dir():
        raise CollectionError("persist path does not exist")
    try:
        if client_factory is None:
            import chromadb  # lazy

            client = chromadb.PersistentClient(path=str(persist_path))
        else:
            client = client_factory(str(persist_path))
        collection = client.get_collection(name=collection_name)
    except Exception as exc:  # noqa: BLE001
        raise CollectionError(f"collection not found or unreadable ({type(exc).__name__})") from None

    metric, source = _read_metric(collection)
    if metric != "cosine":
        raise CollectionError(f"collection metric is '{metric}', expected 'cosine'")

    try:
        stored = collection.get(include=["metadatas"])
        ids = list(stored.get("ids") or [])
        metadatas = list(stored.get("metadatas") or [])
        if len(ids) != len(metadatas):
            raise CollectionError("collection ids and metadata length differ")
        records = [
            ChunkRecord(
                chunk_id=str(cid),
                document_name=str(meta["document_name"]),
                page_number=int(meta["page_number"]),
                text=str(meta["chunk_text"]),
            )
            for cid, meta in zip(ids, metadatas)
        ]
    except CollectionError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CollectionError(f"collection records unreadable ({type(exc).__name__})") from None
    if not records:
        raise CollectionError("collection is empty")
    return CollectionInfo(name=collection_name, metric=metric, metric_source=source, records=records)


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_chunk_resolver(records: list[ChunkRecord]) -> Callable[[Any], str]:
    """Map a RetrievedChunk (no id of its own) to its Chroma id via doc/page/text hash."""
    index: dict[tuple[str, int, str], list[str]] = {}
    for record in records:
        key = (record.document_name, record.page_number, _text_digest(record.text))
        index.setdefault(key, []).append(record.chunk_id)

    def resolve(retrieved: Any) -> str:
        chunk = retrieved.chunk
        key = (chunk.document_name, int(chunk.page_number), _text_digest(chunk.chunk_text))
        ids = index.get(key, [])
        if len(ids) != 1:
            raise EvaluationError("a retrieved chunk could not be mapped to a unique collection record")
        return ids[0]

    return resolve


def make_caching_provider(inner: Any) -> Any:
    """Wrap an EmbeddingProvider so each distinct query is embedded exactly once."""
    from src.embeddings.base import EmbeddingProvider  # lazy

    class _CachingProvider(EmbeddingProvider):
        def __init__(self, wrapped: Any) -> None:
            self._inner = wrapped
            self._cache: dict[str, list[float]] = {}
            self.inner_calls = 0

        @property
        def provider_name(self) -> str:
            return self._inner.provider_name

        @property
        def model_name(self) -> str:
            return self._inner.model_name

        @property
        def dimension(self) -> int:
            return self._inner.dimension

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return self._inner.embed_texts(texts)

        def embed_query(self, text: str) -> list[float]:
            if text not in self._cache:
                self.inner_calls += 1
                self._cache[text] = list(self._inner.embed_query(text))
            return list(self._cache[text])

    return _CachingProvider(inner)


# ---------------------------------------------------------------------------
# Metrics (pure)
# ---------------------------------------------------------------------------


def build_question_context(question: dict[str, Any], credits: dict[str, Any]) -> dict[str, Any]:
    spans = [
        {
            "id": ev["id"],
            "grade": ev["grade"],
            "group": ev.get("group"),
            "chunk_ids": set(credits["span_chunks"].get(ev["id"], [])),
        }
        for ev in question["evidence"]
    ]
    components = {
        name: [set(credits["span_chunks"].get(sid, [])) for sid in span_ids]
        for name, span_ids in (question.get("components") or {}).items()
    }
    return {
        "id": question["id"],
        "chunk_grades": dict(credits["chunk_grades"].get(question["id"], {})),
        "spans": spans,
        "components": components,
    }


def evaluate_ranking(
    ctx: dict[str, Any], ranking: list[dict[str, Any]], k: int
) -> dict[str, Any]:
    """Metrics for one ranked list. ``ranking`` items: {"chunk_id", "score"} in rank order.

    Order and scores are preserved exactly; nothing is sorted or filtered.
    """
    grades = ctx["chunk_grades"]
    entries = [
        {
            "rank": position,
            "chunk_id": item["chunk_id"],
            "score": item["score"],
            "grade": grades.get(item["chunk_id"], 0),
        }
        for position, item in enumerate(ranking, start=1)
    ]
    top = entries[:k]
    top_ids = {e["chunk_id"] for e in top}

    result: dict[str, Any] = {
        "ranking": entries,
        "top_k_chunk_ids": [e["chunk_id"] for e in top],
        "top1_chunk_id": entries[0]["chunk_id"] if entries else None,
        "top1_score": entries[0]["score"] if entries else None,
    }
    for mode in MODES:
        min_grade = MODE_MIN_GRADE[mode]
        total = sum(1 for g in grades.values() if g >= min_grade)
        first = next((e["rank"] for e in entries if e["grade"] >= min_grade), None)
        in_top = sum(1 for e in top if e["grade"] >= min_grade)
        spans = [s for s in ctx["spans"] if s["grade"] >= min_grade]
        represented = sum(1 for s in spans if s["chunk_ids"] & top_ids)
        result[mode] = {
            "total_relevant_chunks": total,
            "first_relevant_rank": first,
            "reciprocal_rank": ((1.0 / first) if first else 0.0) if total > 0 else None,
            "relevant_in_top_k": in_top,
            "recall_at_k": (in_top / total) if total else None,
            "irrelevant_in_top_k": len(top) - in_top,
            "evidence_spans_total": len(spans),
            "evidence_spans_represented": represented,
            "evidence_recall_at_k": (represented / len(spans)) if spans else None,
        }

    groups: dict[str, dict[str, int]] = {}
    for s in ctx["spans"]:
        if s["grade"] == 2 and s["group"]:
            g = groups.setdefault(s["group"], {"total": 0, "represented": 0})
            g["total"] += 1
            g["represented"] += 1 if s["chunk_ids"] & top_ids else 0
    result["group_recall"] = {
        name: {**g, "recall": g["represented"] / g["total"]} for name, g in groups.items()
    }
    result["group_coverage"] = (
        sum(1 for g in groups.values() if g["represented"] > 0) / len(groups) if groups else None
    )

    components: dict[str, dict[str, Any]] = {}
    for name, span_sets in (ctx.get("components") or {}).items():
        represented = sum(1 for chunk_ids in span_sets if chunk_ids & top_ids)
        components[name] = {
            "spans": len(span_sets),
            "represented": represented,
            "covered": represented == len(span_sets),
        }
    result["components"] = components
    if components:
        full = sum(1 for c in components.values() if c["covered"])
        none_ = sum(1 for c in components.values() if c["represented"] == 0)
        result["component_coverage"] = {
            "components": len(components),
            "fully_covered": full,
            "partially_covered": len(components) - full - none_,
            "not_covered": none_,
            "complete": full == len(components),
        }
    else:
        result["component_coverage"] = None
    return result


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def aggregate_results(items: list[tuple[str, dict[str, Any]]], mode: str) -> dict[str, Any]:
    """Aggregate ``(category, evaluate_ranking result)`` pairs for one mode."""
    answerable = [
        r[mode] for c, r in items if c not in SEPARATELY_SCORED and r[mode]["total_relevant_chunks"] > 0
    ]
    without = sum(
        1 for c, r in items if c not in SEPARATELY_SCORED and r[mode]["total_relevant_chunks"] == 0
    )
    ooc = [r for c, r in items if c == OUT_OF_CORPUS]
    premise = [r[mode] for c, r in items if c == PREMISE_CORRECTION]
    with_components = [r["component_coverage"] for _c, r in items if r.get("component_coverage")]
    evidence = [m["evidence_recall_at_k"] for m in answerable if m["evidence_recall_at_k"] is not None]
    top1 = [r["top1_score"] for r in ooc if r["top1_score"] is not None]
    return {
        "questions": len(items),
        "questions_with_relevant_chunks": len(answerable),
        "questions_without_relevant_chunks_in_mode": without,
        "questions_with_no_relevant_in_ranking": sum(
            1 for m in answerable if m["first_relevant_rank"] is None
        ),
        "mrr": _mean([m["reciprocal_rank"] for m in answerable]),
        "mean_recall_at_k": _mean([m["recall_at_k"] for m in answerable]),
        "mean_evidence_recall_at_k": _mean(evidence),
        "mean_irrelevant_in_top_k": _mean([m["irrelevant_in_top_k"] for m in answerable]),
        "total_irrelevant_in_top_k": sum(m["irrelevant_in_top_k"] for m in answerable),
        "out_of_corpus": {
            "questions": len(ooc),
            "mean_irrelevant_in_top_k": _mean([r[mode]["irrelevant_in_top_k"] for r in ooc]),
            "total_irrelevant_in_top_k": sum(r[mode]["irrelevant_in_top_k"] for r in ooc),
            "top1_score": {
                "min": min(top1) if top1 else None,
                "mean": _mean(top1),
                "max": max(top1) if top1 else None,
            },
        },
        "premise_correction": {
            "questions": len(premise),
            "mrr": _mean([m["reciprocal_rank"] for m in premise if m["reciprocal_rank"] is not None]),
            "mean_evidence_recall_at_k": _mean(
                [m["evidence_recall_at_k"] for m in premise if m["evidence_recall_at_k"] is not None]
            ),
            "questions_with_no_relevant_in_ranking": sum(1 for m in premise if m["first_relevant_rank"] is None),
        },
        "component_coverage": {
            "questions": len(with_components),
            "complete": sum(1 for c in with_components if c["complete"]),
            "mean_fraction_fully_covered": _mean(
                [c["fully_covered"] / c["components"] for c in with_components]
            ),
        },
    }


def _aggregate_view(items: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    categories: list[str] = []
    for category, _ in items:
        if category not in categories:
            categories.append(category)
    out: dict[str, Any] = {}
    for mode in MODES:
        out[mode] = {
            "overall": aggregate_results(items, mode),
            "by_category": {
                c: aggregate_results([(cc, r) for cc, r in items if cc == c], mode)
                for c in categories
            },
        }
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_evaluation(
    dataset: dict[str, Any],
    collection: CollectionInfo,
    credits: dict[str, Any],
    retrieve_fn: Callable[[str], list[Any]],
    full_ranking_fn: Callable[[str], list[Any]],
    *,
    top_k: int,
    min_relevance_score: float | None,
    embedding_provider: str,
    embedding_model: str,
    started_at: datetime,
) -> dict[str, Any]:
    """Evaluate every question and return the (privacy-safe) report dict.

    ``retrieve_fn(question_text)`` must be the application path
    (``Retrieval_Service.retrieve``). ``full_ranking_fn(question_text)`` returns
    ALL chunks ranked with the same query embedding. Both return objects with
    ``.chunk`` (document_name, page_number, chunk_text) and ``.score``.
    """
    resolve = build_chunk_resolver(collection.records)
    record_order = [r.chunk_id for r in collection.records]
    questions_out: list[dict[str, Any]] = []
    app_items: list[tuple[str, dict[str, Any]]] = []
    diag_items: list[tuple[str, dict[str, Any]]] = []

    for question in dataset["questions"]:
        ctx = build_question_context(question, credits)
        text = question["question"]
        app = [{"chunk_id": resolve(rc), "score": float(rc.score)} for rc in retrieve_fn(text)]
        diag = [{"chunk_id": resolve(rc), "score": float(rc.score)} for rc in full_ranking_fn(text)]
        if len(diag) != collection.count or len({d["chunk_id"] for d in diag}) != collection.count:
            raise EvaluationError("diagnostic ranking does not cover every chunk exactly once")
        app_res = evaluate_ranking(ctx, app, top_k)
        diag_res = evaluate_ranking(ctx, diag, top_k)
        app_ids = [a["chunk_id"] for a in app]
        diag_top = [d["chunk_id"] for d in diag[:top_k]]
        matches = app_ids == diag_top if min_relevance_score is None else app_ids == diag_top[: len(app_ids)]

        app_items.append((question["category"], app_res))
        diag_items.append((question["category"], diag_res))
        questions_out.append(
            {
                "id": question["id"],
                "category": question["category"],
                "expected": question["expected"],
                "relevant_chunk_ids": {
                    mode: [
                        cid
                        for cid in record_order
                        if ctx["chunk_grades"].get(cid, 0) >= MODE_MIN_GRADE[mode]
                    ]
                    for mode in MODES
                },
                "partial_overlaps": [
                    {k: v for k, v in p.items() if k != "question_id"}
                    for p in credits["partials"]
                    if p["question_id"] == question["id"]
                ],
                "application": app_res,
                "diagnostic": diag_res,
                "application_matches_diagnostic": matches,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp": started_at.isoformat(timespec="seconds"),
        "collection": {
            "name": collection.name,
            "metric": collection.metric,
            "metric_source": collection.metric_source,
            "record_count": collection.count,
        },
        "embedding": {"provider": embedding_provider, "model": embedding_model},
        "retrieval": {"top_k": top_k, "min_relevance_score": min_relevance_score},
        "dataset": summarize_dataset(dataset),
        "category_mapping_v4_to_v5": dict(CATEGORY_MAP_V4_TO_V5),
        "partial_overlap_count": len(credits["partials"]),
        "notes": list(NOTES),
        "questions": questions_out,
        "aggregates": {
            "application": _aggregate_view(app_items),
            "diagnostic": _aggregate_view(diag_items),
        },
    }


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    """Markdown rendering. IDs, ranks, scores, grades and aggregates only."""
    c = report["collection"]
    lines: list[str] = ["# Retrieval baseline report", ""]
    lines += [
        f"- Timestamp: {report['timestamp']}",
        f"- Collection: {c['name']} (metric: {c['metric']}, records: {c['record_count']})",
        f"- Embedding: {report['embedding']['provider']} / {report['embedding']['model']}",
        f"- top_k: {report['retrieval']['top_k']}",
        f"- min_relevance_score: {_fmt(report['retrieval']['min_relevance_score'])}",
    ]
    sel = report.get("split_selection")
    if sel:
        lines.append(
            f"- Split: {sel['split']} ({sel['questions_selected']} of {sel['questions_total']} questions; "
            f"holdout access: {'yes' if sel['holdout_access'] else 'no'})"
        )
        if sel["holdout_access"]:
            lines.append(f"- Note: {sel['note']}")
    d = report["dataset"]
    lines += [
        f"- Dataset: {d['questions']} questions, {d['spans']} spans "
        f"({d['grade2_spans']} grade-2, {d['grade1_spans']} grade-1)",
        f"- Spans by provenance: {json.dumps(d['spans_by_provenance'], sort_keys=True)}",
        f"- Partial overlaps (reported, not credited): {report['partial_overlap_count']}",
        "",
        "## Notes",
        "",
    ]
    lines += [f"- {n}" for n in report["notes"]]

    for view in ("application", "diagnostic"):
        for mode in MODES:
            agg = report["aggregates"][view][mode]
            lines += [
                "",
                f"## Aggregates: {view} / {mode}",
                "",
                "| scope | Qs with relevant | MRR | mean recall@k | mean evidence recall@k | mean irrelevant@k |",
                "|---|---|---|---|---|---|",
            ]
            scopes = [("overall", agg["overall"])] + list(agg["by_category"].items())
            for name, a in scopes:
                lines.append(
                    f"| {name} | {a['questions_with_relevant_chunks']} | {_fmt(a['mrr'])} | "
                    f"{_fmt(a['mean_recall_at_k'])} | {_fmt(a['mean_evidence_recall_at_k'])} | "
                    f"{_fmt(a['mean_irrelevant_in_top_k'])} |"
                )
            o = agg["overall"]["out_of_corpus"]
            lines += [
                "",
                f"Out-of-corpus ({o['questions']} questions): mean irrelevant@k "
                f"{_fmt(o['mean_irrelevant_in_top_k'])}, top-1 score "
                f"min {_fmt(o['top1_score']['min'])} / mean {_fmt(o['top1_score']['mean'])} / "
                f"max {_fmt(o['top1_score']['max'])} (not calibrated).",
            ]

    for view in ("application", "diagnostic"):
        lines += [
            "",
            f"## Per question: {view}",
            "",
            "| id | category | S rank | S RR | S recall | S evid | S irrel | "
            "L rank | L RR | L recall | L evid | L irrel | top1 score | grades by rank |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for q in report["questions"]:
            v = q[view]
            s, l = v["strict"], v["lenient"]
            grades = "".join(str(e["grade"]) for e in v["ranking"])
            lines.append(
                f"| {q['id']} | {q['category']} | {_fmt(s['first_relevant_rank'])} | "
                f"{_fmt(s['reciprocal_rank'])} | {_fmt(s['recall_at_k'])} | "
                f"{_fmt(s['evidence_recall_at_k'])} | {s['irrelevant_in_top_k']} | "
                f"{_fmt(l['first_relevant_rank'])} | {_fmt(l['reciprocal_rank'])} | "
                f"{_fmt(l['recall_at_k'])} | {_fmt(l['evidence_recall_at_k'])} | "
                f"{l['irrelevant_in_top_k']} | {_fmt(v['top1_score'])} | {grades} |"
            )

    premise_rows = [q for q in report["questions"] if q["category"] == PREMISE_CORRECTION]
    if premise_rows:
        lines += [
            "",
            "## Premise-correction cases (excluded from answerable and out-of-corpus aggregates)",
            "",
            "| id | view | S rank | S RR | S evid | L rank | L evid |",
            "|---|---|---|---|---|---|---|",
        ]
        for q in premise_rows:
            for view in ("application", "diagnostic"):
                s, l = q[view]["strict"], q[view]["lenient"]
                lines.append(
                    f"| {q['id']} | {view} | {_fmt(s['first_relevant_rank'])} | {_fmt(s['reciprocal_rank'])} | "
                    f"{_fmt(s['evidence_recall_at_k'])} | {_fmt(l['first_relevant_rank'])} | "
                    f"{_fmt(l['evidence_recall_at_k'])} |"
                )
    component_rows = [q for q in report["questions"] if q["application"].get("component_coverage")]
    if component_rows:
        lines += [
            "",
            "## Component coverage (top-k, application view; counts only)",
            "",
            "| id | components | fully covered | partially covered | not covered | complete |",
            "|---|---|---|---|---|---|",
        ]
        for q in component_rows:
            cc = q["application"]["component_coverage"]
            lines.append(
                f"| {q['id']} | {cc['components']} | {cc['fully_covered']} | {cc['partially_covered']} | "
                f"{cc['not_covered']} | {'yes' if cc['complete'] else 'no'} |"
            )

    partial_rows = [
        (q["id"], p) for q in report["questions"] for p in q["partial_overlaps"]
    ]
    if partial_rows:
        lines += ["", "## Partial overlaps (not credited)", "", "| question | span | chunk | overlap |", "|---|---|---|---|"]
        for qid, p in partial_rows:
            lines.append(f"| {qid} | {p['span_id']} | {p['chunk_id']} | {_fmt(p['overlap_fraction'])} |")
    lines.append("")
    return "\n".join(lines)


def write_reports(report: dict[str, Any], output_dir: str | Path, stamp: str) -> tuple[Path, Path]:
    """Write timestamped JSON and Markdown. Files are created exclusively (never overwritten)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"retrieval_baseline_{stamp}.json"
    md_path = out / f"retrieval_baseline_{stamp}.md"
    with open(json_path, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    with open(md_path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(render_markdown(report))
    return json_path, md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrieval-only baseline evaluator (no LLM calls).")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--persist-path", default=None, help="Chroma directory (default: <project>/chroma_db)")
    parser.add_argument("--public", default=None, help="public dataset path")
    parser.add_argument("--private", default=None, help="private dataset path")
    parser.add_argument("--public-only", action="store_true", help="skip the private dataset")
    parser.add_argument("--output-dir", default=None, help="report directory (default: <project>/eval/results)")
    parser.add_argument("--online", action="store_true", help="allow model downloads (default: offline)")
    parser.add_argument(
        "--split", choices=SPLITS, default=DEFAULT_SPLIT,
        help="dataset split to evaluate (default: development; holdout also needs --allow-holdout)",
    )
    parser.add_argument(
        "--allow-holdout", action="store_true", help="explicitly allow evaluating the held-out split"
    )
    return parser.parse_args(argv)


def _resolve(value: str | None, default: str) -> Path:
    return Path(value) if value else _PROJECT_ROOT / default


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.online:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    private_path_for_redaction: Path | None = None
    try:
        persist_path = _resolve(args.persist_path, DEFAULT_PERSIST_PATH)
        private = None if args.public_only else _resolve(args.private, DEFAULT_PRIVATE)
        private_path_for_redaction = private
        dataset = load_dataset(_resolve(args.public, DEFAULT_PUBLIC), private)
        dataset = select_split(dataset, args.split, args.allow_holdout)
        info = read_collection_info(persist_path, args.collection)
        credits = derive_credits(dataset, info.records, make_pdf_page_text_fn(_PROJECT_ROOT))

        from src.config import Config  # lazy
        from src.embeddings.base import build_embedding_provider
        from src.retrieval.service import Retrieval_Service
        from src.vectorstore.chroma_store import VectorStore

        config = Config.from_env()
        provider = make_caching_provider(build_embedding_provider(config))
        store = VectorStore(persist_path=str(persist_path), collection_name=args.collection)
        service = Retrieval_Service(config, store, provider)

        started = datetime.now()
        report = run_evaluation(
            dataset,
            info,
            credits,
            service.retrieve,
            lambda text: store.query(provider.embed_query(text), top_k=info.count),
            top_k=config.top_k,
            min_relevance_score=config.min_relevance_score,
            embedding_provider=config.embedding_provider,
            embedding_model=config.embedding_model,
            started_at=started,
        )
        report["split_selection"] = dataset["split_selection"]
        if provider.inner_calls != len(dataset["questions"]):
            raise EvaluationError("query embeddings were not computed exactly once per question")
        json_path, md_path = write_reports(report, _resolve(args.output_dir, DEFAULT_OUTPUT_DIR), started.strftime("%Y%m%d_%H%M%S"))
    except (DatasetError, CollectionError, EvaluationError) as exc:
        ids = private_ids_from_file(private_path_for_redaction) if private_path_for_redaction else set()
        print(f"error: {redact_private_ids(str(exc), ids)}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - never echo details (may contain private data)
        print(f"error: unexpected {type(exc).__name__}", file=sys.stderr)
        return 2
    print(f"collection={info.name} metric={info.metric} records={info.count}")
    print(f"split={args.split} questions={len(dataset['questions'])}")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
