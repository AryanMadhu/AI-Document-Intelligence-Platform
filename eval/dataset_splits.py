"""Fact-cluster split infrastructure for the relevance datasets (Phase 4B).

Questions are grouped into *fact clusters*, and each cluster is assigned to
exactly one split (development, validation or holdout), so questions that
depend on the same evidence never end up in different splits.

Two questions join the same cluster when any of these hold:

* they share an explicit ``fact_cluster`` tag;
* one is a ``variant_of`` the other;
* a grade-2 span of one overlaps a grade-2 span of the other on the same
  (doc, page). With span locations from ``derive_credits`` (``--check-spans``)
  overlap means overlapping character ranges in the canonical page text.
  Without them, a text fallback is used: the N2-normalized spans share a
  contiguous run of at least ``MIN_SHARED_WORDS`` words (or the whole shorter
  span).

Sharing a chunk is not treated as leakage (the corpus has only 18 chunks);
sharing a fact is.

Locked baseline: a question is locked to development when it carries
``"locked": true`` or comes from a schema-version-4 file (the frozen
24-question baseline). No question IDs are hard-coded here.

Privacy: cluster IDs are opaque (a hash of the member question IDs), never a
question ID or a ``fact_cluster`` tag, and a cluster may not mix public and
private questions. The public manifest therefore never names private
questions, tags or categories.

Commands (output carries IDs and counts only, never question or span text;
console output never names private question IDs in the cluster summary):

    python eval/dataset_splits.py validate [--manifest PATH ...] [--check-spans]
    python eval/dataset_splits.py assign --salt SALT --targets FILE

``--check-spans`` reads the production collection read-only (get_collection)
and the public PDFs to run the full span validation; nothing is written to
Chroma and no model is loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

MANIFEST_VERSION = 1
MIN_SHARED_WORDS = 5
SPLITS = ("development", "validation", "holdout")
DEFAULT_PUBLIC = "eval/relevance_set_public.json"
DEFAULT_PRIVATE = "eval/relevance_set_private.json"
DEFAULT_PUBLIC_MANIFEST = "eval/split_manifest_public.json"
DEFAULT_PRIVATE_MANIFEST = "eval/private/split_manifest_private.json"
DEFAULT_PERSIST_PATH = "chroma_db"
DEFAULT_COLLECTION = "documents_cosine"

CLUSTER_ID_PREFIX = "fc-"
CLUSTER_ID_HEX = 12


def opaque_cluster_id(question_ids: list[str]) -> str:
    """Deterministic, opaque cluster id: a hash of the sorted member question IDs."""
    blob = "\n".join(sorted(question_ids)).encode("utf-8")
    return CLUSTER_ID_PREFIX + hashlib.sha256(blob).hexdigest()[:CLUSTER_ID_HEX]


def is_locked(question: dict[str, Any], dataset: dict[str, Any]) -> bool:
    """Locked to development: explicit ``locked: true`` or from a version-4 file."""
    if question.get("locked") is True:
        return True
    return dataset.get("question_versions", {}).get(question.get("id")) == 4


def locked_ids(dataset: dict[str, Any]) -> set[str]:
    return {q["id"] for q in dataset["questions"] if is_locked(q, dataset)}


def check_mixed_clusters(dataset: dict[str, Any], clusters: list[dict[str, Any]]) -> list[str]:
    """Problems for clusters mixing public and private questions (private IDs never named)."""
    files = dataset.get("question_files") or {}
    problems = []
    for c in clusters:
        labels = {files.get(q) for q in c["question_ids"]}
        if "private" in labels and (labels - {"private"}):
            public = sorted(q for q in c["question_ids"] if files.get(q) != "private")
            n_private = len(c["question_ids"]) - len(public)
            problems.append(
                f"privacy: a fact cluster mixes public and private questions "
                f"(public: {', '.join(public)}; private members: {n_private})"
            )
    return problems


class SplitError(Exception):
    """Split, manifest or leakage problem. Messages carry public IDs and counts only; private question IDs are redacted."""


_RB: Any = None


def _rb() -> Any:
    """Load eval/retrieval_baseline.py by path (eval/ is not a package)."""
    global _RB
    if _RB is None:
        name = "eval_retrieval_baseline_for_splits"
        spec = importlib.util.spec_from_file_location(name, _PROJECT_ROOT / "eval" / "retrieval_baseline.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _RB = module
    return _RB


def _raise_if(problems: list[str], what: str, private_ids: Any = ()) -> None:
    if problems:
        if private_ids:
            rb = _rb()
            problems = [rb.redact_private_ids(p, private_ids) for p in problems]
        shown = "; ".join(problems[:25])
        extra = "" if len(problems) <= 25 else f" (+{len(problems) - 25} more)"
        raise SplitError(f"{len(problems)} {what} problem(s): {shown}{extra}")


# ---------------------------------------------------------------------------
# Fact clusters
# ---------------------------------------------------------------------------


def longest_common_run(a: list[str], b: list[str]) -> int:
    """Length of the longest contiguous common word run of two word lists."""
    best = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def spans_overlap(
    a: dict[str, Any], b: dict[str, Any], locations: dict[str, dict[str, Any]] | None = None
) -> bool:
    """True when two evidence entries refer to overlapping text on the same (doc, page)."""
    if a["doc"] != b["doc"] or a["page"] != b["page"]:
        return False
    if locations is not None and a["id"] in locations and b["id"] in locations:
        la, lb = locations[a["id"]], locations[b["id"]]
        return la["start"] < lb["end"] and lb["start"] < la["end"]
    normalize = _rb().normalize_n2
    wa, wb = normalize(a["span"]).split(), normalize(b["span"]).split()
    if not wa or not wb:
        return False
    return longest_common_run(wa, wb) >= min(MIN_SHARED_WORDS, len(wa), len(wb))


def compute_fact_clusters(
    dataset: dict[str, Any], span_locations: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Group questions into fact clusters (see module docstring). Sorted by cluster id."""
    questions = dataset["questions"]
    by_id = {q["id"]: q for q in questions}
    parent = {qid: qid for qid in by_id}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    tagged: dict[str, list[str]] = {}
    for q in questions:
        tag = q.get("fact_cluster")
        if tag:
            tagged.setdefault(tag, []).append(q["id"])
        variant = q.get("variant_of")
        if variant in parent:
            union(q["id"], variant)
    for members in tagged.values():
        for other in members[1:]:
            union(members[0], other)

    grade2 = [(q["id"], ev) for q in questions for ev in q["evidence"] if ev.get("grade") == 2]
    for i in range(len(grade2)):
        qa, ea = grade2[i]
        for j in range(i + 1, len(grade2)):
            qb, eb = grade2[j]
            if qa != qb and spans_overlap(ea, eb, span_locations):
                union(qa, qb)

    groups: dict[str, list[str]] = {}
    for qid in by_id:
        groups.setdefault(find(qid), []).append(qid)
    clusters = []
    for members in groups.values():
        cluster_id = opaque_cluster_id(members)
        categories = [by_id[m]["category"] for m in members]
        category = sorted(set(categories), key=lambda c: (-categories.count(c), c))[0]
        clusters.append({"cluster_id": cluster_id, "category": category, "question_ids": sorted(members)})
    clusters.sort(key=lambda c: c["cluster_id"])
    ids = [c["cluster_id"] for c in clusters]
    if len(set(ids)) != len(ids):
        raise SplitError("cluster ids collide")
    return clusters


def check_multi_chunk(dataset: dict[str, Any], credits: dict[str, Any]) -> list[str]:
    """Problems for multi-chunk questions credited to fewer than two chunks."""
    problems = []
    for q in dataset["questions"]:
        if q.get("type") != "multi-chunk":
            continue
        chunks: set[str] = set()
        for ev in q["evidence"]:
            chunks.update(credits["span_chunks"].get(ev["id"], []))
        if len(chunks) < 2:
            problems.append(f"{q['id']}: multi-chunk question is credited to fewer than two chunks")
    private_ids = _rb().private_ids_of(dataset)
    if private_ids:
        rb = _rb()
        problems = [rb.redact_private_ids(p, private_ids) for p in problems]
    return problems


# ---------------------------------------------------------------------------
# Split resolution and leakage validation
# ---------------------------------------------------------------------------


def resolve_splits(
    dataset: dict[str, Any], manifest: dict[str, Any] | None = None
) -> tuple[dict[str, str], list[str]]:
    """Split per question from the question's ``split`` field and/or a manifest.

    Locked questions (see ``is_locked``) default to development and may not
    be anywhere else. Returns (splits, problems).
    """
    problems: list[str] = []
    manifest_questions = (manifest or {}).get("questions", {})
    known = {q["id"] for q in dataset["questions"]}
    for qid in sorted(manifest_questions):
        if qid not in known:
            problems.append(f"{qid}: manifest refers to an unknown question")
    splits: dict[str, str] = {}
    for q in dataset["questions"]:
        qid = q["id"]
        values = set()
        if q.get("split") is not None:
            values.add(q["split"])
        if qid in manifest_questions:
            values.add(manifest_questions[qid].get("split"))
        locked = is_locked(q, dataset)
        if not values and locked:
            values.add("development")
        if not values:
            problems.append(f"{qid}: no split assigned")
            continue
        if len(values) > 1:
            problems.append(f"{qid}: conflicting split assignments")
            continue
        value = values.pop()
        if value not in SPLITS:
            problems.append(f"{qid}: invalid split")
            continue
        if locked and value != "development":
            problems.append(f"{qid}: existing question must stay in development")
            continue
        splits[qid] = value
    private_ids = _rb().private_ids_of(dataset)
    if private_ids:
        rb = _rb()
        problems = [rb.redact_private_ids(p, private_ids) for p in problems]
    return splits, problems


def validate_splits(
    dataset: dict[str, Any], clusters: list[dict[str, Any]], manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Check split assignments and fact-cluster leakage. Raises SplitError (IDs only)."""
    splits, problems = resolve_splits(dataset, manifest)
    problems.extend(check_mixed_clusters(dataset, clusters))
    cluster_of = {qid: c["cluster_id"] for c in clusters for qid in c["question_ids"]}
    for c in clusters:
        used = sorted({splits[qid] for qid in c["question_ids"] if qid in splits})
        if len(used) > 1:
            problems.append(
                f"leakage: cluster {c['cluster_id']} spans {', '.join(used)} ({', '.join(c['question_ids'])})"
            )
    if manifest:
        for qid, entry in sorted(manifest.get("questions", {}).items()):
            recorded = entry.get("cluster_id")
            if qid in cluster_of and recorded is not None and recorded != cluster_of[qid]:
                problems.append(f"{qid}: manifest cluster is out of date")
    _raise_if(problems, "split", _rb().private_ids_of(dataset))
    by_id = {q["id"]: q for q in dataset["questions"]}
    counts: dict[str, dict[str, int]] = {s: {} for s in SPLITS}
    for qid, split in splits.items():
        category = by_id[qid]["category"]
        counts[split][category] = counts[split].get(category, 0) + 1
    return {
        "questions": len(splits),
        "clusters": len(clusters),
        "multi_question_clusters": [c for c in clusters if len(c["question_ids"]) > 1],
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Reproducible assignment and manifests
# ---------------------------------------------------------------------------


def _validate_targets(targets: Any) -> dict[str, dict[str, int]]:
    if not isinstance(targets, dict) or not targets:
        raise SplitError("targets must map category -> {split: count}")
    clean: dict[str, dict[str, int]] = {}
    for category, per_split in targets.items():
        if not isinstance(per_split, dict):
            raise SplitError(f"targets for {category} must be an object")
        for split, count in per_split.items():
            if split not in SPLITS:
                raise SplitError(f"targets for {category} use an invalid split")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise SplitError(f"targets for {category} must be non-negative integers")
        clean[category] = {s: int(per_split.get(s, 0)) for s in SPLITS}
    return clean


def assign_splits(
    dataset: dict[str, Any], clusters: list[dict[str, Any]], targets: Any, salt: str
) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    """Assign whole clusters to splits deterministically.

    Mixed public/private clusters are rejected. Clusters containing a locked
    question go to development; clusters with an
    explicit ``split`` on a member keep it. Remaining clusters are ordered by
    sha256(salt:cluster_id) and each goes to the split with the largest
    remaining quota for its category. Returns (assignment, remaining quota).
    """
    if not isinstance(salt, str) or not salt.strip():
        raise SplitError("a non-empty salt is required")
    remaining = _validate_targets(targets)
    _raise_if(check_mixed_clusters(dataset, clusters), "privacy")
    by_id = {q["id"]: q for q in dataset["questions"]}
    locked = locked_ids(dataset)
    assignment: dict[str, str] = {}

    def take(cluster: dict[str, Any], split: str) -> None:
        for qid in cluster["question_ids"]:
            assignment[qid] = split
            category = by_id[qid]["category"]
            if category in remaining:
                remaining[category][split] -= 1

    free = []
    for cluster in clusters:
        fixed = {by_id[q]["split"] for q in cluster["question_ids"] if by_id[q].get("split") is not None}
        if any(q in locked for q in cluster["question_ids"]):
            fixed.add("development")
        if len(fixed) > 1:
            raise SplitError(f"leakage: cluster {cluster['cluster_id']} has conflicting fixed splits")
        if fixed:
            split = fixed.pop()
            if split not in SPLITS:
                raise SplitError(f"cluster {cluster['cluster_id']} has an invalid split")
            take(cluster, split)
        else:
            free.append(cluster)
    free.sort(key=lambda c: hashlib.sha256(f"{salt}:{c['cluster_id']}".encode("utf-8")).hexdigest())
    for cluster in free:
        quota = remaining.get(cluster["category"])
        if quota is None:
            raise SplitError(f"no split targets for category {cluster['category']}")
        best = max(SPLITS, key=lambda s: (quota[s], -SPLITS.index(s)))
        take(cluster, best)
    return assignment, remaining


def build_split_manifest(
    dataset: dict[str, Any],
    clusters: list[dict[str, Any]],
    assignment: dict[str, str],
    salt: str,
    targets: Any,
) -> dict[str, Any]:
    missing = [q["id"] for q in dataset["questions"] if q["id"] not in assignment]
    private_ids = _rb().private_ids_of(dataset)
    _raise_if([f"{qid}: not assigned" for qid in missing], "manifest", private_ids)
    _raise_if(check_mixed_clusters(dataset, clusters), "privacy", private_ids)
    cluster_of = {qid: c["cluster_id"] for c in clusters for qid in c["question_ids"]}
    ids = [q["id"] for q in dataset["questions"]]
    return {
        "manifest_version": MANIFEST_VERSION,
        "salt": salt,
        "dataset_files": dataset["files"],
        "targets": targets,
        "locked_development_ids": sorted(locked_ids(dataset)),
        "clusters": [
            {**c, "split": assignment[c["question_ids"][0]]} for c in clusters
        ],
        "questions": {qid: {"split": assignment[qid], "cluster_id": cluster_of[qid]} for qid in ids},
    }


def partition_manifest(manifest: dict[str, Any], dataset: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a manifest into a public part and a private part by question file.

    Each part lists only its own questions, clusters, locked IDs, dataset file
    and the split targets for categories present in that part. Mixed clusters
    are rejected, so no cluster (or cluster id) appears in both parts.
    """
    private_ids = {qid for qid, label in dataset["question_files"].items() if label == "private"}
    for c in manifest["clusters"]:
        members = c["question_ids"]
        n_private = sum(1 for q in members if q in private_ids)
        if 0 < n_private < len(members):
            raise SplitError("privacy: manifest contains a mixed public/private cluster")
    by_id = {q["id"]: q for q in dataset["questions"]}

    def part(private: bool) -> dict[str, Any]:
        def keep(qid: str) -> bool:
            return (qid in private_ids) == private

        clusters = [dict(c) for c in manifest["clusters"] if keep(c["question_ids"][0])]
        questions = {q: v for q, v in manifest["questions"].items() if keep(q)}
        categories = {by_id[q]["category"] for q in questions if q in by_id}
        targets = manifest.get("targets")
        if isinstance(targets, dict):
            targets = {k: v for k, v in targets.items() if k in categories}
        return {
            "manifest_version": manifest["manifest_version"],
            "salt": manifest["salt"],
            "part": "private" if private else "public",
            "dataset_files": [f for f in manifest["dataset_files"] if (f["label"] == "private") == private],
            "targets": targets,
            "locked_development_ids": [q for q in manifest["locked_development_ids"] if keep(q)],
            "clusters": clusters,
            "questions": questions,
        }

    return part(False), part(True)


def load_manifests(paths: list[str | Path]) -> dict[str, Any]:
    """Read and merge manifest parts (same salt, no question listed twice)."""
    merged: dict[str, Any] | None = None
    parts_of: dict[str, Any] = {}
    for path in paths:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise SplitError("manifest file not found") from None
        except ValueError:
            raise SplitError("manifest file is not valid JSON") from None
        if not isinstance(data, dict) or data.get("manifest_version") != MANIFEST_VERSION:
            raise SplitError("unsupported manifest version")
        if merged is None:
            merged = {"salt": data.get("salt"), "questions": {}, "clusters": []}
        elif data.get("salt") != merged["salt"]:
            raise SplitError("manifests use different salts")
        for qid, entry in data.get("questions", {}).items():
            if qid in merged["questions"]:
                if data.get("part") == "private" or parts_of.get(qid) == "private":
                    raise SplitError("a private question is listed in more than one manifest")
                raise SplitError(f"{qid}: listed in more than one manifest")
            merged["questions"][qid] = entry
            parts_of[qid] = data.get("part")
        merged["clusters"].extend(data.get("clusters", []))
    if merged is None:
        raise SplitError("no manifest given")
    return merged


def write_json_exclusive(path: str | Path, data: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(target, "x", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
    except FileExistsError:
        raise SplitError("output file already exists; refusing to overwrite") from None
    return target


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve(value: str | None, default: str) -> Path:
    return Path(value) if value else _PROJECT_ROOT / default


def _load(args: argparse.Namespace) -> dict[str, Any]:
    private = None if args.public_only else _resolve(args.private, DEFAULT_PRIVATE)
    return _rb().load_dataset(_resolve(args.public, DEFAULT_PUBLIC), private)


def _clusters(args: argparse.Namespace, dataset: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    if not args.check_spans:
        return compute_fact_clusters(dataset), "text fallback (no span check)"
    rb = _rb()
    info = rb.read_collection_info(_resolve(args.persist_path, DEFAULT_PERSIST_PATH), args.collection)
    credits = rb.derive_credits(dataset, info.records, rb.make_pdf_page_text_fn(_PROJECT_ROOT))
    _raise_if(check_multi_chunk(dataset, credits), "multi-chunk")
    print(
        f"spans validated against {info.name} ({info.count} records): "
        f"{len(credits['span_chunks'])} spans credited, {len(credits['partials'])} partial overlaps"
    )
    return compute_fact_clusters(dataset, credits["span_locations"]), "span positions"


def _print_summary(dataset: dict[str, Any], summary: dict[str, Any], mode: str) -> None:
    for f in dataset["files"]:
        print(
            f"file {f['label']}: version={f['version']} questions={f['questions']} "
            f"corpus_version={f['corpus_version'] or 'n/a'} sha256_12={f['sha256_12']}"
        )
    print(f"questions={summary['questions']} clusters={summary['clusters']} overlap_mode={mode}")
    private_ids = {
        qid for qid, label in (dataset.get("question_files") or {}).items() if label == "private"
    }
    for c in summary["multi_question_clusters"]:
        if c["question_ids"] and all(qid in private_ids for qid in c["question_ids"]):
            print(f"cluster {c['cluster_id']} (private): {len(c['question_ids'])} private questions")
        else:
            print(f"cluster {c['cluster_id']} ({c['category']}): {', '.join(c['question_ids'])}")
    for split in SPLITS:
        per = summary["counts"][split]
        detail = " ".join(f"{k}={v}" for k, v in sorted(per.items())) or "-"
        print(f"{split}: total={sum(per.values())} {detail}")
    print("leakage: none detected")


def cmd_validate(args: argparse.Namespace) -> None:
    dataset = _load(args)
    clusters, mode = _clusters(args, dataset)
    manifest = load_manifests(args.manifest) if args.manifest else None
    _print_summary(dataset, validate_splits(dataset, clusters, manifest), mode)


def cmd_assign(args: argparse.Namespace) -> None:
    try:
        targets = json.loads(Path(args.targets).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SplitError("targets file missing or not valid JSON") from None
    dataset = _load(args)
    clusters, mode = _clusters(args, dataset)
    assignment, remaining = assign_splits(dataset, clusters, targets, args.salt)
    manifest = build_split_manifest(dataset, clusters, assignment, args.salt, targets)
    summary = validate_splits(dataset, clusters, manifest)
    public_part, private_part = partition_manifest(manifest, dataset)
    public_path = write_json_exclusive(_resolve(args.public_manifest, DEFAULT_PUBLIC_MANIFEST), public_part)
    print(f"wrote public manifest {public_path.name} ({len(public_part['questions'])} questions)")
    if private_part["questions"]:
        private_path = write_json_exclusive(_resolve(args.private_manifest, DEFAULT_PRIVATE_MANIFEST), private_part)
        print(f"wrote private manifest {private_path.name} ({len(private_part['questions'])} questions)")
    _print_summary(dataset, summary, mode)
    for category, quota in sorted(remaining.items()):
        off = {s: n for s, n in quota.items() if n != 0}
        if off:
            print(f"quota not met exactly for {category}: {off} (positive = short, negative = over)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fact-cluster split tools for the relevance datasets.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "assign"):
        p = sub.add_parser(name)
        p.add_argument("--public", default=None, help="public dataset path")
        p.add_argument("--private", default=None, help="private dataset path")
        p.add_argument("--public-only", action="store_true", help="skip the private dataset")
        p.add_argument("--check-spans", action="store_true", help="validate spans against the collection (read-only)")
        p.add_argument("--persist-path", default=None, help="Chroma directory for --check-spans (default chroma_db)")
        p.add_argument("--collection", default=DEFAULT_COLLECTION)
        if name == "validate":
            p.add_argument("--manifest", action="append", default=[], help="split manifest part (repeatable)")
        else:
            p.add_argument("--salt", required=True)
            p.add_argument("--targets", required=True, help="JSON: {category: {split: count}}")
            p.add_argument("--public-manifest", default=None)
            p.add_argument("--private-manifest", default=None)
    return parser.parse_args(argv)


def _redact_for_cli(message: str, args: argparse.Namespace) -> str:
    """Redact private question IDs from a message; never raises."""
    try:
        if args.public_only:
            return message
        rb = _rb()
        ids = rb.private_ids_from_file(_resolve(args.private, DEFAULT_PRIVATE))
        return rb.redact_private_ids(message, ids)
    except Exception:  # noqa: BLE001
        return message


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "validate":
            cmd_validate(args)
        else:
            cmd_assign(args)
    except SplitError as exc:
        print(f"error: {_redact_for_cli(str(exc), args)}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - never echo details (may contain private data)
        if type(exc).__name__ in ("DatasetError", "CollectionError", "EvaluationError"):
            print(f"error: {type(exc).__name__}: {_redact_for_cli(str(exc), args)}", file=sys.stderr)
            return 2
        frames = traceback.extract_tb(exc.__traceback__)
        where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown"
        print(f"error: unexpected {type(exc).__name__} at {where}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
