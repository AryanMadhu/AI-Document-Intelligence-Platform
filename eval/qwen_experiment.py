"""Phase 3B: isolated Qwen3-Embedding-0.6B retrieval-quality experiment.

Each stage runs as its own process, so model memory is returned to Windows on exit:

    python eval/qwen_experiment.py embed    # B1: loads Qwen, embeds the 18 production chunks
    python eval/qwen_experiment.py write    # B2: no model; creates the experimental collection
    python eval/qwen_experiment.py eval     # B3: loads Qwen; runs the retrieval harness (24 Qs)
    python eval/qwen_experiment.py compare  # B4: no model; compares with the MiniLM baseline

Safety
------
* The production collection ``documents_cosine`` (``chroma_db/``) is only read
  (``get_collection`` + ``get``). The experimental collection lives in its own
  persist directory (``.chroma/qwen3_exp/``) and is made with
  ``create_collection``; an existing directory is never reused or overwritten.
* Model-loading stages require >= 5.0 GB available RAM at start and again right
  before the load, and run a watchdog that exits THIS process if available RAM
  drops below 1.5 GB or available commit below 2.0 GB. No other process is
  ever touched.
* FP32, CPU, batch size 1, local model cache only (no downloads).
* Console output, scratch files and reports carry IDs, hashes and numbers only:
  never chunk text, document names, questions or answers.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import hashlib
import importlib.util
import json
import math
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.embeddings.base import EmbeddingProvider  # noqa: E402  (light import, no torch)

QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
PROVIDER_NAME = "sentence-transformers"
EXPECTED_DIM = 1024
EXPECTED_RECORDS = 18
EXPECTED_QUESTIONS = 24
QUERY_PROMPT_NAME = "query"

PROD_PERSIST = "chroma_db"
PROD_COLLECTION = "documents_cosine"
EXP_PERSIST = ".chroma/qwen3_exp"
EXP_COLLECTION = "documents_qwen3_06b_exp"

SCRATCH_DIR = "_qwen_scratch"
VECTORS_FILE = "qwen_fp32_chunks_18.npy"
MANIFEST_FILE = "qwen_fp32_manifest_18.json"
REFERENCE_FILE = "ref_fp32_chunks.npy"
# Row order of the Phase 2 reference vectors (as logged in q_a.txt, c0..c6).
REFERENCE_IDS = (
    "0fb17b98-f5a7-4b11-968f-4249bcb7df5f:0",
    "e4c3e703-b00c-4e6c-8a07-e21ac8d4dcd0:2",
    "e4c3e703-b00c-4e6c-8a07-e21ac8d4dcd0:1",
    "a327b45b-c1dc-42ce-8775-638c8e8f26fb:0",
    "0fb17b98-f5a7-4b11-968f-4249bcb7df5f:1",
    "674d2e20-e68e-4144-85fb-6f8feae0c3f3:1",
    "8be2aaf0-d55a-4fc1-aa82-268c59662b00:0",
)
PARITY_MIN = 0.9999
NORM_TOL = 1e-3
VECTOR_TOL = 1e-6

RESULTS_DIR = "eval/results"
BASELINE_REPORT_NAME = "retrieval_baseline_20261108_171949.json"
PUBLIC_DATASET = "eval/relevance_set_public.json"
PRIVATE_DATASET = "eval/relevance_set_private.json"

GB = 2 ** 30
GATE_GB = 5.0
ABORT_AVAIL_GB = 1.5
ABORT_COMMIT_GB = 2.0

OUT_OF_CORPUS = "out-of-corpus"
# Excluded from answerable summaries, matching retrieval_baseline.SEPARATELY_SCORED.
SEPARATELY_SCORED = (OUT_OF_CORPUS, "premise-correction")
MODES = ("strict", "lenient")
VIEWS = ("application", "diagnostic")
CORE_CATEGORIES = ("benchmark", "other-docs")
P05_MAX_RANK = 5
P09_MIN_EVIDENCE = 0.909
MRR_MIN_GAIN = 0.05
CORE_MIN_EVIDENCE = 0.95
CORE_MIN_MRR = 0.90
MAX_DETERIORATIONS = 2
SAFE_META_KEYS = ("document_id", "page_number", "page_count", "embedding_provider", "embedding_model")


class ExperimentError(Exception):
    """Experiment check failed. Messages carry IDs and numbers only."""


class MemoryGateError(ExperimentError):
    """Available memory is below the required threshold."""


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Memory monitoring (Windows)
# ---------------------------------------------------------------------------


class _MemStat(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _ProcMem(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def system_memory() -> tuple[int, int]:
    """Return (available physical bytes, available commit bytes)."""
    stat = _MemStat()
    stat.dwLength = ctypes.sizeof(_MemStat)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(stat)):
        raise ExperimentError("GlobalMemoryStatusEx failed")
    return int(stat.ullAvailPhys), int(stat.ullAvailPageFile)


def process_memory() -> dict[str, float]:
    k32 = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcMem), wt.DWORD]
    counters = _ProcMem()
    counters.cb = ctypes.sizeof(_ProcMem)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return {
        "working_set_gb": round(counters.WorkingSetSize / GB, 3),
        "private_gb": round(counters.PrivateUsage / GB, 3),
        "peak_working_set_gb": round(counters.PeakWorkingSetSize / GB, 3),
        "peak_commit_gb": round(counters.PeakPagefileUsage / GB, 3),
    }


def log_memory(tag: str) -> None:
    avail, commit = system_memory()
    p = process_memory()
    log(
        f"[{tag}] sys_avail_gb={avail / GB:.2f} commit_avail_gb={commit / GB:.2f} "
        f"proc_ws_gb={p['working_set_gb']:.2f} proc_private_gb={p['private_gb']:.2f} "
        f"proc_peak_ws_gb={p['peak_working_set_gb']:.2f} proc_peak_commit_gb={p['peak_commit_gb']:.2f}"
    )


class MemoryGuard:
    """RAM gate plus a watchdog thread that exits only the current process."""

    def __init__(
        self,
        min_available_gb: float = GATE_GB,
        abort_available_gb: float = ABORT_AVAIL_GB,
        abort_commit_gb: float = ABORT_COMMIT_GB,
        reader: Callable[[], tuple[int, int]] | None = None,
        on_abort: Callable[[], None] | None = None,
    ) -> None:
        self.min_available_gb = min_available_gb
        self.abort_available_gb = abort_available_gb
        self.abort_commit_gb = abort_commit_gb
        self._reader = reader or system_memory
        self._on_abort = on_abort or (lambda: os._exit(3))
        self.min_available_seen = math.inf
        self.min_commit_seen = math.inf
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _observe(self, avail: int, commit: int) -> None:
        self.min_available_seen = min(self.min_available_seen, avail)
        self.min_commit_seen = min(self.min_commit_seen, commit)

    def gate(self, label: str) -> None:
        avail, commit = self._reader()
        self._observe(avail, commit)
        log(
            f"GATE {label}: available_gb={avail / GB:.2f} commit_available_gb={commit / GB:.2f} "
            f"required_gb>={self.min_available_gb:.2f}"
        )
        if avail < self.min_available_gb * GB:
            raise MemoryGateError(
                f"{label}: available RAM {avail / GB:.2f} GB is below the required {self.min_available_gb:.2f} GB"
            )

    def check_once(self) -> bool:
        avail, commit = self._reader()
        self._observe(avail, commit)
        return avail >= self.abort_available_gb * GB and commit >= self.abort_commit_gb * GB

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                if not self.check_once():
                    log(
                        f"WATCHDOG ABORT: min_available_gb={self.min_available_seen / GB:.2f} "
                        f"min_commit_available_gb={self.min_commit_seen / GB:.2f}"
                    )
                    self._on_abort()
                    return
                time.sleep(0.1)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def summary(self) -> dict[str, float | None]:
        def gb(v: float) -> float | None:
            return None if v == math.inf else round(v / GB, 3)

        return {
            "min_available_gb_observed": gb(self.min_available_seen),
            "min_commit_available_gb_observed": gb(self.min_commit_seen),
        }


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

_RB: Any = None


def _rb() -> Any:
    """Load eval/retrieval_baseline.py by path (eval/ is not a package)."""
    global _RB
    if _RB is None:
        name = "eval_retrieval_baseline_for_qwen"
        spec = importlib.util.spec_from_file_location(name, _PROJECT_ROOT / "eval" / "retrieval_baseline.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _RB = module
    return _RB


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def metadata_hash(meta: dict[str, Any]) -> str:
    blob = json.dumps(meta, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build_manifest(ids: list[str], metadatas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-record IDs, hashes and non-sensitive scalar metadata. Never raw text or names."""
    if len(ids) != len(metadatas):
        raise ExperimentError("ids and metadata length differ")
    if len(set(ids)) != len(ids):
        raise ExperimentError("duplicate record ids")
    manifest = []
    for cid, meta in zip(ids, metadatas):
        if "chunk_text" not in meta:
            raise ExperimentError(f"{cid}: metadata has no chunk_text")
        entry: dict[str, Any] = {
            "id": cid,
            "chunk_text_sha256": sha256_text(str(meta["chunk_text"])),
            "metadata_sha256": metadata_hash(meta),
            "metadata_keys": sorted(meta),
        }
        for key in SAFE_META_KEYS:
            if key in meta:
                entry[key] = meta[key]
        manifest.append(entry)
    return manifest


def verify_manifest(records: list[dict[str, Any]], ids: list[str], metadatas: list[dict[str, Any]]) -> None:
    if [r["id"] for r in records] != list(ids):
        raise ExperimentError("manifest ids do not match the production collection")
    for rec, meta in zip(records, metadatas):
        if rec["chunk_text_sha256"] != sha256_text(str(meta["chunk_text"])):
            raise ExperimentError(f"{rec['id']}: chunk_text hash differs from the manifest")
        if rec["metadata_sha256"] != metadata_hash(meta):
            raise ExperimentError(f"{rec['id']}: metadata hash differs from the manifest")


def validate_vectors(arr: Any, expected_count: int, expected_dim: int = EXPECTED_DIM) -> dict[str, Any]:
    import numpy as np

    a = np.asarray(arr)
    if a.ndim != 2 or a.shape != (expected_count, expected_dim):
        raise ExperimentError(f"vector array shape {tuple(a.shape)} != ({expected_count}, {expected_dim})")
    if not bool(np.isfinite(a).all()):
        raise ExperimentError("vectors contain non-finite values")
    norms = np.linalg.norm(a.astype(np.float64), axis=1)
    if float(np.abs(norms - 1.0).max()) > NORM_TOL:
        raise ExperimentError("vectors are not unit-normalized")
    return {
        "count": int(a.shape[0]),
        "dimension": int(a.shape[1]),
        "finite": True,
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
    }


def parity_check(
    vectors_by_id: dict[str, Any], reference: Any, reference_ids: tuple[str, ...], minimum: float = PARITY_MIN
) -> list[dict[str, Any]]:
    import numpy as np

    ref = np.asarray(reference, dtype=np.float64)
    if ref.shape != (len(reference_ids), EXPECTED_DIM):
        raise ExperimentError(f"reference shape {tuple(ref.shape)} is unexpected")
    results = []
    for i, cid in enumerate(reference_ids):
        if cid not in vectors_by_id:
            raise ExperimentError(f"{cid}: reference chunk not present in the embedded set")
        v = np.asarray(vectors_by_id[cid], dtype=np.float64)
        cosine = float(v @ ref[i] / (np.linalg.norm(v) * np.linalg.norm(ref[i])))
        results.append({"id": cid, "cosine": cosine})
    failed = [r["id"] for r in results if r["cosine"] < minimum]
    if failed:
        low = min(r["cosine"] for r in results)
        raise ExperimentError(f"parity check failed (min cosine {low:.6f} < {minimum}) for {failed}")
    return results


def replace_embedding_model(meta: dict[str, Any]) -> dict[str, Any]:
    if meta.get("embedding_provider") != PROVIDER_NAME:
        raise ExperimentError("source record embedding_provider is not sentence-transformers")
    if meta.get("embedding_model") == QWEN_MODEL:
        raise ExperimentError("source record is already labelled with the Qwen model")
    new = dict(meta)
    new["embedding_model"] = QWEN_MODEL
    return new


def compare_metadata(cid: str, prod: dict[str, Any], exp: dict[str, Any]) -> None:
    if set(prod) != set(exp):
        raise ExperimentError(f"{cid}: metadata keys differ")
    changed = sorted(k for k in prod if prod[k] != exp[k])
    if changed != ["embedding_model"] or exp["embedding_model"] != QWEN_MODEL:
        raise ExperimentError(f"{cid}: unexpected metadata changes {changed}")


def collection_digest(ids: list[str], metadatas: list[dict[str, Any]], embeddings: Any) -> str:
    h = hashlib.sha256()
    for i, cid in enumerate(ids):
        h.update(cid.encode("utf-8"))
        h.update(metadata_hash(metadatas[i]).encode("utf-8"))
        if embeddings is not None:
            h.update(",".join(repr(float(x)) for x in embeddings[i]).encode("utf-8"))
    return h.hexdigest()


def read_collection_raw(
    persist_path: str | Path,
    name: str,
    include_embeddings: bool = False,
    client_factory: Callable[[str], Any] | None = None,
) -> tuple[list[str], list[dict[str, Any]], list[list[float]] | None, Any]:
    """Read an EXISTING collection (get_collection only). Records sorted by id."""
    if not Path(persist_path).is_dir():
        raise ExperimentError("persist path does not exist")
    try:
        if client_factory is None:
            import chromadb

            client = chromadb.PersistentClient(path=str(persist_path))
        else:
            client = client_factory(str(persist_path))
        collection = client.get_collection(name=name)
        include = ["metadatas"] + (["embeddings"] if include_embeddings else [])
        got = collection.get(include=include)
    except Exception as exc:  # noqa: BLE001
        raise ExperimentError(f"collection not found or unreadable ({type(exc).__name__})") from None
    ids = [str(x) for x in got["ids"]]
    metas = [dict(m) for m in got["metadatas"]]
    embs_raw = got.get("embeddings") if include_embeddings else None
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    ids = [ids[i] for i in order]
    metas = [metas[i] for i in order]
    embs = None
    if include_embeddings:
        if embs_raw is None or len(embs_raw) != len(order):
            raise ExperimentError("collection embeddings unreadable")
        embs = [[float(x) for x in embs_raw[i]] for i in order]
    return ids, metas, embs, collection


def write_experimental_collection(
    persist_path: str | Path,
    name: str,
    ids: list[str],
    metadatas: list[dict[str, Any]],
    vectors: list[list[float]],
    client_factory: Callable[[str], Any] | None = None,
) -> None:
    """Create a NEW persist dir + collection. Refuses anything that already exists."""
    target = Path(persist_path)
    if target.exists():
        raise ExperimentError("experimental persist path already exists; refusing to overwrite or reuse it")
    if not (len(ids) == len(metadatas) == len(vectors)):
        raise ExperimentError("ids, metadata and vectors length differ")
    target.mkdir(parents=True)
    if client_factory is None:
        import chromadb

        client = chromadb.PersistentClient(path=str(target))
    else:
        client = client_factory(str(target))
    existing = [getattr(c, "name", c) for c in client.list_collections()]
    if name in existing:
        raise ExperimentError("experimental collection already exists; refusing to overwrite")
    collection = client.create_collection(
        name=name, embedding_function=None, metadata={"hnsw:space": "cosine"}
    )
    collection.add(ids=list(ids), embeddings=vectors, metadatas=metadatas)


def verify_experimental_collection(
    persist_path: str | Path,
    name: str,
    ids: list[str],
    prod_metadatas: list[dict[str, Any]],
    vectors: Any,
    client_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    import numpy as np

    e_ids, e_metas, e_embs, collection = read_collection_raw(
        persist_path, name, include_embeddings=True, client_factory=client_factory
    )
    if e_ids != list(ids):
        raise ExperimentError("experimental collection ids differ from the production ids")
    metric, _source = _rb()._read_metric(collection)
    if metric != "cosine":
        raise ExperimentError(f"experimental collection metric is '{metric}', expected 'cosine'")
    got = np.asarray(e_embs, dtype=np.float64)
    want = np.asarray(vectors, dtype=np.float64)
    if got.shape != (len(ids), EXPECTED_DIM):
        raise ExperimentError(f"experimental embeddings shape {tuple(got.shape)} is unexpected")
    diff = float(np.abs(got - want).max())
    if diff > VECTOR_TOL:
        raise ExperimentError(f"stored vectors differ from the B1 vectors (max abs diff {diff:.2e})")
    for cid, pm, em in zip(ids, prod_metadatas, e_metas):
        if sha256_text(str(pm["chunk_text"])) != sha256_text(str(em["chunk_text"])):
            raise ExperimentError(f"{cid}: chunk_text hash differs")
        compare_metadata(cid, pm, em)
    return {
        "count": len(e_ids),
        "dimension": int(got.shape[1]),
        "metric": metric,
        "ids_match": True,
        "text_hashes_match": True,
        "metadata_only_embedding_model_changed": True,
        "max_abs_vector_diff": diff,
    }


def check_credits_against_baseline(credits: dict[str, Any], baseline: dict[str, Any]) -> None:
    qids = {q["id"] for q in baseline["questions"]}
    if set(credits["chunk_grades"]) != qids:
        raise ExperimentError("credited question ids differ from the baseline")
    for q in baseline["questions"]:
        grades = credits["chunk_grades"].get(q["id"], {})
        for mode, min_grade in (("strict", 2), ("lenient", 1)):
            got = sorted(c for c, g in grades.items() if g >= min_grade)
            want = sorted(q["relevant_chunk_ids"][mode])
            if got != want:
                raise ExperimentError(f"{q['id']}: {mode} relevant chunks differ from the baseline")
    if len(credits["partials"]) != baseline["partial_overlap_count"]:
        raise ExperimentError("partial-overlap count differs from the baseline")


# ---------------------------------------------------------------------------
# Experiment-only Qwen provider
# ---------------------------------------------------------------------------


class QwenEmbeddingProvider(EmbeddingProvider):
    """Thin experiment-only adapter over a loaded SentenceTransformer.

    Queries use the model's configured ``query`` prompt; documents are encoded
    with no prompt. Batch size 1. Names match the experimental collection's
    metadata so the application's compatibility gate passes.
    """

    def __init__(self, model: Any, query_prompt_name: str = QUERY_PROMPT_NAME) -> None:
        prompts = dict(getattr(model, "prompts", {}) or {})
        if not prompts.get(query_prompt_name):
            raise ExperimentError("model has no configured query prompt")
        self._model = model
        self._prompt_name = query_prompt_name
        self.query_prompt = prompts[query_prompt_name]
        self.query_latencies: list[float] = []
        self.document_calls = 0

    @property
    def provider_name(self) -> str:
        return PROVIDER_NAME

    @property
    def model_name(self) -> str:
        return QWEN_MODEL

    @property
    def dimension(self) -> int:
        return EXPECTED_DIM

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = self._model.encode([text], batch_size=1, convert_to_numpy=True, show_progress_bar=False)
            out.append([float(x) for x in vec[0]])
            self.document_calls += 1
        return out

    def embed_query(self, text: str) -> list[float]:
        t0 = time.perf_counter()
        vec = self._model.encode(
            [text], batch_size=1, prompt_name=self._prompt_name, convert_to_numpy=True, show_progress_bar=False
        )
        self.query_latencies.append(time.perf_counter() - t0)
        return [float(x) for x in vec[0]]


def check_model_config(model: Any) -> dict[str, Any]:
    problems = []
    dim = model.get_sentence_embedding_dimension()
    if dim != EXPECTED_DIM:
        problems.append(f"dimension {dim}")
    padding = getattr(getattr(model, "tokenizer", None), "padding_side", None)
    if padding != "left":
        problems.append(f"padding_side {padding}")
    prompts = dict(getattr(model, "prompts", {}) or {})
    if not prompts.get(QUERY_PROMPT_NAME):
        problems.append("no query prompt")
    if prompts.get("document", "") != "":
        problems.append("document prompt is not empty")
    default_prompt = getattr(model, "default_prompt_name", None)
    if default_prompt is not None:
        problems.append(f"default_prompt_name {default_prompt}")
    first = next(iter(model.parameters()))
    if str(first.dtype) != "torch.float32":
        problems.append(f"dtype {first.dtype}")
    if str(first.device) != "cpu":
        problems.append(f"device {first.device}")
    modules = [type(m).__name__ for m in model]
    if modules != ["Transformer", "Pooling", "Normalize"]:
        problems.append(f"modules {modules}")
    pooling = next((m for m in model if type(m).__name__ == "Pooling"), None)
    lasttoken = getattr(pooling, "pooling_mode_lasttoken", None)
    if lasttoken is not True:
        problems.append(f"pooling_mode_lasttoken {lasttoken}")
    if problems:
        raise ExperimentError("model configuration mismatch: " + "; ".join(problems))
    torch_mod = sys.modules.get("torch")
    return {
        "dimension": dim,
        "padding_side": padding,
        "query_prompt": prompts[QUERY_PROMPT_NAME],
        "document_prompt": prompts.get("document", ""),
        "default_prompt_name": default_prompt,
        "dtype": str(first.dtype),
        "device": str(first.device),
        "modules": modules,
        "pooling_mode_lasttoken": True,
        "max_seq_length": getattr(model, "max_seq_length", None),
        "torch_threads": torch_mod.get_num_threads() if torch_mod is not None else None,
    }


def load_qwen_model() -> tuple[Any, float]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    model = SentenceTransformer(
        QWEN_MODEL,
        device="cpu",
        model_kwargs={"dtype": torch.float32},
        tokenizer_kwargs={"padding_side": "left"},
        local_files_only=True,
    )
    model.eval()
    return model, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Comparison (pure)
# ---------------------------------------------------------------------------


def _mean(values: list[Any]) -> float | None:
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def summarize_questions(
    questions: list[dict[str, Any]], view: str, mode: str, categories: tuple[str, ...] | None = None
) -> dict[str, Any]:
    sel = [
        q for q in questions
        if q["category"] not in SEPARATELY_SCORED
        and (categories is None or q["category"] in categories)
        and q[view][mode]["reciprocal_rank"] is not None
    ]

    def m(key: str) -> float | None:
        return _mean([q[view][mode][key] for q in sel])

    return {
        "questions": len(sel),
        "mrr": m("reciprocal_rank"),
        "mean_recall_at_k": m("recall_at_k"),
        "mean_evidence_recall_at_k": m("evidence_recall_at_k"),
        "mean_irrelevant_in_top_k": m("irrelevant_in_top_k"),
        "no_relevant_in_top_k": [q["id"] for q in sel if (q[view][mode]["recall_at_k"] or 0) == 0],
    }


def _cross_check_aggregates(report: dict[str, Any], label: str) -> None:
    if "aggregates" not in report:
        return
    for view in VIEWS:
        for mode in MODES:
            mine = summarize_questions(report["questions"], view, mode)
            theirs = report["aggregates"][view][mode]["overall"]
            for key in ("mrr", "mean_recall_at_k", "mean_evidence_recall_at_k", "mean_irrelevant_in_top_k"):
                a, b = mine[key], theirs[key]
                if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9):
                    raise ExperimentError(f"{label}: recomputed {view}/{mode}/{key} does not match the report")


def _deteriorated(m: dict[str, Any]) -> bool:
    base, new = m["baseline_rank"], m["qwen_rank"]
    if base is None:
        return False
    if new is None:
        return True
    return new - base >= 2


def _focus(report_q: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"rank": e["rank"], "chunk_id": e["chunk_id"], "grade": e["grade"], "score": e["score"]}
        for e in report_q["diagnostic"].get("ranking", [])
    ]


def compare_reports(base: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    _cross_check_aggregates(base, "baseline")
    _cross_check_aggregates(new, "qwen")
    bq = {q["id"]: q for q in base["questions"]}
    nq = {q["id"]: q for q in new["questions"]}
    if set(bq) != set(nq):
        raise ExperimentError("reports cover different question ids")
    order = [q["id"] for q in base["questions"]]
    categories: list[str] = []
    for qid in order:
        if bq[qid]["category"] != nq[qid]["category"]:
            raise ExperimentError(f"{qid}: category differs between reports")
        if bq[qid]["category"] not in categories:
            categories.append(bq[qid]["category"])

    aggregates = {
        view: {
            mode: {
                "baseline": summarize_questions(base["questions"], view, mode),
                "qwen": summarize_questions(new["questions"], view, mode),
            }
            for mode in MODES
        }
        for view in VIEWS
    }
    by_category = {
        mode: {
            c: {
                "baseline": summarize_questions(base["questions"], "application", mode, (c,)),
                "qwen": summarize_questions(new["questions"], "application", mode, (c,)),
            }
            for c in categories
            if c not in SEPARATELY_SCORED
        }
        for mode in MODES
    }

    rows = []
    for qid in order:
        b, n = bq[qid], nq[qid]
        row: dict[str, Any] = {"id": qid, "category": b["category"]}
        for mode in MODES:
            br = b["diagnostic"][mode]["first_relevant_rank"]
            nr = n["diagnostic"][mode]["first_relevant_rank"]
            row[mode] = {
                "baseline_rank": br,
                "qwen_rank": nr,
                "rank_change": (nr - br) if (br is not None and nr is not None) else None,
                "baseline_rr": b["application"][mode]["reciprocal_rank"],
                "qwen_rr": n["application"][mode]["reciprocal_rank"],
                "baseline_recall": b["application"][mode]["recall_at_k"],
                "qwen_recall": n["application"][mode]["recall_at_k"],
                "baseline_evidence_recall": b["application"][mode]["evidence_recall_at_k"],
                "qwen_evidence_recall": n["application"][mode]["evidence_recall_at_k"],
                "baseline_irrelevant": b["application"][mode]["irrelevant_in_top_k"],
                "qwen_irrelevant": n["application"][mode]["irrelevant_in_top_k"],
            }
        rows.append(row)

    answerable = [r for r in rows if r["category"] not in SEPARATELY_SCORED]
    deteriorated = [r["id"] for r in answerable if _deteriorated(r["strict"])]
    improved = [
        r["id"] for r in answerable
        if r["strict"]["rank_change"] is not None and r["strict"]["rank_change"] < 0
    ]
    worse = [
        r["id"] for r in answerable
        if r["strict"]["rank_change"] is not None and r["strict"]["rank_change"] > 0
    ]

    criteria: list[dict[str, Any]] = []

    def add(name: str, value: Any, threshold: Any, passed: bool) -> None:
        criteria.append({"criterion": name, "value": value, "threshold": threshold, "passed": bool(passed)})

    p05_rank = nq["P05"]["diagnostic"]["strict"]["first_relevant_rank"] if "P05" in nq else None
    add("P05 strict first relevant rank (diagnostic) <= 5", p05_rank, P05_MAX_RANK,
        p05_rank is not None and p05_rank <= P05_MAX_RANK)
    p09_ev = nq["P09"]["application"]["strict"]["evidence_recall_at_k"] if "P09" in nq else None
    add("P09 strict evidence-span recall@5 >= 0.909", p09_ev, P09_MIN_EVIDENCE,
        p09_ev is not None and p09_ev >= P09_MIN_EVIDENCE)
    base_mrr = aggregates["application"]["strict"]["baseline"]["mrr"]
    new_mrr = aggregates["application"]["strict"]["qwen"]["mrr"]
    mrr_threshold = (base_mrr + MRR_MIN_GAIN) if base_mrr is not None else None
    add("Overall strict MRR >= baseline + 0.05", new_mrr, mrr_threshold,
        new_mrr is not None and mrr_threshold is not None and new_mrr >= mrr_threshold - 1e-12)
    base_ev = aggregates["application"]["strict"]["baseline"]["mean_evidence_recall_at_k"]
    new_ev = aggregates["application"]["strict"]["qwen"]["mean_evidence_recall_at_k"]
    add("Overall strict evidence-span recall@5 >= baseline", new_ev, base_ev,
        new_ev is not None and base_ev is not None and new_ev >= base_ev - 1e-12)
    core_new = summarize_questions(new["questions"], "application", "strict", CORE_CATEGORIES)
    core_base = summarize_questions(base["questions"], "application", "strict", CORE_CATEGORIES)
    add("Benchmark + other-docs strict evidence-span recall@5 >= 0.95", core_new["mean_evidence_recall_at_k"],
        CORE_MIN_EVIDENCE,
        core_new["mean_evidence_recall_at_k"] is not None and core_new["mean_evidence_recall_at_k"] >= CORE_MIN_EVIDENCE)
    add("Benchmark + other-docs strict MRR >= 0.90", core_new["mrr"], CORE_MIN_MRR,
        core_new["mrr"] is not None and core_new["mrr"] >= CORE_MIN_MRR)
    add("Questions deteriorating by >= 2 ranks (strict, diagnostic) <= 2", len(deteriorated), MAX_DETERIORATIONS,
        len(deteriorated) <= MAX_DETERIORATIONS)

    ooc = [
        {
            "id": qid,
            "baseline_top1_score": bq[qid]["application"]["top1_score"],
            "qwen_top1_score": nq[qid]["application"]["top1_score"],
            "baseline_irrelevant_in_top_k": bq[qid]["application"]["strict"]["irrelevant_in_top_k"],
            "qwen_irrelevant_in_top_k": nq[qid]["application"]["strict"]["irrelevant_in_top_k"],
        }
        for qid in order
        if bq[qid]["category"] == OUT_OF_CORPUS
    ]
    focus = {
        qid: {"baseline": _focus(bq[qid]), "qwen": _focus(nq[qid])}
        for qid in ("P05", "P09")
        if qid in bq
    }
    return {
        "baseline": {
            "model": base["embedding"]["model"],
            "collection": base["collection"]["name"],
            "timestamp": base["timestamp"],
        },
        "qwen": {
            "model": new["embedding"]["model"],
            "collection": new["collection"]["name"],
            "timestamp": new["timestamp"],
        },
        "aggregates": aggregates,
        "by_category": by_category,
        "core_categories": {"baseline": core_base, "qwen": core_new},
        "questions": rows,
        "improved_strict": improved,
        "worse_strict": worse,
        "deteriorated_strict_2plus": deteriorated,
        "criteria": criteria,
        "all_criteria_passed": all(c["passed"] for c in criteria),
        "out_of_corpus": ooc,
        "focus": focus,
        "notes": [
            "Ranks and recall are comparable across models; raw cosine scores are not "
            "(different embedding spaces, not calibrated).",
            "Rank criteria use the diagnostic full ranking (strict, grade 2). Recall, "
            "evidence recall and MRR use the application top-5 (identical to the "
            "diagnostic top-5 with no threshold).",
        ],
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _delta(a: Any, b: Any) -> str:
    if a is None or b is None:
        return "n/a"
    return f"{b - a:+.4f}"


def render_comparison_markdown(cmp: dict[str, Any]) -> str:
    lines = ["# Qwen3 vs MiniLM retrieval comparison", ""]
    lines += [
        f"- Baseline: {cmp['baseline']['model']} on {cmp['baseline']['collection']} ({cmp['baseline']['timestamp']})",
        f"- Qwen: {cmp['qwen']['model']} on {cmp['qwen']['collection']} ({cmp['qwen']['timestamp']})",
    ]
    lines += [f"- {n}" for n in cmp["notes"]]
    lines += ["", "## Success criteria", "", "| criterion | value | threshold | result |", "|---|---|---|---|"]
    for c in cmp["criteria"]:
        lines.append(f"| {c['criterion']} | {_fmt(c['value'])} | {_fmt(c['threshold'])} | {'PASS' if c['passed'] else 'FAIL'} |")
    lines += ["", f"All criteria passed: {_fmt(cmp['all_criteria_passed'])}"]
    for view in VIEWS:
        for mode in MODES:
            agg = cmp["aggregates"][view][mode]
            lines += ["", f"## Aggregates: {view} / {mode} (answerable questions)", "",
                      "| metric | baseline | qwen | delta |", "|---|---|---|---|"]
            for key in ("mrr", "mean_recall_at_k", "mean_evidence_recall_at_k", "mean_irrelevant_in_top_k"):
                a, b = agg["baseline"][key], agg["qwen"][key]
                lines.append(f"| {key} | {_fmt(a)} | {_fmt(b)} | {_delta(a, b)} |")
            lines.append(
                f"| no relevant chunk in top-5 | {', '.join(agg['baseline']['no_relevant_in_top_k']) or 'none'} | "
                f"{', '.join(agg['qwen']['no_relevant_in_top_k']) or 'none'} | |"
            )
    for mode in MODES:
        lines += ["", f"## By category: application / {mode}", "",
                  "| category | n | MRR base | MRR qwen | recall base | recall qwen | evidence base | evidence qwen | irrelevant base | irrelevant qwen |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for cat, v in cmp["by_category"][mode].items():
            b, q = v["baseline"], v["qwen"]
            lines.append(
                f"| {cat} | {b['questions']} | {_fmt(b['mrr'])} | {_fmt(q['mrr'])} | {_fmt(b['mean_recall_at_k'])} | "
                f"{_fmt(q['mean_recall_at_k'])} | {_fmt(b['mean_evidence_recall_at_k'])} | "
                f"{_fmt(q['mean_evidence_recall_at_k'])} | {_fmt(b['mean_irrelevant_in_top_k'])} | "
                f"{_fmt(q['mean_irrelevant_in_top_k'])} |"
            )
    for qid, f in cmp["focus"].items():
        lines += ["", f"## {qid} diagnostic ranking (top 10; scores are within-model only)", "",
                  "| rank | baseline chunk | grade | baseline score | qwen chunk | grade | qwen score |",
                  "|---|---|---|---|---|---|---|"]
        for i in range(min(10, len(f["baseline"]), len(f["qwen"]))):
            b, q = f["baseline"][i], f["qwen"][i]
            lines.append(
                f"| {i + 1} | {b['chunk_id']} | {b['grade']} | {_fmt(b['score'])} | "
                f"{q['chunk_id']} | {q['grade']} | {_fmt(q['score'])} |"
            )
    lines += ["", "## Per question (diagnostic first relevant rank; application recall)", "",
              "| id | category | S rank base | S rank qwen | change | S evidence base | S evidence qwen | "
              "L rank base | L rank qwen | S irrelevant base | S irrelevant qwen |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in cmp["questions"]:
        s, le = r["strict"], r["lenient"]
        change = "n/a" if s["rank_change"] is None else f"{s['rank_change']:+d}"
        lines.append(
            f"| {r['id']} | {r['category']} | {_fmt(s['baseline_rank'])} | {_fmt(s['qwen_rank'])} | {change} | "
            f"{_fmt(s['baseline_evidence_recall'])} | {_fmt(s['qwen_evidence_recall'])} | "
            f"{_fmt(le['baseline_rank'])} | {_fmt(le['qwen_rank'])} | {s['baseline_irrelevant']} | {s['qwen_irrelevant']} |"
        )
    lines += [
        "",
        f"Improved (strict rank): {', '.join(cmp['improved_strict']) or 'none'}",
        f"Worse (strict rank): {', '.join(cmp['worse_strict']) or 'none'}",
        f"Deteriorated by >= 2 ranks: {', '.join(cmp['deteriorated_strict_2plus']) or 'none'}",
        "",
        "## Out-of-corpus (scores NOT comparable across models)",
        "",
        "| id | MiniLM top-1 | Qwen top-1 | irrelevant@5 base | irrelevant@5 qwen |",
        "|---|---|---|---|---|",
    ]
    for o in cmp["out_of_corpus"]:
        lines.append(
            f"| {o['id']} | {_fmt(o['baseline_top1_score'])} | {_fmt(o['qwen_top1_score'])} | "
            f"{o['baseline_irrelevant_in_top_k']} | {o['qwen_irrelevant_in_top_k']} |"
        )
    extra = cmp.get("runtime")
    if extra:
        lines += ["", "## Runtime (measured)", ""]
        lines += [f"- {k}: {json.dumps(v, sort_keys=True)}" for k, v in extra.items()]
    lines.append("")
    return "\n".join(lines)


def _write_exclusive(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_embed(root: Path) -> None:
    import numpy as np

    scratch = root / SCRATCH_DIR
    vec_path, man_path, ref_path = scratch / VECTORS_FILE, scratch / MANIFEST_FILE, scratch / REFERENCE_FILE
    for p in (vec_path, man_path):
        if p.exists():
            raise ExperimentError(f"{p.name} already exists; refusing to overwrite")
    if not ref_path.is_file():
        raise ExperimentError("Phase 2 reference vectors not found")
    guard = MemoryGuard()
    guard.gate("B1 preflight")
    log_memory("B1 start")
    ids, metas, _e, _c = read_collection_raw(root / PROD_PERSIST, PROD_COLLECTION)
    if len(ids) != EXPECTED_RECORDS:
        raise ExperimentError(f"production collection has {len(ids)} records, expected {EXPECTED_RECORDS}")
    manifest = build_manifest(ids, metas)
    texts = [str(m["chunk_text"]) for m in metas]
    del metas, _c
    reference = np.load(ref_path, allow_pickle=False)
    log(f"B1 production_records={len(ids)} reference_vectors={reference.shape[0]}")
    guard.gate("B1 before model load")
    guard.start()
    try:
        log_memory("B1 before load")
        model, load_s = load_qwen_model()
        log(f"B1 load_seconds={load_s:.2f}")
        log_memory("B1 after load")
        cfg = check_model_config(model)
        log(f"B1 model_config dim={cfg['dimension']} dtype={cfg['dtype']} device={cfg['device']} "
            f"padding={cfg['padding_side']} modules={cfg['modules']} threads={cfg['torch_threads']}")
        provider = QwenEmbeddingProvider(model)
        tokens = [len(model.tokenizer(t)["input_ids"]) for t in texts]
        shortest = min(range(len(texts)), key=lambda i: tokens[i])
        t0 = time.perf_counter()
        provider.embed_texts([texts[shortest]])
        log(f"B1 warmup_seconds={time.perf_counter() - t0:.3f} (excluded)")
        vectors, per_chunk = [], []
        for cid, text, n_tok in zip(ids, texts, tokens):
            t0 = time.perf_counter()
            vectors.append(provider.embed_texts([text])[0])
            dt = time.perf_counter() - t0
            per_chunk.append({"id": cid, "qwen_tokens": n_tok, "latency_s": round(dt, 4)})
            log(f"B1 chunk {cid} qwen_tokens={n_tok} latency_s={dt:.3f}")
        arr = np.asarray(vectors, dtype=np.float32)
        stats = validate_vectors(arr, EXPECTED_RECORDS)
        parity = parity_check({cid: arr[i] for i, cid in enumerate(ids)}, reference, REFERENCE_IDS)
        mem = process_memory()
    finally:
        guard.stop()
    for p in parity:
        log(f"B1 parity {p['id']} cosine={p['cosine']:.7f}")
    lat = [p["latency_s"] for p in per_chunk]
    for entry, pc in zip(manifest, per_chunk):
        entry["qwen_tokens"] = pc["qwen_tokens"]
        entry["embed_latency_s"] = pc["latency_s"]
    payload = {
        "model": QWEN_MODEL,
        "precision": "fp32",
        "device": "cpu",
        "batch_size": 1,
        "document_prompt": "none (encoded without prompt_name)",
        "source_collection": PROD_COLLECTION,
        "model_config": cfg,
        "load_seconds": round(load_s, 3),
        "vector_stats": stats,
        "parity": parity,
        "latency": {
            "mean_s": round(sum(lat) / len(lat), 4),
            "min_s": min(lat),
            "max_s": max(lat),
            "total_s": round(sum(lat), 3),
            "tokens_per_s": round(sum(tokens) / sum(lat), 1),
        },
        "memory": {**mem, **guard.summary()},
        "records": manifest,
    }
    scratch.mkdir(exist_ok=True)
    with open(vec_path, "xb") as fh:
        np.save(fh, arr)
    _write_exclusive(man_path, json.dumps(payload, indent=2) + "\n")
    log(f"B1 vectors={stats['count']}x{stats['dimension']} finite={stats['finite']} "
        f"norm_min={stats['norm_min']:.6f} norm_max={stats['norm_max']:.6f}")
    log(f"B1 parity_min_cosine={min(p['cosine'] for p in parity):.7f} (required >= {PARITY_MIN})")
    log(f"B1 latency mean_s={payload['latency']['mean_s']} max_s={payload['latency']['max_s']} "
        f"total_s={payload['latency']['total_s']} tokens_per_s={payload['latency']['tokens_per_s']}")
    log(f"B1 memory {json.dumps(payload['memory'], sort_keys=True)}")
    log(f"B1 wrote {SCRATCH_DIR}/{VECTORS_FILE} and {SCRATCH_DIR}/{MANIFEST_FILE}")


def stage_write(root: Path) -> None:
    import numpy as np

    exp_path = root / EXP_PERSIST
    if exp_path.exists():
        raise ExperimentError(f"{EXP_PERSIST} already exists; refusing to overwrite or reuse it")
    scratch = root / SCRATCH_DIR
    payload = json.loads((scratch / MANIFEST_FILE).read_text(encoding="utf-8"))
    arr = np.load(scratch / VECTORS_FILE, allow_pickle=False)
    validate_vectors(arr, EXPECTED_RECORDS)
    log_memory("B2 start")
    ids, metas, embs, _c = read_collection_raw(root / PROD_PERSIST, PROD_COLLECTION, include_embeddings=True)
    del _c
    before = collection_digest(ids, metas, embs)
    verify_manifest(payload["records"], ids, metas)
    new_metas = [replace_embedding_model(m) for m in metas]
    write_experimental_collection(exp_path, EXP_COLLECTION, ids, new_metas, arr.tolist())
    summary = verify_experimental_collection(exp_path, EXP_COLLECTION, ids, metas, arr)
    ids2, metas2, embs2, _c2 = read_collection_raw(root / PROD_PERSIST, PROD_COLLECTION, include_embeddings=True)
    after = collection_digest(ids2, metas2, embs2)
    if before != after:
        raise ExperimentError("production collection digest changed during B2")
    log(f"B2 experimental collection {EXP_COLLECTION} at {EXP_PERSIST}: {json.dumps(summary, sort_keys=True)}")
    log(f"B2 production {PROD_COLLECTION} unchanged: records={len(ids2)} digest={after[:16]} (before {before[:16]})")
    log_memory("B2 end")
    if "torch" in sys.modules:
        raise ExperimentError("torch was imported during B2 (should not happen)")
    log("B2 torch_imported=False")


def stage_eval(root: Path) -> None:
    rb = _rb()
    guard = MemoryGuard()
    guard.gate("B3 preflight")
    log_memory("B3 start")
    results = root / RESULTS_DIR
    baseline = json.loads((results / BASELINE_REPORT_NAME).read_text(encoding="utf-8"))
    dataset = rb.load_dataset(root / PUBLIC_DATASET, root / PRIVATE_DATASET)
    if len(dataset["questions"]) != EXPECTED_QUESTIONS:
        raise ExperimentError(f"dataset has {len(dataset['questions'])} questions, expected {EXPECTED_QUESTIONS}")
    info_exp = rb.read_collection_info(root / EXP_PERSIST, EXP_COLLECTION)
    info_prod = rb.read_collection_info(root / PROD_PERSIST, PROD_COLLECTION)
    if info_exp.count != EXPECTED_RECORDS:
        raise ExperimentError(f"experimental collection has {info_exp.count} records")
    pdf_fn = rb.make_pdf_page_text_fn(root)
    credits_exp = rb.derive_credits(dataset, info_exp.records, pdf_fn)
    credits_prod = rb.derive_credits(dataset, info_prod.records, pdf_fn)
    if credits_exp != credits_prod:
        raise ExperimentError("evidence-span credits differ between the experimental and production collections")
    check_credits_against_baseline(credits_exp, baseline)
    del info_prod, credits_prod
    log("B3 evidence-span credits match the production collection and the baseline report exactly")

    from src.config import Config
    from src.retrieval.service import Retrieval_Service
    from src.vectorstore.chroma_store import VectorStore

    config = Config.from_env()
    if config.top_k != 5 or config.min_relevance_score is not None:
        raise ExperimentError(
            f"configured retrieval settings differ from the baseline (top_k={config.top_k}, "
            f"min_relevance_score={config.min_relevance_score})"
        )
    guard.gate("B3 before model load")
    guard.start()
    try:
        log_memory("B3 before load")
        model, load_s = load_qwen_model()
        log(f"B3 load_seconds={load_s:.2f}")
        log_memory("B3 after load")
        cfg = check_model_config(model)
        qprov = QwenEmbeddingProvider(model)
        provider = rb.make_caching_provider(qprov)
        store = VectorStore(persist_path=str(root / EXP_PERSIST), collection_name=EXP_COLLECTION)
        service = Retrieval_Service(config, store, provider)
        started = datetime.now()
        report = rb.run_evaluation(
            dataset,
            info_exp,
            credits_exp,
            service.retrieve,
            lambda text: store.query(provider.embed_query(text), top_k=info_exp.count),
            top_k=config.top_k,
            min_relevance_score=config.min_relevance_score,
            embedding_provider=PROVIDER_NAME,
            embedding_model=QWEN_MODEL,
            started_at=started,
        )
        mem = process_memory()
    finally:
        guard.stop()
    if provider.inner_calls != EXPECTED_QUESTIONS or len(qprov.query_latencies) != EXPECTED_QUESTIONS:
        raise ExperimentError(
            f"expected {EXPECTED_QUESTIONS} query embeddings, got {len(qprov.query_latencies)}"
        )
    if qprov.document_calls != 0:
        raise ExperimentError("documents were embedded during evaluation (should not happen)")
    lat = qprov.query_latencies
    report["experiment"] = {
        "name": "qwen3_embedding_06b_fp32",
        "model": QWEN_MODEL,
        "provider_name": PROVIDER_NAME,
        "precision": "fp32",
        "device": "cpu",
        "batch_size": 1,
        "query_prompt_name": QUERY_PROMPT_NAME,
        "query_prompt": qprov.query_prompt,
        "document_prompt": "none (documents encoded without prompt_name)",
        "collection_persist_path": EXP_PERSIST,
        "baseline_report": BASELINE_REPORT_NAME,
        "credits_match_baseline": True,
        "query_embeddings": len(lat),
        "load_seconds": round(load_s, 3),
        "query_latency_s": {
            "mean": round(sum(lat) / len(lat), 4),
            "min": round(min(lat), 4),
            "max": round(max(lat), 4),
        },
        "model_config": cfg,
        "memory": {**mem, **guard.summary()},
    }
    stamp = started.strftime("%Y%m%d_%H%M%S")
    results.mkdir(parents=True, exist_ok=True)
    json_path = results / f"qwen3_experiment_{stamp}.json"
    md_path = results / f"qwen3_experiment_{stamp}.md"
    _write_exclusive(json_path, json.dumps(report, indent=2) + "\n")
    md = rb.render_markdown(report).replace("# Retrieval baseline report", "# Qwen3 retrieval experiment report", 1)
    md += "\n## Qwen experiment settings\n\n" + "\n".join(
        f"- {k}: {json.dumps(v, sort_keys=True)}" for k, v in report["experiment"].items()
    ) + "\n"
    _write_exclusive(md_path, md)
    log(f"B3 query_embeddings={len(lat)} mean_latency_s={report['experiment']['query_latency_s']['mean']} "
        f"max_latency_s={report['experiment']['query_latency_s']['max']}")
    log(f"B3 memory {json.dumps(report['experiment']['memory'], sort_keys=True)}")
    log(f"B3 wrote {json_path.name} and {md_path.name}")


def stage_compare(root: Path, qwen_report: str | None = None) -> None:
    results = root / RESULTS_DIR
    base = json.loads((results / BASELINE_REPORT_NAME).read_text(encoding="utf-8"))
    if qwen_report:
        path = Path(qwen_report)
    else:
        candidates = sorted(results.glob("qwen3_experiment_*.json"))
        if not candidates:
            raise ExperimentError("no qwen3_experiment_*.json report found")
        path = candidates[-1]
    new = json.loads(path.read_text(encoding="utf-8"))
    if new.get("embedding", {}).get("model") != QWEN_MODEL:
        raise ExperimentError("selected report is not a Qwen experiment report")
    if base.get("embedding", {}).get("model") == QWEN_MODEL:
        raise ExperimentError("baseline report is not the MiniLM baseline")
    cmp = compare_reports(base, new)
    cmp["baseline_report"] = BASELINE_REPORT_NAME
    cmp["qwen_report"] = path.name
    runtime: dict[str, Any] = {}
    manifest_path = root / SCRATCH_DIR / MANIFEST_FILE
    if manifest_path.is_file():
        b1 = json.loads(manifest_path.read_text(encoding="utf-8"))
        runtime["B1 document embedding latency"] = b1.get("latency")
        runtime["B1 load_seconds"] = b1.get("load_seconds")
        runtime["B1 memory"] = b1.get("memory")
    exp = new.get("experiment", {})
    runtime["B3 query latency"] = exp.get("query_latency_s")
    runtime["B3 load_seconds"] = exp.get("load_seconds")
    runtime["B3 memory"] = exp.get("memory")
    runtime["query_prompt"] = exp.get("query_prompt")
    cmp["runtime"] = runtime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = results / f"qwen3_comparison_{stamp}.json"
    md_path = results / f"qwen3_comparison_{stamp}.md"
    md = render_comparison_markdown(cmp)
    _write_exclusive(json_path, json.dumps(cmp, indent=2) + "\n")
    _write_exclusive(md_path, md)
    log(md)
    log(f"B4 wrote {json_path.name} and {md_path.name}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated Qwen3-Embedding-0.6B retrieval experiment.")
    parser.add_argument("stage", choices=["embed", "write", "eval", "compare"])
    parser.add_argument("--qwen-report", default=None, help="Qwen report JSON for 'compare' (default: latest)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    log(f"stage={args.stage} python={sys.version.split()[0]}")
    try:
        if args.stage == "embed":
            stage_embed(_PROJECT_ROOT)
        elif args.stage == "write":
            stage_write(_PROJECT_ROOT)
        elif args.stage == "eval":
            stage_eval(_PROJECT_ROOT)
        else:
            stage_compare(_PROJECT_ROOT, args.qwen_report)
    except ExperimentError as exc:
        log(f"error: {type(exc).__name__}: {exc}")
        return 2
    except Exception as exc:  # noqa: BLE001 - never echo details (may contain private data)
        if type(exc).__name__ in ("DatasetError", "CollectionError", "EvaluationError"):
            log(f"error: {type(exc).__name__}: {exc}")
            return 2
        frames = traceback.extract_tb(exc.__traceback__)
        where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown"
        log(f"error: unexpected {type(exc).__name__} at {where}")
        return 4
    log("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
