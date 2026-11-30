"""Isolated tests for eval/qwen_experiment.py (Phase 3B).

No model is loaded, nothing is downloaded and the real Chroma database is never
opened. Collection tests use a temporary directory only.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NAME = "eval_qwen_experiment_under_test"
_spec = importlib.util.spec_from_file_location(_NAME, os.path.join(_ROOT, "eval", "qwen_experiment.py"))
assert _spec is not None and _spec.loader is not None
qe = importlib.util.module_from_spec(_spec)
sys.modules[_NAME] = qe
_spec.loader.exec_module(qe)

GB = qe.GB
SECRET = "SECRET chunk text about a private person"
SECRET_DOC = "jane_doe_resume.pdf"


def _metas(n=3):
    return [
        {
            "document_name": SECRET_DOC,
            "page_number": 1,
            "section": "",
            "chunk_text": f"{SECRET} number {i}",
            "embedding_provider": "sentence-transformers",
            "embedding_model": "all-MiniLM-L6-v2",
            "document_id": "doc",
            "document_hash": "h",
            "page_count": 1,
            "ingested_at": "2026-01-01T00:00:00+00:00",
        }
        for i in range(n)
    ]


def _vecs(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, qe.EXPECTED_DIM)).astype(np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


# --------------------------------------------------------------------------
# Manifest, hashing, metadata
# --------------------------------------------------------------------------


def test_build_manifest_has_hashes_and_no_text():
    ids = ["doc:0", "doc:1", "doc:2"]
    manifest = qe.build_manifest(ids, _metas())
    blob = json.dumps(manifest)
    assert SECRET not in blob and "jane" not in blob and SECRET_DOC not in blob
    assert [m["id"] for m in manifest] == ids
    assert manifest[0]["chunk_text_sha256"] == qe.sha256_text(f"{SECRET} number 0")
    assert manifest[0]["page_number"] == 1 and manifest[0]["embedding_model"] == "all-MiniLM-L6-v2"
    assert "document_name" not in manifest[0]


def test_build_manifest_rejects_duplicates_and_missing_text():
    with pytest.raises(qe.ExperimentError, match="duplicate"):
        qe.build_manifest(["a", "a"], _metas(2))
    bad = _metas(1)
    del bad[0]["chunk_text"]
    with pytest.raises(qe.ExperimentError, match="no chunk_text"):
        qe.build_manifest(["a"], bad)


def test_verify_manifest_detects_text_and_metadata_changes():
    ids = ["doc:0", "doc:1", "doc:2"]
    metas = _metas()
    manifest = qe.build_manifest(ids, metas)
    qe.verify_manifest(manifest, ids, metas)
    changed = _metas()
    changed[1]["chunk_text"] = "different"
    with pytest.raises(qe.ExperimentError, match=r"doc:1: chunk_text hash"):
        qe.verify_manifest(manifest, ids, changed)
    changed = _metas()
    changed[2]["page_number"] = 9
    with pytest.raises(qe.ExperimentError, match=r"doc:2: metadata hash"):
        qe.verify_manifest(manifest, ids, changed)
    with pytest.raises(qe.ExperimentError, match="ids"):
        qe.verify_manifest(manifest, ["doc:0", "doc:2", "doc:1"], metas)


def test_replace_embedding_model_changes_only_the_model():
    meta = _metas(1)[0]
    new = qe.replace_embedding_model(meta)
    assert new["embedding_model"] == qe.QWEN_MODEL
    assert meta["embedding_model"] == "all-MiniLM-L6-v2"
    qe.compare_metadata("doc:0", meta, new)
    other = dict(new)
    other["page_number"] = 2
    with pytest.raises(qe.ExperimentError, match="unexpected metadata changes"):
        qe.compare_metadata("doc:0", meta, other)
    with pytest.raises(qe.ExperimentError, match="keys differ"):
        qe.compare_metadata("doc:0", meta, {**new, "extra": 1})
    with pytest.raises(qe.ExperimentError):
        qe.replace_embedding_model({**meta, "embedding_provider": "openai"})
    with pytest.raises(qe.ExperimentError):
        qe.replace_embedding_model(new)


def test_collection_digest_detects_changes():
    ids = ["a", "b"]
    metas = _metas(2)
    embs = _vecs(2).tolist()
    d = qe.collection_digest(ids, metas, embs)
    assert d == qe.collection_digest(ids, _metas(2), [list(e) for e in embs])
    embs2 = [list(e) for e in embs]
    embs2[0][5] += 1e-3
    assert d != qe.collection_digest(ids, metas, embs2)
    metas2 = _metas(2)
    metas2[1]["embedding_model"] = "x"
    assert d != qe.collection_digest(ids, metas2, embs)


# --------------------------------------------------------------------------
# Vector checks and parity
# --------------------------------------------------------------------------


def test_validate_vectors():
    stats = qe.validate_vectors(_vecs(4), 4)
    assert stats["count"] == 4 and stats["dimension"] == 1024 and stats["finite"]
    with pytest.raises(qe.ExperimentError, match="shape"):
        qe.validate_vectors(_vecs(3), 4)
    with pytest.raises(qe.ExperimentError, match="shape"):
        qe.validate_vectors(np.zeros((4, 384), dtype=np.float32), 4)
    bad = _vecs(2)
    bad[0, 0] = np.nan
    with pytest.raises(qe.ExperimentError, match="non-finite"):
        qe.validate_vectors(bad, 2)
    with pytest.raises(qe.ExperimentError, match="unit-normalized"):
        qe.validate_vectors(_vecs(2) * 2.0, 2)


def test_parity_check_pass_fail_and_missing():
    ref_ids = ("r:0", "r:1")
    ref = _vecs(2, seed=1)
    by_id = {"r:0": ref[0].copy(), "r:1": ref[1].copy(), "x:9": _vecs(1, seed=5)[0]}
    out = qe.parity_check(by_id, ref, ref_ids)
    assert [r["id"] for r in out] == ["r:0", "r:1"]
    assert all(r["cosine"] > 0.999999 for r in out)
    drifted = dict(by_id)
    drifted["r:1"] = _vecs(1, seed=7)[0]
    with pytest.raises(qe.ExperimentError, match=r"parity check failed .*r:1"):
        qe.parity_check(drifted, ref, ref_ids)
    with pytest.raises(qe.ExperimentError, match="not present"):
        qe.parity_check({"r:0": ref[0]}, ref, ref_ids)


def test_reference_ids_are_the_phase2_sample():
    assert len(qe.REFERENCE_IDS) == 7 and len(set(qe.REFERENCE_IDS)) == 7


# --------------------------------------------------------------------------
# Provider and model configuration (fakes; no model)
# --------------------------------------------------------------------------


class FakeST:
    def __init__(self, prompts=None):
        self.prompts = {"query": "Instruct: X\nQuery:", "document": ""} if prompts is None else prompts
        self.calls = []

    def encode(self, items, **kwargs):
        self.calls.append((list(items), kwargs))
        return np.ones((len(items), 4), dtype=np.float32)


def test_provider_uses_query_prompt_only_for_queries():
    model = FakeST()
    prov = qe.QwenEmbeddingProvider(model)
    assert prov.provider_name == "sentence-transformers"
    assert prov.model_name == qe.QWEN_MODEL
    assert prov.dimension == 1024
    assert prov.query_prompt == "Instruct: X\nQuery:"
    q = prov.embed_query("question")
    assert q == [1.0, 1.0, 1.0, 1.0]
    items, kw = model.calls[-1]
    assert items == ["question"] and kw["prompt_name"] == "query" and kw["batch_size"] == 1
    docs = prov.embed_texts(["a", "b"])
    assert len(docs) == 2 and prov.document_calls == 2
    for items, kw in model.calls[1:]:
        assert len(items) == 1
        assert "prompt_name" not in kw and "prompt" not in kw
        assert kw["batch_size"] == 1
    assert len(prov.query_latencies) == 1


def test_provider_requires_query_prompt():
    with pytest.raises(qe.ExperimentError, match="query prompt"):
        qe.QwenEmbeddingProvider(FakeST(prompts={"document": ""}))


class Transformer:
    pass


class Pooling:
    def __init__(self, last=True):
        self.pooling_mode_lasttoken = last


class Normalize:
    pass


class FakeModel:
    def __init__(self, dim=1024, padding="left", default=None, last=True, prompts=None,
                 dtype="torch.float32", device="cpu", modules=None):
        self._mods = modules if modules is not None else [Transformer(), Pooling(last), Normalize()]
        self.tokenizer = SimpleNamespace(padding_side=padding)
        self.default_prompt_name = default
        self.prompts = prompts if prompts is not None else {"query": "Instruct: X\nQuery:", "document": ""}
        self._dim = dim
        self._param = SimpleNamespace(dtype=dtype, device=device)
        self.max_seq_length = 32768

    def get_sentence_embedding_dimension(self):
        return self._dim

    def parameters(self):
        return iter([self._param])

    def __iter__(self):
        return iter(self._mods)


def test_check_model_config_accepts_expected_setup():
    cfg = qe.check_model_config(FakeModel())
    assert cfg["dimension"] == 1024 and cfg["padding_side"] == "left"
    assert cfg["modules"] == ["Transformer", "Pooling", "Normalize"]
    assert cfg["query_prompt"].startswith("Instruct:")


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"dim": 384}, "dimension"),
        ({"padding": "right"}, "padding_side"),
        ({"default": "query"}, "default_prompt_name"),
        ({"last": False}, "pooling_mode_lasttoken"),
        ({"dtype": "torch.bfloat16"}, "dtype"),
        ({"device": "cuda:0"}, "device"),
        ({"prompts": {"query": "Q", "document": "D"}}, "document prompt"),
        ({"modules": [Transformer(), Normalize()]}, "modules"),
    ],
)
def test_check_model_config_rejects_mismatches(kwargs, fragment):
    with pytest.raises(qe.ExperimentError, match=fragment):
        qe.check_model_config(FakeModel(**kwargs))


# --------------------------------------------------------------------------
# Memory guard (fake reader)
# --------------------------------------------------------------------------


def test_memory_gate_and_watchdog_thresholds():
    state = {"avail": 6 * GB, "commit": 10 * GB}
    guard = qe.MemoryGuard(reader=lambda: (state["avail"], state["commit"]))
    guard.gate("ok")
    assert guard.check_once() is True
    state["avail"] = int(4.9 * GB)
    with pytest.raises(qe.MemoryGateError, match="below the required 5.00 GB"):
        guard.gate("low")
    state["avail"] = int(1.4 * GB)
    assert guard.check_once() is False
    state["avail"] = 3 * GB
    state["commit"] = int(1.9 * GB)
    assert guard.check_once() is False
    summary = guard.summary()
    assert summary["min_available_gb_observed"] == pytest.approx(1.4, abs=0.01)
    assert summary["min_commit_available_gb_observed"] == pytest.approx(1.9, abs=0.01)


def test_watchdog_calls_abort_hook_not_exit():
    import threading

    fired = threading.Event()
    guard = qe.MemoryGuard(reader=lambda: (GB, 10 * GB), on_abort=fired.set)
    guard.start()
    assert fired.wait(2.0)
    guard.stop()


# --------------------------------------------------------------------------
# Experimental collection (temporary directory, real chromadb)
# --------------------------------------------------------------------------


def test_write_and_verify_experimental_collection(tmp_path):
    ids = ["doc:0", "doc:1", "doc:2"]
    metas = _metas()
    vecs = _vecs(3)
    target = tmp_path / "exp"
    qe.write_experimental_collection(target, "exp_col", ids, [qe.replace_embedding_model(m) for m in metas], vecs.tolist())
    summary = qe.verify_experimental_collection(target, "exp_col", ids, metas, vecs)
    assert summary["count"] == 3 and summary["dimension"] == 1024 and summary["metric"] == "cosine"
    assert summary["max_abs_vector_diff"] <= 1e-6
    r_ids, r_metas, r_embs, _ = qe.read_collection_raw(target, "exp_col", include_embeddings=True)
    assert r_ids == ids and all(m["embedding_model"] == qe.QWEN_MODEL for m in r_metas)
    with pytest.raises(qe.ExperimentError, match="already exists"):
        qe.write_experimental_collection(target, "exp_col", ids, metas, vecs.tolist())
    with pytest.raises(qe.ExperimentError, match="stored vectors differ"):
        qe.verify_experimental_collection(target, "exp_col", ids, metas, vecs[::-1])
    with pytest.raises(qe.ExperimentError, match="not found or unreadable"):
        qe.read_collection_raw(target, "typo")


def test_read_collection_raw_requires_existing_path(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(qe.ExperimentError, match="persist path does not exist"):
        qe.read_collection_raw(missing, "c")
    assert not missing.exists()


def test_stage_embed_refuses_existing_outputs(tmp_path):
    scratch = tmp_path / qe.SCRATCH_DIR
    scratch.mkdir()
    (scratch / qe.VECTORS_FILE).write_bytes(b"x")
    with pytest.raises(qe.ExperimentError, match="refusing to overwrite"):
        qe.stage_embed(tmp_path)


def test_stage_write_refuses_existing_experimental_path(tmp_path):
    (tmp_path / qe.EXP_PERSIST).mkdir(parents=True)
    with pytest.raises(qe.ExperimentError, match="refusing to overwrite or reuse"):
        qe.stage_write(tmp_path)


# --------------------------------------------------------------------------
# Credits vs baseline
# --------------------------------------------------------------------------


def test_check_credits_against_baseline():
    credits = {"chunk_grades": {"Q1": {"c1": 2, "c2": 1}, "O1": {}}, "partials": [], "span_chunks": {}}
    baseline = {
        "questions": [
            {"id": "Q1", "relevant_chunk_ids": {"strict": ["c1"], "lenient": ["c1", "c2"]}},
            {"id": "O1", "relevant_chunk_ids": {"strict": [], "lenient": []}},
        ],
        "partial_overlap_count": 0,
    }
    qe.check_credits_against_baseline(credits, baseline)
    bad = json.loads(json.dumps(credits))
    bad["chunk_grades"]["Q1"]["c2"] = 2
    with pytest.raises(qe.ExperimentError, match="Q1: strict"):
        qe.check_credits_against_baseline(bad, baseline)
    with pytest.raises(qe.ExperimentError, match="partial"):
        qe.check_credits_against_baseline({**credits, "partials": [{}]}, baseline)


# --------------------------------------------------------------------------
# Comparison (fake reports)
# --------------------------------------------------------------------------


def _q(qid, cat, rank, rr, rec, ev, irr, top1=0.5):
    mode = {"first_relevant_rank": rank, "reciprocal_rank": rr, "recall_at_k": rec,
            "evidence_recall_at_k": ev, "irrelevant_in_top_k": irr}
    ranking = [{"rank": i + 1, "chunk_id": f"c{i}", "grade": 0, "score": 0.1} for i in range(3)]
    view = {"strict": dict(mode), "lenient": dict(mode), "top1_score": top1, "ranking": ranking}
    return {"id": qid, "category": cat, "application": json.loads(json.dumps(view)),
            "diagnostic": json.loads(json.dumps(view))}


def _report(model, questions):
    return {"embedding": {"model": model}, "collection": {"name": "c"}, "timestamp": "t", "questions": questions}


BASE = _report("all-MiniLM-L6-v2", [
    _q("B1", "benchmark", 1, 1.0, 1.0, 1.0, 4),
    _q("P05", "personal-fact", 10, 0.0, 0.0, 0.0, 5),
    _q("P09", "personal-fact", 1, 1.0, 0.6667, 0.9091, 3),
    _q("O1", "out-of-corpus", None, None, None, None, 5, top1=0.08),
])


def test_compare_reports_all_pass():
    new = _report(qe.QWEN_MODEL, [
        _q("B1", "benchmark", 1, 1.0, 1.0, 1.0, 4),
        _q("P05", "personal-fact", 2, 0.5, 1.0, 1.0, 4),
        _q("P09", "personal-fact", 1, 1.0, 1.0, 1.0, 2),
        _q("O1", "out-of-corpus", None, None, None, None, 5, top1=0.4),
    ])
    cmp = qe.compare_reports(BASE, new)
    assert cmp["all_criteria_passed"], cmp["criteria"]
    assert cmp["aggregates"]["application"]["strict"]["baseline"]["mrr"] == pytest.approx(2 / 3)
    assert cmp["aggregates"]["application"]["strict"]["qwen"]["mrr"] == pytest.approx(2.5 / 3)
    assert cmp["improved_strict"] == ["P05"] and cmp["deteriorated_strict_2plus"] == []
    assert cmp["out_of_corpus"][0]["qwen_top1_score"] == 0.4
    assert cmp["aggregates"]["application"]["strict"]["baseline"]["no_relevant_in_top_k"] == ["P05"]
    md = qe.render_comparison_markdown(cmp)
    assert "PASS" in md and "FAIL" not in md and "P05" in md and "NOT comparable" in md


def test_compare_reports_failures_and_deterioration():
    new = _report(qe.QWEN_MODEL, [
        _q("B1", "benchmark", 4, 0.25, 1.0, 1.0, 4),
        _q("P05", "personal-fact", 8, 0.0, 0.0, 0.0, 5),
        _q("P09", "personal-fact", 3, 0.3333, 0.6667, 0.8, 3),
        _q("O1", "out-of-corpus", None, None, None, None, 5),
    ])
    cmp = qe.compare_reports(BASE, new)
    results = {c["criterion"]: c["passed"] for c in cmp["criteria"]}
    assert not cmp["all_criteria_passed"]
    assert results["P05 strict first relevant rank (diagnostic) <= 5"] is False
    assert results["P09 strict evidence-span recall@5 >= 0.909"] is False
    assert results["Overall strict MRR >= baseline + 0.05"] is False
    assert results["Benchmark + other-docs strict MRR >= 0.90"] is False
    assert cmp["deteriorated_strict_2plus"] == ["B1", "P09"]
    assert results["Questions deteriorating by >= 2 ranks (strict, diagnostic) <= 2"] is True
    assert "FAIL" in qe.render_comparison_markdown(cmp)


def test_compare_reports_rejects_mismatched_questions():
    new = _report(qe.QWEN_MODEL, BASE["questions"][:2])
    with pytest.raises(qe.ExperimentError, match="different question ids"):
        qe.compare_reports(BASE, new)


def test_cli_stages():
    assert qe.parse_args(["embed"]).stage == "embed"
    assert qe.parse_args(["compare", "--qwen-report", "x.json"]).qwen_report == "x.json"
    with pytest.raises(SystemExit):
        qe.parse_args(["deploy"])
