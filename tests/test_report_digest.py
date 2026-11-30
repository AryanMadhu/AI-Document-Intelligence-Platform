"""Content-digest behavior of eval/dataset_report.py.

Synthetic data only, temporary files only. No Chroma database, no model, no network.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *rel.split("/")))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rep = _load_module("eval_dataset_report_digest_tests", "eval/dataset_report.py")
rb, ds, bv = rep._rb(), rep._ds(), rep._bv()

PUB_DOC, PRIV_DOC = "pub.pdf", "hidden_doc.pdf"
COLL = "documents_cosine"
PENDING = "draft-pending-owner-verification"
PRIV_HASH = "b" * 64


def _span(tag):
    return " ".join(f"{tag}{c}" for c in "abcdef")


def _q(qid, category, doc, spans=(), **extra):
    q = {
        "id": qid,
        "category": category,
        "question": f"synthetic question {qid}",
        "expected": {"out-of-corpus": "refuse", "premise-correction": "correct-premise"}.get(category, "answer"),
        "evidence": [
            {"id": f"{qid}.s{i + 1}", "doc": doc, "page": 1, "grade": g, "span": s, "rationale": "r"}
            for i, (s, g) in enumerate(spans)
        ],
        "review_status": PENDING,
        "split": "validation",
        "type": "direct",
    }
    if category == "out-of-corpus":
        q.update({"type": "personal-adjacent", "ooc_reason": "absent from the corpus"})
    else:
        q["expected_answer"] = "synthetic answer"
    if category == "premise-correction":
        q.update({"type": "false-premise", "expected_behavior": "correct the premise"})
    q.update(extra)
    return q


def _questions():
    pub = [
        _q("Q1", "benchmark", PUB_DOC, [(_span("wq1x"), 2)], split="development"),
        _q("Q2", "benchmark", PUB_DOC, [(_span("wq2x"), 2)], split="validation"),
        _q("Q3", "benchmark", PUB_DOC, [(_span("wq3x"), 2)], split="holdout"),
        _q("O1", "out-of-corpus", PUB_DOC, split="validation"),
        _q("O2", "premise-correction", PUB_DOC, [(_span("wo2x"), 2)], split="holdout"),
    ]
    priv = [
        _q("SX1", "personal-fact", PRIV_DOC, [(_span("wsx1x"), 2)], split="development",
           fact_cluster="secret_cluster_tag"),
        _q("SX2", "named-entity", PRIV_DOC, [(_span("wsx2x"), 2)], split="validation"),
        _q("SX3", "personal-fact", PRIV_DOC, [(_span("wsx3x"), 2), (_span("wsx3y"), 2)], split="holdout",
           multi_part=True, components={"comp_alpha_x": ["SX3.s1"], "comp_beta_x": ["SX3.s2"]}),
    ]
    priv[0]["evidence"][0]["group"] = "secret_group"
    return pub, priv


def _records(pub, priv):
    def text(qs):
        return " ".join(ev["span"] for q in qs for ev in q["evidence"])

    return [
        rb.ChunkRecord("pub:0", PUB_DOC, 1, text(pub)),
        rb.ChunkRecord("hid:0", PRIV_DOC, 1, text(priv)),
    ]


def _write(path, questions, doc, corpus_version):
    data = {
        "version": 5,
        "corpus_version": corpus_version,
        "canonical_sources": {doc: {"type": "reconstructed_from_chunks"}},
        "questions": questions,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def _world(tmp_path, mutate=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    pub, priv = _questions()
    if mutate:
        mutate(pub, priv)
    records = _records(pub, priv)
    cv = bv.corpus_fingerprint(records, COLL)
    pub_data = _write(tmp_path / "pub.json", pub, PUB_DOC, cv)
    _write(tmp_path / "priv.json", priv, PRIV_DOC, cv)
    dataset = rb.load_dataset(tmp_path / "pub.json", tmp_path / "priv.json")
    credits = rb.derive_credits(dataset, records, lambda p, n: "")
    clusters = ds.compute_fact_clusters(dataset, credits["span_locations"])
    cluster_of = {qid: c["cluster_id"] for c in clusters for qid in c["question_ids"]}
    manifest = {
        "manifest_version": 1,
        "salt": "s",
        "questions": {q["id"]: {"split": q["split"], "cluster_id": cluster_of[q["id"]]} for q in pub + priv},
    }
    targets = {"benchmark": {"development": 1, "validation": 1, "holdout": 2}}
    return {
        "dataset": dataset, "records": records, "credits": credits, "clusters": clusters,
        "manifest": manifest, "targets": targets, "raw": copy.deepcopy(pub + priv),
        "hashes": {
            "public_dataset": "a" * 64, "public_manifest": "c" * 64, "targets": "d" * 64,
            "private_dataset": PRIV_HASH, "private_manifest": "e" * 64,
        },
        "texts": {"public_dataset.json": json.dumps(pub_data), "targets.json": json.dumps(targets)},
    }


def _build(w, hashes=None, generated_at="2026-01-01T00:00:00+00:00", test_summary=None):
    return rep.build_reports(
        w["dataset"], w["records"], COLL, w["credits"], w["clusters"], w["manifest"], w["targets"],
        w["raw"], w["hashes"] if hashes is None else hashes, "v5r2", generated_at, test_summary,
        public_texts=w["texts"],
    )


def _digests(reports):
    return reports[0]["content_digest"], reports[1]["content_digest"]


# --------------------------------------------------------------------------


def test_identical_inputs_give_identical_digests(tmp_path):
    a = _build(_world(tmp_path / "a"))
    b = _build(_world(tmp_path / "b"))
    assert a[0]["content_digest"] == b[0]["content_digest"]
    assert a[1]["content_digest"] == b[1]["content_digest"]


def test_timestamp_only_change_keeps_digests(tmp_path):
    w = _world(tmp_path)
    assert _digests(_build(w, generated_at="t1")) == _digests(_build(w, generated_at="t2"))


def test_test_summary_only_change_keeps_digests(tmp_path):
    w = _world(tmp_path)
    assert _digests(_build(w, test_summary="x")) == _digests(_build(w, test_summary="y"))


def test_public_only_change_changes_both_digests(tmp_path):
    base_pub, base_priv = _digests(_build(_world(tmp_path / "base")))

    w = _world(tmp_path / "hash")
    hashes = {**w["hashes"], "public_dataset": "f" * 64}
    pub, priv = _digests(_build(w, hashes=hashes))
    assert pub != base_pub
    assert priv != base_priv  # the private report embeds the public content

    def move(pub_q, priv_q):
        pub_q[1]["split"] = "holdout"

    pub, priv = _digests(_build(_world(tmp_path / "split", mutate=move)))
    assert pub != base_pub
    assert priv != base_priv


def test_private_only_change_changes_only_private_digest(tmp_path):
    base_pub, base_priv = _digests(_build(_world(tmp_path / "base")))

    w = _world(tmp_path / "hash")
    new_hash = "9" * 64
    hashes = {**w["hashes"], "private_dataset": new_hash}
    public, private = _build(w, hashes=hashes)
    assert private["content_digest"] != base_priv
    assert public["content_digest"] == base_pub
    assert new_hash not in json.dumps(public)
    assert new_hash in json.dumps(private)

    # A private question's type feeds private_counts.by_type, so the private digest changes.
    # The public counts.by_type are combined aggregates that include private questions,
    # so the public digest changes too (without naming the question).
    def retype(pub_q, priv_q):
        priv_q[0]["type"] = "identifier"

    pub_d, priv_d = _digests(_build(_world(tmp_path / "type", mutate=retype)))
    assert priv_d != base_priv
    assert pub_d != base_pub


def test_public_and_private_digests_differ(tmp_path):
    pub_d, priv_d = _digests(_build(_world(tmp_path)))
    assert pub_d != priv_d


def test_digest_matches_recomputation(tmp_path):
    for report in _build(_world(tmp_path)):
        assert rep.content_digest(report) == report["content_digest"]
