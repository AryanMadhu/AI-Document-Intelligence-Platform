"""Tests for eval/dataset_report.py (Phase 4D).

Synthetic data only, temporary files only. No Chroma database, no model, no
network, no real dataset content.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *rel.split("/")))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rep = _load_module("eval_dataset_report_under_test", "eval/dataset_report.py")
rb, ds, bv = rep._rb(), rep._ds(), rep._bv()

PUB_DOC, PRIV_DOC = "pub.pdf", "hidden_doc.pdf"
COLL = "documents_cosine"
PENDING = "draft-pending-owner-verification"
PRIV_HASH = "b" * 64
PRIVATE_IDS = ("SX1", "SX2", "SX3")
PRIVATE_NAMES = ("secret_group", "secret_cluster_tag", "comp_alpha_x", "comp_beta_x", "hidden_doc.pdf")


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


def _world(tmp_path, mutate=None, corpus_version=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    pub, priv = _questions()
    if mutate:
        mutate(pub, priv)
    records = _records(pub, priv)
    cv = corpus_version or bv.corpus_fingerprint(records, COLL)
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


def _build(w, raw=None, texts=None, generated_at="2026-01-01T00:00:00+00:00", test_summary=None):
    return rep.build_reports(
        w["dataset"], w["records"], COLL, w["credits"], w["clusters"], w["manifest"], w["targets"],
        w["raw"] if raw is None else raw, w["hashes"], "v5r2", generated_at, test_summary,
        public_texts=w["texts"] if texts is None else texts,
    )


# --------------------------------------------------------------------------


def test_valid_dataset_is_structurally_valid_but_not_approved(tmp_path):
    public, private = _build(_world(tmp_path))
    assert all(public["checks"].values()), public["checks"]
    assert public["status"]["structurally_valid"] is True
    assert public["status"]["owner_approved"] is False
    assert public["status"]["frozen"] is False
    assert public["owner_review"] == {
        "scope": "private", "pending": 3, "approved": 0, "other": 0, "total": 3,
    }
    assert public["counts"]["questions"] == 8
    assert public["splits"]["totals"] == {"development": 2, "validation": 3, "holdout": 3}
    assert public["targets_deviation"]["benchmark"] == {"holdout": -1}
    assert private["part"] == "private" and public["part"] == "public"


def test_digest_ignores_time_and_summary_but_tracks_content(tmp_path):
    a = _build(_world(tmp_path / "a"), generated_at="t1", test_summary="x")
    b = _build(_world(tmp_path / "b"), generated_at="t2", test_summary="y")
    assert a[0]["content_digest"] == b[0]["content_digest"]
    assert a[1]["content_digest"] == b[1]["content_digest"]
    assert a[0]["content_digest"] == rep.content_digest(a[0])

    def move(pub, priv):
        pub[1]["split"] = "holdout"

    c = _build(_world(tmp_path / "c", mutate=move))
    assert c[0]["content_digest"] != a[0]["content_digest"]
    assert c[1]["content_digest"] != a[1]["content_digest"]


def test_public_report_has_no_private_markers_and_private_report_has_hash(tmp_path):
    public, private = _build(_world(tmp_path))
    text = json.dumps(public)
    for qid in PRIVATE_IDS:
        assert not re.search(rf"(?<![A-Za-z0-9]){qid}(?![A-Za-z0-9])", text)
    for name in PRIVATE_NAMES:
        assert name not in text
    assert PRIV_HASH not in text and "e" * 64 not in text
    assert "a" * 64 in text
    assert PRIV_HASH in json.dumps(private)
    assert private["private_counts"]["questions"] == 3


def test_owner_review_counts_and_statuses_untouched(tmp_path):
    w = _world(tmp_path)
    raw = copy.deepcopy(w["raw"])
    by_id = {q["id"]: q for q in raw}
    by_id["SX1"]["review_status"] = "approved"
    before = copy.deepcopy(raw)
    public, _ = _build(w, raw=raw)
    assert raw == before
    assert public["owner_review"] == {
        "scope": "private", "pending": 2, "approved": 1, "other": 0, "total": 3,
    }
    assert public["status"]["owner_approved"] is False
    for q in raw:
        if q["id"] in PRIVATE_IDS:
            q["review_status"] = "approved"
    public, _ = _build(w, raw=raw)
    assert public["status"]["owner_approved"] is True
    # Public questions never affect owner review.
    approved_review = public["owner_review"]
    by_id["Q1"]["review_status"] = "approved"
    assert _build(w, raw=raw)[0]["owner_review"] == approved_review
    del by_id["Q2"]["review_status"]
    assert _build(w, raw=raw)[0]["owner_review"] == approved_review
    del by_id["SX2"]["review_status"]
    public, private = _build(w, raw=raw)
    assert public["owner_review"]["other"] == 1
    assert private["owner_review_statuses"]["missing"] == 1


def test_corpus_fingerprint_mismatch_fails_validity(tmp_path):
    public, _ = _build(_world(tmp_path, corpus_version="wrong"))
    assert public["checks"]["corpus_fingerprint_matches"] is False
    assert public["corpus"]["fingerprint_matches"] is False
    assert public["status"]["structurally_valid"] is False


def test_leak_scan_detects_private_id_in_public_text(tmp_path):
    w = _world(tmp_path)
    clean, _ = _build(w)
    assert clean["public_leak_scan"]["public_files_clean"] is True
    texts = dict(w["texts"])
    texts["public_dataset.json"] += " see SX2 "
    public, _ = _build(w, texts=texts)
    assert public["public_leak_scan"]["files"]["public_dataset.json"]["private_ids"] == 1
    assert public["checks"]["public_files_clean"] is False
    assert public["status"]["structurally_valid"] is False


def test_private_tag_that_is_a_public_corpus_word_is_exempt(tmp_path):
    def mutate(pub, priv):
        priv[1]["evidence"][0]["group"] = "wq1xa"

    w = _world(tmp_path, mutate=mutate)
    assert "wq1xa" in w["texts"]["public_dataset.json"]
    public, _ = _build(w)
    assert public["public_leak_scan"]["public_files_clean"] is True
    assert public["public_leak_scan"]["exempt_tags_in_public_corpus"] == 1
    assert public["status"]["structurally_valid"] is True
    texts = dict(w["texts"])
    texts["public_dataset.json"] += " secret_group "
    public, _ = _build(w, texts=texts)
    assert public["public_leak_scan"]["public_files_clean"] is False


def test_premise_correction_is_separate_from_out_of_corpus(tmp_path):
    public, _ = _build(_world(tmp_path))
    assert public["premise_correction"] == {"count": 1, "by_split": {"holdout": 1}}
    assert public["out_of_corpus"] == {"count": 1, "personal_adjacent": 1}
    assert public["checks"]["premise_correction_separate"] is True
    assert public["checks"]["personal_adjacent_ok"] is True
    assert public["components"] == {"questions_with_components": 1, "multi_part_questions": 1}
    assert public["counts"]["answerable"] == 6


def test_component_on_grade1_span_is_rejected_by_load_dataset(tmp_path):
    q = _q("Q1", "benchmark", PUB_DOC, [(_span("wq1x"), 1), (_span("wq1y"), 2)], components={"c": ["Q1.s1"]})
    _write(tmp_path / "bad.json", [q], PUB_DOC, "cv")
    with pytest.raises(rb.DatasetError):
        rb.load_dataset(tmp_path / "bad.json")


def test_shared_fact_across_splits_raises_split_error(tmp_path):
    def share(pub, priv):
        pub[0]["fact_cluster"] = "shared"
        pub[1]["fact_cluster"] = "shared"

    with pytest.raises(ds.SplitError):
        _build(_world(tmp_path, mutate=share))


def _argv(tmp_path, public_out, private_out):
    return [
        "--public", str(tmp_path / "missing_a.json"), "--private", str(tmp_path / "missing_b.json"),
        "--manifest", str(tmp_path / "m.json"), "--targets", str(tmp_path / "t.json"),
        "--public-out", str(public_out), "--private-out", str(private_out),
        "--persist-path", str(tmp_path / "no_chroma"),
    ]


def test_cli_refuses_unsafe_output_location(tmp_path, capsys):
    rc = rep.main(_argv(tmp_path, tmp_path / "out" / "pub.json", tmp_path / "elsewhere" / "p.json"))
    assert rc == 2
    assert "--private-out" in capsys.readouterr().err
    assert not (tmp_path / "no_chroma").exists()
    assert not (tmp_path / "elsewhere").exists()
    rc = rep.main(_argv(tmp_path, tmp_path / "private" / "pub.json", tmp_path / "private" / "p.json"))
    assert rc == 2
    assert "--public-out" in capsys.readouterr().err
    assert not (tmp_path / "no_chroma").exists()


def test_cli_refuses_existing_output(tmp_path, capsys):
    existing = tmp_path / "out" / "pub.json"
    existing.parent.mkdir()
    existing.write_text("keep", encoding="utf-8")
    rc = rep.main(_argv(tmp_path, existing, tmp_path / "private" / "p.json"))
    assert rc == 2
    assert "already exists" in capsys.readouterr().err
    assert existing.read_text(encoding="utf-8") == "keep"
    assert not (tmp_path / "private").exists()
    assert not (tmp_path / "no_chroma").exists()
