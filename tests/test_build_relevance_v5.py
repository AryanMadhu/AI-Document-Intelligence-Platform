"""Tests for eval/build_relevance_v5.py (Phase 4C). Synthetic data only:
no Chroma database, no model, no real dataset content."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("eval_build_v5_under_test", os.path.join(_ROOT, "eval", "build_relevance_v5.py"))
bv = importlib.util.module_from_spec(_spec)
sys.modules["eval_build_v5_under_test"] = bv
_spec.loader.exec_module(bv)
rb = bv._rb()
ds = bv._ds()

PUB_DOC = "pub.pdf"
PRIV_DOC = "secret_person.pdf"
PUB_TEXT = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon"
PRIV_TEXT = "jane example works at acme corp since 2020 and studied at sample university with honours in physics"
RECORDS = [rb.ChunkRecord("pubdoc:0", PUB_DOC, 1, PUB_TEXT), rb.ChunkRecord("privdoc:0", PRIV_DOC, 1, PRIV_TEXT)]
SALT = "test-salt"


def _base(part):
    if part == "public":
        return {
            "version": 4, "dataset_part": "public",
            "retired_span_ids": ["X07.s1"],
            "canonical_sources": {PUB_DOC: {"type": "reconstructed_from_chunks"}},
            "metrics": {"group_recall_at_k": {"definition": "d", "X09": "private group words", "A01": "public"}},
            "questions": [
                {"id": "A01", "category": "benchmark", "question": "q a01", "expected": "answer",
                 "evidence": [{"id": "A01.s1", "doc": PUB_DOC, "page": 1, "grade": 2, "span": "alpha beta gamma delta"}]},
                {"id": "O01", "category": "out-of-corpus", "question": "q o01", "expected": "refuse",
                 "all_chunks_irrelevant": True, "evidence": []},
            ],
        }
    return {
        "version": 4, "dataset_part": "private",
        "retired_span_ids": ["X07.s1"],
        "canonical_sources": {PRIV_DOC: {"type": "reconstructed_from_chunks"}},
        "questions": [
            {"id": "X09", "category": "personal-fact", "question": "q x09", "expected": "answer",
             "evidence": [{"id": "X09.s1", "doc": PRIV_DOC, "page": 1, "grade": 2, "span": "works at acme corp", "group": "employer_name"}]},
        ],
    }


def _overlays():
    public = {
        "header": {"description": "pub v5", "companion_file": "priv_v5.json"},
        "locked_questions": {
            "A01": {"type": "direct", "expected_answer": "alpha", "rationale": {"A01.s1": "defines alpha"}},
            "O01": {"type": "general", "ooc_reason": "unrelated", "expected_behavior": "refuse"},
        },
        "new_questions": [
            {"id": f"A{n:02d}", "category": "benchmark", "type": "paraphrased", "question": f"q a{n:02d}",
             "expected": "answer", "expected_answer": f"answer {n}", "fact_cluster": f"tag-a{n}",
             "evidence": [{"id": f"A{n:02d}.s1", "doc": PUB_DOC, "page": 1, "grade": 2,
                           "span": span, "rationale": "states it"}]}
            for n, span in ((2, "epsilon zeta eta"), (3, "theta iota kappa"), (4, "lambda mu nu"), (5, "xi omicron pi"))
        ] + [
            {"id": "A06", "category": "benchmark", "type": "direct", "question": "q a06", "expected": "answer",
             "expected_answer": "answer six", "evidence": [
                 {"id": "A06.s1", "doc": PUB_DOC, "page": 1, "grade": 2, "span": "beta gamma delta", "rationale": "overlaps A01"}]},
        ],
    }
    private = {
        "header": {"description": "priv v5"},
        "locked_questions": {"X09": {"type": "direct", "expected_answer": "Acme Corp.", "review_status": "draft",
                                      "rationale": {"X09.s1": "names employer"}}},
        "new_questions": [
            {"id": "X10", "category": "personal-fact", "type": "direct", "question": "q x10", "expected": "answer",
             "expected_answer": "Sample University", "review_status": "draft", "fact_cluster": "pf-school_name",
             "evidence": [{"id": "X10.s1", "doc": PRIV_DOC, "page": 1, "grade": 2, "span": "studied at sample university", "rationale": "names it"}]},
            {"id": "XO1", "category": "out-of-corpus", "type": "personal-adjacent", "question": "q xo1", "expected": "refuse",
             "all_chunks_irrelevant": True, "ooc_reason": "absent", "expected_behavior": "refuse", "evidence": []},
        ],
    }
    return public, private


TARGETS = {
    "benchmark": {"development": 2, "validation": 2, "holdout": 2},
    "personal-fact": {"development": 1, "holdout": 1},
    "out-of-corpus": {"development": 1, "validation": 1},
}


def _build(**overrides):
    pub_overlay, priv_overlay = _overlays()
    kwargs = dict(
        public_base=_base("public"), private_base=_base("private"),
        public_overlay=pub_overlay, private_overlay=priv_overlay,
        targets=TARGETS, salt=SALT, records=RECORDS,
        pdf_page_text_fn=lambda p, n: (_ for _ in ()).throw(AssertionError("no pdf")),
        collection_name="col",
    )
    kwargs.update(overrides)
    return bv.build(**kwargs)


def test_build_merges_locks_assigns_and_counts():
    public, private, summary = _build()
    pub = {q["id"]: q for q in public["questions"]}
    priv = {q["id"]: q for q in private["questions"]}
    assert public["version"] == private["version"] == 5
    assert re.match(r"^col; 2 chunks; chunk-text sha256 [0-9a-f]{12}$", public["corpus_version"])
    assert public["corpus_version"] == private["corpus_version"]
    for qid in ("A01", "O01"):
        assert pub[qid]["locked"] is True and pub[qid]["split"] == "development"
    assert priv["X09"]["locked"] is True and priv["X09"]["split"] == "development"
    assert pub["A01"]["evidence"][0]["rationale"] == "defines alpha"
    assert pub["A06"]["split"] == "development"  # overlaps the locked A01 fact
    assert all("locked" not in pub[q] for q in ("A02", "A03", "A04", "A05", "A06"))
    assert {pub[q]["split"] for q in ("A02", "A03", "A04", "A05")} == {"validation", "holdout"}
    assert public["counts"] == private["counts"] == {"questions": 10, "spans": 8, "grade2_spans": 8, "grade1_spans": 0}
    assert public["part_counts"]["questions"] == 7 and private["part_counts"]["questions"] == 3
    assert summary["spans_credited"] == 8 and summary["partial_overlaps"] == 0
    assert all(n == 0 for quota in summary["remaining"].values() for n in quota.values())
    again, _, _ = _build()
    assert again == public  # deterministic for the same salt


def test_public_header_is_sanitized_but_private_keeps_everything():
    public, private, _ = _build()
    groups = public["metrics"]["group_recall_at_k"]
    assert "X09" not in groups and groups["A01"] == "public" and "private_questions" in groups
    assert public["retired_span_ids"] == []
    assert private["retired_span_ids"] == ["X07.s1"]
    text = json.dumps(public)
    for forbidden in ("X09", "X10", "XO1", PRIV_DOC, "employer_name", "pf-school_name", "acme corp", "Sample University"):
        assert forbidden not in text


def test_original_fields_of_locked_questions_are_unchanged():
    public, private, _ = _build()
    base = _base("public")["questions"][0]
    merged = next(q for q in public["questions"] if q["id"] == "A01")
    assert {k: merged[k] for k in ("id", "category", "question", "expected")} == {k: base[k] for k in ("id", "category", "question", "expected")}
    assert {k: merged["evidence"][0][k] for k in ("id", "doc", "page", "grade", "span")} == base["evidence"][0]
    changed = copy.deepcopy(public["questions"])
    changed[0]["evidence"][0]["span"] = "other words"
    problems = bv.check_locked_identity(_base("public")["questions"], changed)
    assert problems == ["A01.s1: locked evidence field span changed"]
    unlocked = copy.deepcopy(public["questions"])
    unlocked[0]["split"] = "holdout"
    assert "A01: locked question is not locked to development" in bv.check_locked_identity(_base("public")["questions"], unlocked)


def test_overlay_errors():
    pub_overlay, priv_overlay = _overlays()
    del pub_overlay["locked_questions"]["O01"]
    with pytest.raises(bv.BuildError, match="no overlay entry for locked question O01"):
        _build(public_overlay=pub_overlay)
    pub_overlay, _ = _overlays()
    pub_overlay["new_questions"][0]["split"] = "holdout"
    with pytest.raises(bv.BuildError, match="A02: new questions must not set split or locked"):
        _build(public_overlay=pub_overlay)
    pub_overlay, _ = _overlays()
    pub_overlay["locked_questions"]["A01"]["category"] = "other-docs"
    with pytest.raises(bv.BuildError, match="unknown overlay fields"):
        _build(public_overlay=pub_overlay)
    # Owner-authorized wording revisions are allowed; the original text is kept verbatim.
    pub_overlay, _ = _overlays()
    pub_overlay["locked_questions"]["A01"]["question"] = "rewritten"
    public, _, _ = _build(public_overlay=pub_overlay)
    a01 = next(q for q in public["questions"] if q["id"] == "A01")
    assert a01["question"] == "rewritten" and a01["v4_question"] == "q a01"
    pub_overlay, _ = _overlays()
    pub_overlay["locked_questions"]["A01"]["rationale"]["A01.s9"] = "x"
    with pytest.raises(bv.BuildError, match="rationale given for unknown evidence"):
        _build(public_overlay=pub_overlay)
    pub_overlay, _ = _overlays()
    pub_overlay["new_questions"][1]["id"] = "A01"
    with pytest.raises(bv.BuildError, match="A01: duplicate question id"):
        _build(public_overlay=pub_overlay)
    base = _base("public")
    base["version"] = 5
    with pytest.raises(bv.BuildError, match="frozen version-4"):
        _build(public_base=base)


@pytest.mark.parametrize("leak", ["id", "span", "answer", "doc", "tag"])
def test_privacy_check_blocks_private_content_in_public(leak):
    pub_overlay, _ = _overlays()
    q = pub_overlay["new_questions"][0]
    if leak == "id":
        q["expected_answer"] = "see X10"
    elif leak == "span":
        q["expected_answer"] = "studied at sample university"
    elif leak == "answer":
        q["question"] = "Is it Sample University?"
    elif leak == "doc":
        q["expected_answer"] = PRIV_DOC
    else:
        q["fact_cluster"] = "pf-school_name"
    with pytest.raises((bv.BuildError, ds.SplitError)) as info:
        _build(public_overlay=pub_overlay)
    assert "privacy" in str(info.value)
    assert "X10" not in str(info.value)
    assert "sample university" not in str(info.value).lower()


def test_mixed_public_private_cluster_is_rejected():
    pub_overlay, _ = _overlays()
    pub_overlay["new_questions"][0]["fact_cluster"] = "shared-tag"
    _, priv_overlay = _overlays()
    priv_overlay["new_questions"][0]["fact_cluster"] = "shared-tag"
    with pytest.raises(ds.SplitError, match="privacy"):
        _build(public_overlay=pub_overlay, private_overlay=priv_overlay)


def test_span_errors_stop_the_build():
    pub_overlay, _ = _overlays()
    pub_overlay["new_questions"][0]["evidence"][0]["span"] = "not in the page text"
    with pytest.raises(rb.DatasetError, match=r"A02\.s1: missing"):
        _build(public_overlay=pub_overlay)


def test_multi_chunk_needs_two_credited_chunks():
    pub_overlay, _ = _overlays()
    q = pub_overlay["new_questions"][0]
    q["type"] = "multi-chunk"
    q["evidence"].append({"id": "A02.s2", "doc": PUB_DOC, "page": 1, "grade": 2, "span": "rho sigma tau", "rationale": "same chunk"})
    with pytest.raises(bv.BuildError, match="A02: multi-chunk question is credited to fewer than two chunks"):
        _build(public_overlay=pub_overlay)


def test_written_files_reload_as_valid_v5(tmp_path):
    public, private, _ = _build()
    pub_path = bv.write_exclusive(tmp_path / "pub.json", public)
    priv_path = bv.write_exclusive(tmp_path / "private" / "priv.json", private)
    summary = bv.revalidate(pub_path, priv_path, RECORDS, lambda p, n: "")
    assert summary["questions"] == 10
    data = rb.load_dataset(pub_path, priv_path)
    assert {f["version"] for f in data["files"]} == {5}
    with pytest.raises(bv.BuildError, match="already exists"):
        bv.write_exclusive(pub_path, public)


def test_cli_refuses_existing_outputs_before_doing_anything(tmp_path, capsys):
    existing = tmp_path / "out.json"
    existing.write_text("{}", encoding="utf-8")
    assert bv.main(["--salt", "s", "--public-out", str(existing), "--private-out", str(tmp_path / "p.json")]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert existing.read_text(encoding="utf-8") == "{}"
