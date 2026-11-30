"""Tests for the Phase 4C revision features: v5 category versioning
(personal-name -> named-entity), the premise-correction path, component-level
coverage, time-sensitive flags, wording revisions of locked questions, split
pinning and component-name privacy. Synthetic data only: no Chroma database,
no model, no real dataset content."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime
from types import SimpleNamespace

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *rel.split("/")))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bv = _load("eval_build_v5_for_revision_tests", "eval/build_relevance_v5.py")
rb = bv._rb()
ds = bv._ds()
qe = _load("eval_qwen_for_revision_tests", "eval/qwen_experiment.py")

DOC = "d.pdf"
SRC = {DOC: {"type": "reconstructed_from_chunks"}}


def _q(qid, category, spans, page=1, **extra):
    q = {
        "id": qid, "category": category, "question": f"SECRET Q {qid}",
        "expected": {"out-of-corpus": "refuse", "premise-correction": "correct-premise"}.get(category, "answer"),
        "evidence": [
            {"id": f"{qid}.s{i + 1}", "doc": DOC, "page": p, "grade": g, "span": s, "rationale": "r"}
            for i, (s, g, p) in enumerate((s if len(s) == 3 else (s[0], s[1], page)) for s in spans)
        ],
    }
    if category == "out-of-corpus":
        q.update({"type": "general", "ooc_reason": "absent", "evidence": []})
    elif category == "premise-correction":
        q.update({"type": "false-premise", "expected_answer": "the premise is false", "expected_behavior": "correct it"})
    else:
        q.update({"type": "direct", "expected_answer": "answer"})
    q.setdefault("split", "validation")
    q.update(extra)
    return q


def _write(tmp_path, name, questions, version=5):
    data = {"version": version, "canonical_sources": SRC, "questions": questions}
    if version == 5:
        data["corpus_version"] = "c1"
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _load_ds(tmp_path, questions, version=5):
    return rb.load_dataset(_write(tmp_path, "p.json", questions, version))


# --------------------------------------------------------------------------
# Category versioning
# --------------------------------------------------------------------------


def test_category_constants_and_mapping():
    assert rb.CATEGORY_MAP_V4_TO_V5 == {"personal-name": "named-entity"}
    assert "personal-name" in rb.CATEGORIES_V4 and "named-entity" not in rb.CATEGORIES_V4
    assert "named-entity" in rb.CATEGORIES_V5 and "personal-name" not in rb.CATEGORIES_V5
    assert rb.PREMISE_CORRECTION in rb.CATEGORIES_V5 and rb.PREMISE_CORRECTION not in rb.CATEGORIES_V4
    assert rb.CATEGORIES == rb.CATEGORIES_V4  # historical alias unchanged


def test_v5_rejects_old_label_and_v4_rejects_new_labels(tmp_path):
    with pytest.raises(rb.DatasetError, match="N1: category was renamed in version 5"):
        _load_ds(tmp_path, [_q("N1", "personal-name", [("w1 w2", 2)])])
    _load_ds(tmp_path, [_q("N1", "named-entity", [("w1 w2", 2)])])
    v4 = {"id": "N1", "category": "named-entity", "question": "q", "expected": "answer",
          "evidence": [{"id": "N1.s1", "doc": DOC, "page": 1, "grade": 2, "span": "w1 w2"}]}
    with pytest.raises(rb.DatasetError, match="N1: invalid category"):
        _load_ds(tmp_path, [v4], version=4)
    v4["category"] = "personal-name"
    _load_ds(tmp_path, [v4], version=4)


# --------------------------------------------------------------------------
# Premise-correction schema
# --------------------------------------------------------------------------


def test_premise_correction_valid_and_rules(tmp_path):
    _load_ds(tmp_path, [_q("PC1", "premise-correction", [("w1 w2", 2)])])
    bad = [
        (_q("PC1", "premise-correction", [("w1 w2", 2)], expected="refuse"), "expected must be 'correct-premise'"),
        (_q("PC1", "premise-correction", [("w1 w2", 2)], type="direct"), "PC1: invalid question type"),
        (_q("PC1", "premise-correction", []), "PC1: question has no evidence"),
        (_q("O1", "out-of-corpus", [], type="false-premise"), "O1: false-premise questions must use the premise-correction category"),
        (_q("A1", "benchmark", [("w1 w2", 2)], expected="correct-premise"), "A1: expected must be 'refuse' for out-of-corpus"),
    ]
    for question, fragment in bad:
        with pytest.raises(rb.DatasetError, match=fragment):
            _load_ds(tmp_path, [question])
    missing = _q("PC1", "premise-correction", [("w1 w2", 2)])
    del missing["expected_behavior"]
    with pytest.raises(rb.DatasetError, match="PC1: expected_behavior is required for premise-correction"):
        _load_ds(tmp_path, [missing])


# --------------------------------------------------------------------------
# Components and time_sensitive validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "components, fragment",
    [
        ({}, "components must be a non-empty object"),
        ({"a": []}, "invalid component"),
        ({"a": ["M1.s3"]}, "component spans must be grade-2 evidence"),
        ({"a": ["M1.s9"]}, "component spans must be grade-2 evidence"),
        ({"a": ["M1.s1"], "b": ["M1.s1"]}, "a span belongs to more than one component"),
    ],
)
def test_component_validation(tmp_path, components, fragment):
    q = _q("M1", "benchmark", [("w1 w2", 2), ("w3 w4", 2), ("w5 w6", 1)], components=components)
    with pytest.raises(rb.DatasetError, match=fragment):
        _load_ds(tmp_path, [q])


def test_multi_part_needs_two_components_in_v5(tmp_path):
    q = _q("M1", "benchmark", [("w1 w2", 2), ("w3 w4", 2)], multi_part=True)
    with pytest.raises(rb.DatasetError, match="M1: multi_part question needs at least two components"):
        _load_ds(tmp_path, [q])
    q["components"] = {"first": ["M1.s1"]}
    with pytest.raises(rb.DatasetError, match="needs at least two components"):
        _load_ds(tmp_path, [q])
    q["components"] = {"first": ["M1.s1"], "second": ["M1.s2"]}
    _load_ds(tmp_path, [q])


def test_component_messages_do_not_name_components(tmp_path):
    q = _q("M1", "benchmark", [("w1 w2", 2)], components={"secret_component_name": ["M1.s9"]})
    with pytest.raises(rb.DatasetError) as info:
        _load_ds(tmp_path, [q])
    assert "secret_component_name" not in str(info.value)


def test_time_sensitive_flag(tmp_path):
    _load_ds(tmp_path, [_q("T1", "benchmark", [("w1 w2", 2)], time_sensitive=True)])
    with pytest.raises(rb.DatasetError, match="T1: time_sensitive must be true or false"):
        _load_ds(tmp_path, [_q("T1", "benchmark", [("w1 w2", 2)], time_sensitive="yes")])


# --------------------------------------------------------------------------
# Component coverage in evaluate_ranking
# --------------------------------------------------------------------------


def _ctx(components):
    return {"id": "X", "chunk_grades": {"c1": 2, "c2": 2, "c3": 2}, "spans": [], "components": components}


def test_component_coverage_partial_answer_is_not_complete():
    ctx = _ctx({"first": [{"c1"}], "second": [{"c2"}]})
    ranking = [{"chunk_id": "c1", "score": 0.9}, {"chunk_id": "z", "score": 0.5}, {"chunk_id": "c2", "score": 0.1}]
    res = rb.evaluate_ranking(ctx, ranking, 2)
    assert res["components"]["first"] == {"spans": 1, "represented": 1, "covered": True}
    assert res["components"]["second"] == {"spans": 1, "represented": 0, "covered": False}
    assert res["component_coverage"] == {"components": 2, "fully_covered": 1, "partially_covered": 0,
                                         "not_covered": 1, "complete": False}
    assert rb.evaluate_ranking(ctx, ranking, 3)["component_coverage"]["complete"] is True


def test_component_with_two_spans_is_partial_until_both_are_present():
    ctx = _ctx({"pair": [{"c1"}, {"c3"}]})
    res = rb.evaluate_ranking(ctx, [{"chunk_id": "c1", "score": 1.0}, {"chunk_id": "c3", "score": 0.5}], 1)
    assert res["component_coverage"]["partially_covered"] == 1 and res["component_coverage"]["complete"] is False
    assert rb.evaluate_ranking(ctx, [{"chunk_id": "c1", "score": 1.0}, {"chunk_id": "c3", "score": 0.5}], 2)["component_coverage"]["complete"]


def test_no_components_gives_none():
    res = rb.evaluate_ranking({"id": "X", "chunk_grades": {}, "spans": []}, [{"chunk_id": "a", "score": 1.0}], 1)
    assert res["components"] == {} and res["component_coverage"] is None


# --------------------------------------------------------------------------
# Separate scoring and report rendering (end to end, synthetic)
# --------------------------------------------------------------------------

P1 = "one two three four five six"
P2 = "seven eight nine ten eleven twelve"
RECORDS = [rb.ChunkRecord("d:0", DOC, 1, P1), rb.ChunkRecord("d:1", DOC, 2, P2)]


def _rc(chunk_id, score):
    rec = next(r for r in RECORDS if r.chunk_id == chunk_id)
    return SimpleNamespace(chunk=SimpleNamespace(document_name=rec.document_name, page_number=rec.page_number,
                                                 chunk_text=rec.text), score=score)


def test_premise_correction_and_ooc_are_scored_separately(tmp_path):
    questions = [
        _q("B1", "benchmark", [("one two three", 2, 1), ("seven eight nine", 2, 2)], multi_part=True,
           components={"first": ["B1.s1"], "second": ["B1.s2"]}),
        _q("PC1", "premise-correction", [("ten eleven twelve", 2, 2)]),
        _q("O1", "out-of-corpus", []),
    ]
    dataset = _load_ds(tmp_path, questions)
    credits = rb.derive_credits(dataset, RECORDS, lambda p, n: "")
    info = rb.CollectionInfo(name="c", metric="cosine", metric_source="t", records=list(RECORDS))
    report = rb.run_evaluation(
        dataset, info, credits,
        lambda text: [_rc("d:0", 0.9)],
        lambda text: [_rc("d:0", 0.9), _rc("d:1", 0.8)],
        top_k=1, min_relevance_score=None, embedding_provider="p", embedding_model="m",
        started_at=datetime(2026, 1, 1),
    )
    strict = report["aggregates"]["diagnostic"]["strict"]["overall"]
    assert strict["questions_with_relevant_chunks"] == 1  # only B1; PC1 and O1 excluded
    assert strict["mrr"] == pytest.approx(1.0)
    assert strict["out_of_corpus"]["questions"] == 1
    assert strict["premise_correction"]["questions"] == 1
    assert strict["premise_correction"]["mrr"] == pytest.approx(0.5)
    assert strict["component_coverage"] == {"questions": 1, "complete": 0, "mean_fraction_fully_covered": 0.5}
    app = report["aggregates"]["application"]["strict"]["overall"]
    assert app["premise_correction"]["mrr"] == 0.0 and app["premise_correction"]["questions_with_no_relevant_in_ranking"] == 1
    b1 = next(q for q in report["questions"] if q["id"] == "B1")
    assert b1["application"]["component_coverage"]["complete"] is False
    assert report["category_mapping_v4_to_v5"] == {"personal-name": "named-entity"}
    md = rb.render_markdown(report)
    assert "## Premise-correction cases" in md and "## Component coverage" in md
    assert "SECRET Q" not in md and "SECRET Q" not in json.dumps(report)
    assert "first" not in md.split("## Component coverage")[1]  # counts only in markdown


def test_qwen_summary_excludes_premise_correction():
    def row(qid, category, rr):
        mode = {"reciprocal_rank": rr, "recall_at_k": 1.0, "evidence_recall_at_k": 1.0, "irrelevant_in_top_k": 1}
        return {"id": qid, "category": category, "application": {"strict": dict(mode), "lenient": dict(mode)}}
    rows = [row("A", "benchmark", 1.0), row("PC", "premise-correction", 0.0)]
    summary = qe.summarize_questions(rows, "application", "strict")
    assert summary["questions"] == 1 and summary["mrr"] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Build: wording revision, category mapping, pinning, privacy
# --------------------------------------------------------------------------

PUB_TEXT = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
PRIV_TEXT = "jane example works at acme corp and studied at sample university with honours in physics"
PUB_DOC, PRIV_DOC = "pub.pdf", "priv_person.pdf"
B_RECORDS = [rb.ChunkRecord("pub:0", PUB_DOC, 1, PUB_TEXT), rb.ChunkRecord("priv:0", PRIV_DOC, 1, PRIV_TEXT)]


def _ev(qid, span, doc, grade=2, n=1):
    return {"id": f"{qid}.s{n}", "doc": doc, "page": 1, "grade": grade, "span": span}


def _bases():
    public = {"version": 4, "canonical_sources": {PUB_DOC: {"type": "reconstructed_from_chunks"}}, "questions": [
        {"id": "A01", "category": "benchmark", "question": "q a01", "expected": "answer", "evidence": [_ev("A01", "alpha beta gamma", PUB_DOC)]},
        {"id": "O01", "category": "out-of-corpus", "question": "q o01", "expected": "refuse", "all_chunks_irrelevant": True, "evidence": []},
    ]}
    private = {"version": 4, "canonical_sources": {PRIV_DOC: {"type": "reconstructed_from_chunks"}}, "questions": [
        {"id": "X01", "category": "personal-name", "question": "Who am I?", "expected": "answer", "evidence": [_ev("X01", "jane example", PRIV_DOC)]},
        {"id": "X02", "category": "personal-fact", "question": "q x02", "expected": "answer", "evidence": [_ev("X02", "studied at sample university", PRIV_DOC)]},
    ]}
    return public, private


def _overlays(public_components=None):
    def new(qid, category, span, doc, **extra):
        ev = dict(_ev(qid, span, doc), rationale="r")
        q = {"id": qid, "category": category, "question": f"q {qid}", "evidence": [ev],
             "expected": "correct-premise" if category == "premise-correction" else "answer",
             "type": "false-premise" if category == "premise-correction" else "direct",
             "expected_answer": "a"}
        if category == "premise-correction":
            q["expected_behavior"] = "correct it"
        q.update(extra)
        return q
    a02_extra = {"components": public_components} if public_components else {}
    public = {
        "locked_questions": {
            "A01": {"type": "direct", "expected_answer": "alpha", "rationale": {"A01.s1": "r"}},
            "O01": {"type": "general", "ooc_reason": "absent", "expected_behavior": "refuse"},
        },
        "new_questions": [
            new("A02", "benchmark", "epsilon zeta eta", PUB_DOC, **a02_extra),
            new("A03", "premise-correction", "zeta eta", PUB_DOC),
        ],
    }
    private = {
        "locked_questions": {
            "X01": {"type": "direct", "question": "What is my name?", "expected_answer": "Jane Example", "rationale": {"X01.s1": "r"}},
            "X02": {"type": "direct", "expected_answer": "Sample University", "rationale": {"X02.s1": "r"}},
        },
        "new_questions": [
            new("X03", "named-entity", "acme corp", PRIV_DOC),
            new("X04", "personal-fact", "honours in physics", PRIV_DOC, components={"secret_component": ["X04.s1"]}),
        ],
    }
    return public, private


TARGETS = {
    "benchmark": {"development": 1, "validation": 1},
    "premise-correction": {"validation": 1},
    "named-entity": {"development": 1, "holdout": 1},
    "personal-fact": {"development": 1, "validation": 1},
    "out-of-corpus": {"development": 1},
}


def _build(pinned=None, public_components=None):
    pub_base, priv_base = _bases()
    pub_ov, priv_ov = _overlays(public_components)
    return bv.build(public_base=pub_base, private_base=priv_base, public_overlay=pub_ov, private_overlay=priv_ov,
                    targets=TARGETS, salt="s", records=B_RECORDS, pdf_page_text_fn=lambda p, n: "",
                    collection_name="col", pinned_splits=pinned)


def test_locked_wording_revision_and_category_mapping(tmp_path):
    public, private, _ = _build()
    x01 = next(q for q in private["questions"] if q["id"] == "X01")
    assert x01["question"] == "What is my name?" and x01["v4_question"] == "Who am I?"
    assert x01["category"] == "named-entity" and x01["v4_category"] == "personal-name"
    assert x01["evidence"][0]["span"] == "jane example" and x01["locked"] is True
    x02 = next(q for q in private["questions"] if q["id"] == "X02")
    assert x02["category"] == "personal-fact" and "v4_category" not in x02 and "v4_question" not in x02
    a03 = next(q for q in public["questions"] if q["id"] == "A03")
    a02 = next(q for q in public["questions"] if q["id"] == "A02")
    assert a03["category"] == "premise-correction" and a03["split"] == a02["split"]  # same fact cluster
    pub_path = bv.write_exclusive(tmp_path / "pub.json", public)
    priv_path = bv.write_exclusive(tmp_path / "private" / "priv.json", private)
    bv.revalidate(pub_path, priv_path, B_RECORDS, lambda p, n: "")


def test_identity_check_still_catches_changed_evidence_after_revision():
    public, private, _ = _build()
    changed = json.loads(json.dumps(private["questions"]))
    changed[0]["evidence"][0]["span"] = "other"
    assert "X01.s1: locked evidence field span changed" in bv.check_locked_identity(_bases()[1]["questions"], changed)
    changed = json.loads(json.dumps(private["questions"]))
    changed[0]["v4_question"] = "Something else"
    assert "X01: locked field question changed" in bv.check_locked_identity(_bases()[1]["questions"], changed)
    changed = json.loads(json.dumps(private["questions"]))
    changed[0]["category"] = "personal-fact"
    assert "X01: locked category does not follow the v4-to-v5 mapping" in bv.check_locked_identity(_bases()[1]["questions"], changed)


def test_pinning_keeps_earlier_splits_and_rejects_conflicts():
    _, private, summary = _build(pinned={"X03": "validation"})
    assert next(q for q in private["questions"] if q["id"] == "X03")["split"] == "validation"
    assert summary["remaining"]["named-entity"]["holdout"] == 1  # quota not used; reported, not forced
    with pytest.raises(ds.SplitError, match="conflicting fixed splits"):
        _build(pinned={"A02": "validation", "A03": "holdout"})
    with pytest.raises(bv.BuildError, match="ZZ: pinned question is not in the dataset"):
        _build(pinned={"ZZ": "holdout"})


def test_private_component_names_cannot_appear_in_public():
    public, _, _ = _build()
    assert "secret_component" not in json.dumps(public)
    with pytest.raises(bv.BuildError, match="privacy"):
        _build(public_components={"secret_component": ["A02.s1"]})
