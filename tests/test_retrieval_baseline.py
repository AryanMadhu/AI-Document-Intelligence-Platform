"""Tests for eval/retrieval_baseline.py (Task 17D.2).

Everything here uses stubs and temporary files. No real Chroma database, no
embedding model and no LLM is touched. ``eval/`` has no ``__init__.py`` and its
name shadows the builtin ``eval``, so the module is loaded from its file path
(same convention as tests/test_eval_metrics.py).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime
from types import SimpleNamespace

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODULE_NAME = "eval_retrieval_baseline_under_test"
_spec = importlib.util.spec_from_file_location(
    _MODULE_NAME, os.path.join(_ROOT, "eval", "retrieval_baseline.py")
)
assert _spec is not None and _spec.loader is not None
rb = importlib.util.module_from_spec(_spec)
sys.modules[_MODULE_NAME] = rb
_spec.loader.exec_module(rb)

# --------------------------------------------------------------------------
# Fixture data (all invented)
# --------------------------------------------------------------------------

S1 = "alpha one is the first fact about training models"
S2 = "beta two is the second fact about inference models"
S3 = "gamma three is a third fact about datasets and splits"
S4 = "delta four is the fourth fact about evaluation metrics"
S5 = "epsilon five is a private detail about jane doe resume"
CHUNK_A = f"{S1}, {S2}"
CHUNK_B = f"{S2}. {S3}"
PUB_DOC = "alpha_public.pdf"
PRIV_DOC = "private_jane_resume.pdf"

Q_TEXT = {
    "T1": "SENTINEL_QUESTION_T1 first fact",
    "T2": "SENTINEL_QUESTION_T2 private detail",
    "T3": "SENTINEL_QUESTION_T3 unrelated",
}

REC_A = rb.ChunkRecord("docA:0", PUB_DOC, 1, CHUNK_A)
REC_B = rb.ChunkRecord("docA:1", PUB_DOC, 1, CHUNK_B)
REC_C = rb.ChunkRecord("docA:2", PUB_DOC, 2, S4)
REC_D = rb.ChunkRecord("docP:0", PRIV_DOC, 1, S5)
RECORDS = [REC_A, REC_B, REC_C, REC_D]
BY_ID = {r.chunk_id: r for r in RECORDS}

# question text -> full diagnostic ranking [(chunk id, score)]
RANKINGS = {
    Q_TEXT["T1"]: [("docP:0", 0.9), ("docA:1", 0.8), ("docA:2", 0.7), ("docA:0", 0.6)],
    Q_TEXT["T2"]: [("docA:0", 0.5), ("docP:0", 0.45), ("docA:1", 0.4), ("docA:2", 0.3)],
    Q_TEXT["T3"]: [("docA:0", 0.31), ("docA:1", 0.30), ("docA:2", 0.2), ("docP:0", 0.1)],
}
TOP_K = 2

T1 = {
    "id": "T1",
    "category": "benchmark",
    "question": Q_TEXT["T1"],
    "expected": "answer",
    "evidence": [
        {"id": "T1.s1", "doc": PUB_DOC, "page": 1, "grade": 2, "span": S1, "group": "g_a"},
        {"id": "T1.s2", "doc": PUB_DOC, "page": 1, "grade": 2, "span": S3, "group": "g_b"},
        {"id": "T1.s3", "doc": PUB_DOC, "page": 1, "grade": 1, "span": S2},
        {"id": "T1.s4", "doc": PUB_DOC, "page": 2, "grade": 1, "span": S4},
    ],
}
T2 = {
    "id": "T2",
    "category": "personal-fact",
    "question": Q_TEXT["T2"],
    "expected": "answer",
    "evidence": [{"id": "T2.s1", "doc": PRIV_DOC, "page": 1, "grade": 2, "span": S5}],
}
T3 = {
    "id": "T3",
    "category": "out-of-corpus",
    "question": Q_TEXT["T3"],
    "expected": "refuse",
    "evidence": [],
    "all_chunks_irrelevant": True,
}


def _public_data():
    return {
        "version": 4,
        "retired_span_ids": ["P07.s1", "P10.s3"],
        "canonical_sources": {PUB_DOC: {"type": "reconstructed_from_chunks"}},
        "questions": [json.loads(json.dumps(T1)), json.loads(json.dumps(T3))],
    }


def _private_data():
    return {
        "version": 4,
        "retired_span_ids": ["P07.s1", "P10.s3"],
        "canonical_sources": {PRIV_DOC: {"type": "reconstructed_from_chunks"}},
        "questions": [json.loads(json.dumps(T2))],
    }


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _no_pdf(path, page):
    raise AssertionError("no PDF access expected")


def _rc(chunk_id, score):
    rec = BY_ID[chunk_id]
    return SimpleNamespace(
        chunk=SimpleNamespace(
            document_name=rec.document_name, page_number=rec.page_number, chunk_text=rec.text
        ),
        score=score,
    )


def _collection():
    return rb.CollectionInfo(
        name="documents_cosine", metric="cosine", metric_source="test", records=list(RECORDS)
    )


def _retrieve(text):
    return [_rc(cid, s) for cid, s in RANKINGS[text][:TOP_K]]


def _full(text):
    return [_rc(cid, s) for cid, s in RANKINGS[text]]


@pytest.fixture
def paths(tmp_path):
    return (
        _write(tmp_path / "pub.json", _public_data()),
        _write(tmp_path / "priv.json", _private_data()),
    )


@pytest.fixture
def dataset(paths):
    return rb.load_dataset(paths[0], paths[1])


@pytest.fixture
def credits(dataset):
    return rb.derive_credits(dataset, RECORDS, _no_pdf)


@pytest.fixture
def report(dataset, credits):
    return rb.run_evaluation(
        dataset,
        _collection(),
        credits,
        _retrieve,
        _full,
        top_k=TOP_K,
        min_relevance_score=None,
        embedding_provider="fake-provider",
        embedding_model="fake-model",
        started_at=datetime(2026, 1, 2, 3, 4, 5),
    )


def _q(report, qid):
    return next(q for q in report["questions"] if q["id"] == qid)


# --------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------


def test_normalize_n2():
    assert rb.normalize_n2("  Caf\u00e9-AU  lait!! ") == "cafe au lait"
    assert rb.normalize_n2("Cafe\u0301") == "cafe"


def test_combined_counts(dataset):
    summary = rb.summarize_dataset(dataset)
    assert summary["questions"] == 3
    assert summary["spans"] == 5
    assert summary["grade2_spans"] == 3
    assert summary["grade1_spans"] == 2
    assert summary["questions_by_category"] == {
        "benchmark": 1,
        "out-of-corpus": 1,
        "personal-fact": 1,
    }
    assert summary["spans_by_provenance"] == {"reconstructed_from_chunks": 5}
    assert [f["label"] for f in summary["files"]] == ["public", "private"]
    assert [q["id"] for q in dataset["questions"]] == ["T1", "T3", "T2"]


def test_public_only(paths):
    dataset = rb.load_dataset(paths[0])
    assert [q["id"] for q in dataset["questions"]] == ["T1", "T3"]


def test_missing_private_file_is_clear_error(paths, tmp_path):
    with pytest.raises(rb.DatasetError, match="private dataset file not found"):
        rb.load_dataset(paths[0], tmp_path / "absent.json")


def _load_with(tmp_path, mutate):
    pub = _public_data()
    mutate(pub)
    return rb.load_dataset(_write(tmp_path / "p.json", pub))


@pytest.mark.parametrize("bad", [0, 3, "2", True, None])
def test_invalid_grade_rejected(tmp_path, bad):
    def mutate(pub):
        pub["questions"][0]["evidence"][0]["grade"] = bad

    with pytest.raises(rb.DatasetError, match=r"T1\.s1: invalid grade"):
        _load_with(tmp_path, mutate)


def test_missing_evidence_id_rejected(tmp_path):
    def mutate(pub):
        del pub["questions"][0]["evidence"][0]["id"]

    with pytest.raises(rb.DatasetError, match="no valid id"):
        _load_with(tmp_path, mutate)


def test_evidence_id_must_belong_to_question(tmp_path):
    def mutate(pub):
        pub["questions"][0]["evidence"][0]["id"] = "OTHER.s1"

    with pytest.raises(rb.DatasetError, match="does not belong"):
        _load_with(tmp_path, mutate)


def test_duplicate_evidence_id_rejected(tmp_path):
    def mutate(pub):
        pub["questions"][0]["evidence"][1]["id"] = "T1.s1"

    with pytest.raises(rb.DatasetError, match="duplicate evidence id"):
        _load_with(tmp_path, mutate)


def test_question_without_evidence_rejected(tmp_path):
    def mutate(pub):
        pub["questions"][0]["evidence"] = []

    with pytest.raises(rb.DatasetError, match="has no evidence"):
        _load_with(tmp_path, mutate)


def test_out_of_corpus_with_evidence_rejected(tmp_path):
    def mutate(pub):
        pub["questions"][1]["evidence"] = [json.loads(json.dumps(T1["evidence"][0]))]
        pub["questions"][1]["evidence"][0]["id"] = "T3.s1"

    with pytest.raises(rb.DatasetError, match="must have no evidence"):
        _load_with(tmp_path, mutate)


def test_placeholder_span_rejected(tmp_path):
    def mutate(pub):
        pub["questions"][0]["evidence"][0]["span"] = "@@TODO"

    with pytest.raises(rb.DatasetError, match="placeholder span"):
        _load_with(tmp_path, mutate)


def test_retired_id_rejected(tmp_path):
    def mutate(pub):
        pub["retired_span_ids"] = ["T1.s1"]

    with pytest.raises(rb.DatasetError, match="retired evidence id"):
        _load_with(tmp_path, mutate)


def test_unknown_doc_rejected(tmp_path):
    def mutate(pub):
        pub["questions"][0]["evidence"][0]["doc"] = "nowhere.pdf"

    with pytest.raises(rb.DatasetError, match="no canonical_sources entry"):
        _load_with(tmp_path, mutate)


def test_duplicate_question_id_across_files(paths, tmp_path):
    priv = _private_data()
    priv["questions"][0]["id"] = "T1"
    priv["questions"][0]["evidence"][0]["id"] = "T1.zz"
    with pytest.raises(rb.DatasetError, match="duplicate question id"):
        rb.load_dataset(paths[0], _write(tmp_path / "p2.json", priv))


def test_dataset_errors_do_not_leak_private_text(paths, tmp_path):
    priv = _private_data()
    priv["questions"][0]["evidence"][0]["grade"] = 9
    with pytest.raises(rb.DatasetError) as info:
        rb.load_dataset(paths[0], _write(tmp_path / "p3.json", priv))
    message = str(info.value)
    # Phase 4D policy: private question/evidence IDs are redacted, the problem is still reported.
    assert "[private]: invalid grade" in message
    assert "T2" not in message
    for secret in (S5, "jane", PRIV_DOC, Q_TEXT["T2"]):
        assert secret not in message


def test_malformed_json_error_is_value_free(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json " + S5, encoding="utf-8")
    with pytest.raises(rb.DatasetError) as info:
        rb.load_dataset(bad)
    assert S5 not in str(info.value)


# --------------------------------------------------------------------------
# Credit derivation
# --------------------------------------------------------------------------


def test_credits_and_grades(credits):
    assert credits["chunk_grades"]["T1"] == {"docA:0": 2, "docA:1": 2, "docA:2": 1}
    assert credits["chunk_grades"]["T2"] == {"docP:0": 2}
    assert credits["chunk_grades"]["T3"] == {}
    assert credits["span_chunks"]["T1.s3"] == ["docA:0", "docA:1"]
    assert credits["span_chunks"]["T1.s1"] == ["docA:0"]
    assert credits["partials"] == []


def _mini(evidence, sources, category="benchmark"):
    return {
        "questions": [
            {
                "id": "T9",
                "category": category,
                "question": "q",
                "expected": "answer",
                "evidence": evidence,
            }
        ],
        "canonical_sources": sources,
    }


def _ev(span, doc="w.pdf", page=1, grade=2, idx=1):
    return {"id": f"T9.s{idx}", "doc": doc, "page": page, "grade": grade, "span": span}


RECON = {"w.pdf": {"type": "reconstructed_from_chunks"}}

W0 = "one two three four five six seven eight nine ten"
W1 = "six seven eight nine ten eleven twelve thirteen"
W2 = "ten eleven twelve thirteen fourteen fifteen"
W_RECORDS = [
    rb.ChunkRecord("w:0", "w.pdf", 1, W0),
    rb.ChunkRecord("w:1", "w.pdf", 1, W1),
    rb.ChunkRecord("w:2", "w.pdf", 1, W2),
]


def test_stitch_chunks_by_overlap():
    assert rb.stitch_chunks([W0, W1, W2]) == (
        "one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen"
    )
    with pytest.raises(ValueError):
        rb.stitch_chunks([W0, "no shared words here at all"])


def test_partial_overlap_reported_not_credited():
    data = _mini([_ev("nine ten eleven twelve")], RECON)
    out = rb.derive_credits(data, W_RECORDS, _no_pdf)
    assert out["span_chunks"]["T9.s1"] == ["w:1"]
    assert out["chunk_grades"]["T9"] == {"w:1": 2}
    partial = {p["chunk_id"]: p["overlap_fraction"] for p in out["partials"]}
    assert set(partial) == {"w:0", "w:2"}
    assert 0 < partial["w:0"] < partial["w:2"] < 1


def test_uncovered_span_is_hard_error():
    data = _mini([_ev("five six seven eight nine ten eleven twelve")], RECON)
    with pytest.raises(rb.DatasetError, match=r"T9\.s1: uncovered"):
        rb.derive_credits(data, W_RECORDS, _no_pdf)


def test_missing_span_is_hard_error():
    data = _mini([_ev("this text is nowhere on the page")], RECON)
    with pytest.raises(rb.DatasetError, match=r"T9\.s1: missing"):
        rb.derive_credits(data, W_RECORDS, _no_pdf)


def test_ambiguous_span_is_hard_error():
    records = [rb.ChunkRecord("w:0", "w.pdf", 1, "foo bar baz qux and foo bar baz qux")]
    data = _mini([_ev("foo bar baz qux")], RECON)
    with pytest.raises(rb.DatasetError, match=r"T9\.s1: ambiguous"):
        rb.derive_credits(data, records, _no_pdf)


def test_whole_word_boundaries_enforced():
    records = [rb.ChunkRecord("w:0", "w.pdf", 1, "concatenate dogs")]
    data = _mini([_ev("cat")], RECON)
    with pytest.raises(rb.DatasetError, match="missing"):
        rb.derive_credits(data, records, _no_pdf)


PDF_SOURCES = {"w.pdf": {"type": "pdf_reextraction", "path": "data/w.pdf"}}
PDF_RAW = "Cafe\u0301 au lait is a sample FACT about pdf extraction.\nSecond line here."


def test_pdf_reextraction_path_uses_injected_text():
    records = [rb.ChunkRecord("g:0", "w.pdf", 1, "Cafe\u0301 au lait is a sample FACT about pdf extraction.")]
    data = _mini([_ev("cafe au lait is a sample fact")], PDF_SOURCES)
    seen = []

    def fake_pdf(path, page):
        seen.append((path, page))
        return PDF_RAW

    out = rb.derive_credits(data, records, fake_pdf)
    assert out["span_chunks"]["T9.s1"] == ["g:0"]
    assert seen == [("data/w.pdf", 1)]


def test_pdf_text_unavailable_is_hard_error():
    data = _mini([_ev("anything")], PDF_SOURCES)

    def failing(path, page):
        raise KeyError(page)

    with pytest.raises(rb.DatasetError, match=r"T9\.s1: canonical page text unavailable \(KeyError\)"):
        rb.derive_credits(data, [], failing)


def test_unlocatable_chunk_is_hard_error():
    records = [rb.ChunkRecord("g:0", "w.pdf", 1, "totally different words")]
    data = _mini([_ev("alpha beta")], PDF_SOURCES)
    with pytest.raises(rb.DatasetError, match="g:0: chunk not locatable"):
        rb.derive_credits(data, records, lambda p, n: "alpha beta gamma delta")


def test_credit_errors_do_not_leak_span_text():
    data = _mini([_ev(S5)], RECON)
    with pytest.raises(rb.DatasetError) as info:
        rb.derive_credits(data, W_RECORDS, _no_pdf)
    assert S5 not in str(info.value)
    assert "jane" not in str(info.value)


# --------------------------------------------------------------------------
# Strict / lenient relevance, rank, MRR, recall, evidence recall
# --------------------------------------------------------------------------


def test_strict_and_lenient_relevant_sets(report):
    t1 = _q(report, "T1")["relevant_chunk_ids"]
    assert t1["strict"] == ["docA:0", "docA:1"]
    assert t1["lenient"] == ["docA:0", "docA:1", "docA:2"]
    t2 = _q(report, "T2")["relevant_chunk_ids"]
    assert t2["strict"] == t2["lenient"] == ["docP:0"]
    assert _q(report, "T3")["relevant_chunk_ids"] == {"strict": [], "lenient": []}


def test_first_relevant_rank_and_reciprocal_rank(report):
    t1 = _q(report, "T1")["diagnostic"]
    assert t1["strict"]["first_relevant_rank"] == 2
    assert t1["strict"]["reciprocal_rank"] == pytest.approx(0.5)
    assert t1["lenient"]["first_relevant_rank"] == 2
    t2 = _q(report, "T2")["diagnostic"]
    assert t2["strict"]["first_relevant_rank"] == 2


def test_no_relevant_in_ranking_gives_zero_rr():
    ctx = {
        "id": "X",
        "chunk_grades": {"c1": 2},
        "spans": [{"id": "X.s1", "grade": 2, "group": None, "chunk_ids": {"c1"}}],
    }
    res = rb.evaluate_ranking(ctx, [{"chunk_id": "x", "score": 0.1}, {"chunk_id": "y", "score": 0.0}], 2)
    s = res["strict"]
    assert s["first_relevant_rank"] is None
    assert s["reciprocal_rank"] == 0.0
    assert s["recall_at_k"] == 0.0
    assert s["irrelevant_in_top_k"] == 2
    assert s["evidence_recall_at_k"] == 0.0


def test_relevance_beyond_k_counts_for_rank_not_recall():
    ctx = {
        "id": "X",
        "chunk_grades": {"c1": 2, "c2": 1},
        "spans": [
            {"id": "X.s1", "grade": 2, "group": None, "chunk_ids": {"c1"}},
            {"id": "X.s2", "grade": 1, "group": None, "chunk_ids": {"c2"}},
        ],
    }
    ranking = [{"chunk_id": n, "score": 1.0 - i / 10} for i, n in enumerate(["c2", "c1", "z"])]
    res = rb.evaluate_ranking(ctx, ranking, 1)
    assert res["strict"]["first_relevant_rank"] == 2
    assert res["strict"]["reciprocal_rank"] == pytest.approx(0.5)
    assert res["strict"]["relevant_in_top_k"] == 0
    assert res["strict"]["recall_at_k"] == 0.0
    assert res["strict"]["evidence_recall_at_k"] == 0.0
    assert res["lenient"]["first_relevant_rank"] == 1
    assert res["lenient"]["recall_at_k"] == pytest.approx(0.5)
    assert res["lenient"]["evidence_recall_at_k"] == pytest.approx(0.5)
    assert res["lenient"]["irrelevant_in_top_k"] == 0


def test_recall_at_k_values(report):
    t1 = _q(report, "T1")["diagnostic"]
    assert t1["strict"]["recall_at_k"] == pytest.approx(1 / 2)
    assert t1["lenient"]["recall_at_k"] == pytest.approx(1 / 3)
    assert t1["strict"]["irrelevant_in_top_k"] == 1
    t2 = _q(report, "T2")["diagnostic"]
    assert t2["strict"]["recall_at_k"] == pytest.approx(1.0)


def test_evidence_recall_is_span_based_not_chunk_based(report):
    t1 = _q(report, "T1")["diagnostic"]
    assert t1["strict"]["evidence_spans_total"] == 2
    assert t1["strict"]["evidence_spans_represented"] == 1
    assert t1["strict"]["evidence_recall_at_k"] == pytest.approx(0.5)
    assert t1["lenient"]["evidence_spans_total"] == 4
    assert t1["lenient"]["evidence_spans_represented"] == 2
    assert t1["lenient"]["evidence_recall_at_k"] == pytest.approx(0.5)


def test_group_recall_and_coverage(report):
    t1 = _q(report, "T1")["diagnostic"]
    assert t1["group_recall"]["g_a"] == {"total": 1, "represented": 0, "recall": 0.0}
    assert t1["group_recall"]["g_b"] == {"total": 1, "represented": 1, "recall": 1.0}
    assert t1["group_coverage"] == pytest.approx(0.5)
    assert _q(report, "T2")["diagnostic"]["group_recall"] == {}
    assert _q(report, "T2")["diagnostic"]["group_coverage"] is None


def test_aggregates_for_both_views_and_modes(report):
    for view in ("application", "diagnostic"):
        strict = report["aggregates"][view]["strict"]["overall"]
        lenient = report["aggregates"][view]["lenient"]["overall"]
        assert strict["questions"] == 3
        assert strict["questions_with_relevant_chunks"] == 2
        assert strict["mrr"] == pytest.approx(0.5)
        assert strict["mean_recall_at_k"] == pytest.approx(0.75)
        assert strict["mean_evidence_recall_at_k"] == pytest.approx(0.75)
        assert strict["mean_irrelevant_in_top_k"] == pytest.approx(1.0)
        assert strict["total_irrelevant_in_top_k"] == 2
        assert lenient["mrr"] == pytest.approx(0.5)
        assert lenient["mean_recall_at_k"] == pytest.approx((1 / 3 + 1) / 2)
        assert lenient["mean_evidence_recall_at_k"] == pytest.approx(0.75)
    by_cat = report["aggregates"]["diagnostic"]["strict"]["by_category"]
    assert set(by_cat) == {"benchmark", "out-of-corpus", "personal-fact"}
    assert by_cat["benchmark"]["mrr"] == pytest.approx(0.5)


def test_out_of_corpus_handling(report):
    t3 = _q(report, "T3")
    for view in ("application", "diagnostic"):
        for mode in ("strict", "lenient"):
            m = t3[view][mode]
            assert m["total_relevant_chunks"] == 0
            assert m["reciprocal_rank"] is None
            assert m["recall_at_k"] is None
            assert m["evidence_recall_at_k"] is None
            assert m["irrelevant_in_top_k"] == 2
        assert t3[view]["top1_score"] == pytest.approx(0.31)
    ooc = report["aggregates"]["diagnostic"]["strict"]["overall"]["out_of_corpus"]
    assert ooc["questions"] == 1
    assert ooc["total_irrelevant_in_top_k"] == 2
    assert ooc["top1_score"] == {"min": 0.31, "mean": 0.31, "max": 0.31}
    # out-of-corpus never contributes to answerable aggregates
    assert report["aggregates"]["diagnostic"]["strict"]["overall"]["questions_with_relevant_chunks"] == 2
    assert any("not calibrated" in n.lower() or "NOT calibrated" in n for n in report["notes"])


# --------------------------------------------------------------------------
# Ordering, scores, application vs diagnostic
# --------------------------------------------------------------------------


def test_diagnostic_ranking_order_and_scores_preserved(report):
    for qid, text in (("T1", Q_TEXT["T1"]), ("T2", Q_TEXT["T2"]), ("T3", Q_TEXT["T3"])):
        ranking = _q(report, qid)["diagnostic"]["ranking"]
        assert [(e["chunk_id"], e["score"]) for e in ranking] == RANKINGS[text]
        assert [e["rank"] for e in ranking] == [1, 2, 3, 4]


def test_application_view_is_the_retrieve_output(report):
    for qid, text in (("T1", Q_TEXT["T1"]), ("T2", Q_TEXT["T2"])):
        app = _q(report, qid)["application"]["ranking"]
        assert [(e["chunk_id"], e["score"]) for e in app] == RANKINGS[text][:TOP_K]
        assert _q(report, qid)["application_matches_diagnostic"] is True


def test_ties_keep_input_order_and_no_resort():
    ctx = {"id": "X", "chunk_grades": {}, "spans": []}
    ranking = [{"chunk_id": n, "score": 0.5} for n in ["c", "a", "b"]]
    res = rb.evaluate_ranking(ctx, ranking, 3)
    assert [e["chunk_id"] for e in res["ranking"]] == ["c", "a", "b"]
    low_first = [{"chunk_id": "p", "score": 0.1}, {"chunk_id": "q", "score": 0.9}]
    res = rb.evaluate_ranking(ctx, low_first, 2)
    assert [e["score"] for e in res["ranking"]] == [0.1, 0.9]


def test_scores_are_not_rounded(dataset, credits):
    exact = 0.123456789012345

    def full(text):
        order = RANKINGS[text]
        return [_rc(order[0][0], exact)] + [_rc(c, s) for c, s in order[1:]]

    rep = rb.run_evaluation(
        dataset, _collection(), credits, full, full, top_k=TOP_K, min_relevance_score=None,
        embedding_provider="p", embedding_model="m", started_at=datetime(2026, 1, 1),
    )
    assert _q(rep, "T1")["diagnostic"]["ranking"][0]["score"] == exact
    assert json.loads(json.dumps(rep))["questions"][0]["diagnostic"]["ranking"][0]["score"] == exact


def test_incomplete_diagnostic_ranking_is_an_error(dataset, credits):
    def short(text):
        return [_rc(c, s) for c, s in RANKINGS[text][:3]]

    with pytest.raises(rb.EvaluationError):
        rb.run_evaluation(
            dataset, _collection(), credits, _retrieve, short, top_k=TOP_K,
            min_relevance_score=None, embedding_provider="p", embedding_model="m",
            started_at=datetime(2026, 1, 1),
        )


def test_application_mismatch_is_flagged(dataset, credits):
    def odd_retrieve(text):
        return [_rc(c, s) for c, s in list(reversed(RANKINGS[text]))[:TOP_K]]

    rep = rb.run_evaluation(
        dataset, _collection(), credits, odd_retrieve, _full, top_k=TOP_K,
        min_relevance_score=None, embedding_provider="p", embedding_model="m",
        started_at=datetime(2026, 1, 1),
    )
    assert _q(rep, "T1")["application_matches_diagnostic"] is False


def test_unmapped_retrieved_chunk_is_an_error():
    resolve = rb.build_chunk_resolver(RECORDS)
    stray = SimpleNamespace(
        chunk=SimpleNamespace(document_name="x.pdf", page_number=1, chunk_text="nothing"), score=0.1
    )
    with pytest.raises(rb.EvaluationError):
        resolve(stray)
    assert resolve(_rc("docA:1", 0.1)) == "docA:1"


def test_ambiguous_identical_chunks_are_an_error():
    twins = [rb.ChunkRecord("t:0", "d.pdf", 1, "same"), rb.ChunkRecord("t:1", "d.pdf", 1, "same")]
    resolve = rb.build_chunk_resolver(twins)
    obj = SimpleNamespace(chunk=SimpleNamespace(document_name="d.pdf", page_number=1, chunk_text="same"), score=0)
    with pytest.raises(rb.EvaluationError):
        resolve(obj)


# --------------------------------------------------------------------------
# Report content and privacy
# --------------------------------------------------------------------------


def test_report_header_fields(report):
    assert report["collection"] == {
        "name": "documents_cosine",
        "metric": "cosine",
        "metric_source": "test",
        "record_count": 4,
    }
    assert report["embedding"] == {"provider": "fake-provider", "model": "fake-model"}
    assert report["retrieval"] == {"top_k": TOP_K, "min_relevance_score": None}
    assert report["timestamp"] == "2026-01-02T03:04:05"
    assert report["dataset"]["questions"] == 3
    assert report["dataset"]["spans"] == 5


def test_reports_exclude_private_and_text_content(report):
    as_json = json.dumps(report)
    as_md = rb.render_markdown(report)
    forbidden = [S1, S2, S3, S4, S5, CHUNK_A, CHUNK_B, PUB_DOC, PRIV_DOC, "jane", "SENTINEL_QUESTION"]
    forbidden += list(Q_TEXT.values())
    for text in (as_json, as_md):
        for item in forbidden:
            assert item not in text
    # IDs and aggregates are present
    assert "T2" in as_md and "docP:0" in as_json
    assert "Retrieval baseline report" in as_md


def test_written_files_are_exclusive_and_private(report, tmp_path):
    out = tmp_path / "results"
    json_path, md_path = rb.write_reports(report, out, "20260102_030405")
    assert json_path.name == "retrieval_baseline_20260102_030405.json"
    assert md_path.name == "retrieval_baseline_20260102_030405.md"
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["dataset"]["questions"] == 3
    text = json_path.read_text(encoding="utf-8") + md_path.read_text(encoding="utf-8")
    for item in (S5, PRIV_DOC, "jane", "SENTINEL_QUESTION"):
        assert item not in text
    with pytest.raises(FileExistsError):
        rb.write_reports(report, out, "20260102_030405")


# --------------------------------------------------------------------------
# Collection access (fake client; read-only)
# --------------------------------------------------------------------------


class _FakeCollection:
    def __init__(self, space="cosine", records=RECORDS):
        self.configuration_json = {"hnsw": {"space": space}}
        self.metadata = None
        self._records = records

    def get(self, include=None):
        return {
            "ids": [r.chunk_id for r in self._records],
            "metadatas": [
                {"document_name": r.document_name, "page_number": r.page_number, "chunk_text": r.text}
                for r in self._records
            ],
        }


class _FakeClient:
    def __init__(self, collections):
        self._collections = collections
        self.requested = []

    def get_collection(self, name):
        self.requested.append(name)
        if name not in self._collections:
            raise ValueError("missing")
        return self._collections[name]


def test_read_collection_info_reads_metric_and_records(tmp_path):
    client = _FakeClient({"documents_cosine": _FakeCollection()})
    info = rb.read_collection_info(tmp_path, "documents_cosine", client_factory=lambda p: client)
    assert info.metric == "cosine"
    assert info.metric_source == "configuration_json.hnsw.space"
    assert info.count == 4
    assert [r.chunk_id for r in info.records] == [r.chunk_id for r in RECORDS]
    assert client.requested == ["documents_cosine"]


def test_read_collection_info_rejects_non_cosine(tmp_path):
    client = _FakeClient({"c": _FakeCollection(space="l2")})
    with pytest.raises(rb.CollectionError, match="expected 'cosine'"):
        rb.read_collection_info(tmp_path, "c", client_factory=lambda p: client)


def test_read_collection_info_missing_collection(tmp_path):
    client = _FakeClient({})
    with pytest.raises(rb.CollectionError, match="not found or unreadable"):
        rb.read_collection_info(tmp_path, "typo", client_factory=lambda p: client)


def test_read_collection_info_missing_persist_path_creates_nothing(tmp_path):
    target = tmp_path / "does_not_exist"
    with pytest.raises(rb.CollectionError, match="persist path does not exist"):
        rb.read_collection_info(target, "c", client_factory=lambda p: _FakeClient({}))
    assert not target.exists()


def test_read_collection_info_empty_collection(tmp_path):
    client = _FakeClient({"c": _FakeCollection(records=[])})
    with pytest.raises(rb.CollectionError, match="empty"):
        rb.read_collection_info(tmp_path, "c", client_factory=lambda p: client)


# --------------------------------------------------------------------------
# Single-embedding wrapper and CLI defaults
# --------------------------------------------------------------------------


class _InnerProvider:
    provider_name = "fake"
    model_name = "fake-model"
    dimension = 3

    def __init__(self):
        self.calls = 0

    def embed_texts(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        self.calls += 1
        return [float(len(text)), 1.0, 2.0]


def test_caching_provider_embeds_each_query_once():
    inner = _InnerProvider()
    cached = rb.make_caching_provider(inner)
    first = cached.embed_query("question")
    second = cached.embed_query("question")
    assert first == second == [8.0, 1.0, 2.0]
    assert inner.calls == 1
    assert cached.inner_calls == 1
    first.append(99.0)  # caller mutation must not corrupt the cache
    assert cached.embed_query("question") == [8.0, 1.0, 2.0]
    cached.embed_query("other")
    assert inner.calls == 2
    assert (cached.provider_name, cached.model_name, cached.dimension) == ("fake", "fake-model", 3)
    assert cached.embed_texts(["a", "b"]) == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_cli_defaults():
    args = rb.parse_args([])
    assert args.collection == "documents_cosine"
    assert args.public_only is False
    assert args.online is False
    assert args.persist_path is None
    args = rb.parse_args(["--collection", "other", "--public-only", "--online"])
    assert args.collection == "other"
    assert args.public_only is True
    assert args.online is True


# --------------------------------------------------------------------------
# Span position, chunk-boundary credit, ambiguous chunks, Chroma lifecycle
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "span, expected_index",
    [("abc", 0), ("def", 4), ("ghi", 8), ("def ghi", 4), ("abc def ghi", 0)],
)
def test_word_matches_returns_unpadded_zero_based_index(span, expected_index):
    text = "abc def ghi"
    count, index = rb._word_matches(text, span)
    assert (count, index) == (1, expected_index)
    assert text[index : index + len(span)] == span


def test_word_matches_adjacent_to_punctuation():
    text = rb.normalize_n2("Hello, world! (foo-bar) end.")
    span = rb.normalize_n2("foo-bar")
    count, index = rb._word_matches(text, span)
    assert count == 1
    assert text[index : index + len(span)] == span == "foo bar"
    count, index = rb._word_matches(text, rb.normalize_n2("Hello,"))
    assert (count, index) == (1, 0)
    count, index = rb._word_matches(text, rb.normalize_n2("end."))
    assert count == 1 and text[index:] == "end"


def test_word_matches_semantics_unchanged():
    assert rb._word_matches("concatenate dogs", "cat") == (0, -1)
    assert rb._word_matches("a cat sat on a cat", "cat") == (2, 2)
    assert rb._word_matches("the cats", "cat") == (0, -1)
    assert rb._word_matches("abc", "abc") == (1, 0)


def test_span_at_chunk_start_boundary_credits_wholly_containing_chunks_only():
    # "ten eleven" starts exactly where w:2 starts; w:0 ends right after "ten".
    data = _mini([_ev("ten eleven")], RECON)
    out = rb.derive_credits(data, W_RECORDS, _no_pdf)
    assert out["span_chunks"]["T9.s1"] == ["w:1", "w:2"]
    assert {p["chunk_id"] for p in out["partials"]} == {"w:0"}
    assert out["chunk_grades"]["T9"] == {"w:1": 2, "w:2": 2}


def test_span_at_chunk_end_boundary_credits_wholly_containing_chunks_only():
    # "nine ten" ends exactly where w:0 ends; w:2 starts at "ten".
    data = _mini([_ev("nine ten")], RECON)
    out = rb.derive_credits(data, W_RECORDS, _no_pdf)
    assert out["span_chunks"]["T9.s1"] == ["w:0", "w:1"]
    assert {p["chunk_id"] for p in out["partials"]} == {"w:2"}


def test_span_at_other_chunk_start_is_credited_to_both_overlapping_chunks():
    # "six seven" is the first words of w:1 and lies inside w:0.
    data = _mini([_ev("six seven")], RECON)
    out = rb.derive_credits(data, W_RECORDS, _no_pdf)
    assert out["span_chunks"]["T9.s1"] == ["w:0", "w:1"]
    assert out["partials"] == []


def test_span_at_start_and_end_of_page_text():
    data = _mini([_ev("one two", idx=1), _ev("fourteen fifteen", idx=2)], RECON)
    out = rb.derive_credits(data, W_RECORDS, _no_pdf)
    assert out["span_chunks"]["T9.s1"] == ["w:0"]
    assert out["span_chunks"]["T9.s2"] == ["w:2"]


def test_repeated_chunk_text_is_reported_as_ambiguous_not_credited():
    pdf_text = "repeat this block of words repeat this block of words end"
    records = [rb.ChunkRecord("g:0", "w.pdf", 1, "repeat this block of words")]
    data = _mini([_ev("block of words repeat")], PDF_SOURCES)
    with pytest.raises(rb.DatasetError) as info:
        rb.derive_credits(data, records, lambda p, n: pdf_text)
    message = str(info.value)
    assert "g:0: chunk location is ambiguous" in message
    assert "T9.s1: uncovered" in message  # the ambiguous chunk earned no credit
    assert "repeat this block" not in message  # privacy: no text in the error


def test_real_chroma_tmp_collection_shared_client_lifecycle(tmp_path):
    # Temporary Chroma directory only. Never the real database.
    import chromadb

    from src.vectorstore.chroma_store import VectorStore

    persist = tmp_path / "chroma"
    persist.mkdir()
    client = chromadb.PersistentClient(path=str(persist))
    col = client.get_or_create_collection(
        name="tmp_cosine", embedding_function=None, metadata={"hnsw:space": "cosine"}
    )
    col.add(
        ids=[r.chunk_id for r in RECORDS],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
        metadatas=[
            {"document_name": r.document_name, "page_number": r.page_number, "chunk_text": r.text}
            for r in RECORDS
        ],
    )
    info = rb.read_collection_info(persist, "tmp_cosine")
    assert info.metric == "cosine"
    assert info.metric_source in ("configuration_json.hnsw.space", "collection.metadata.hnsw:space")
    assert sorted(r.chunk_id for r in info.records) == sorted(r.chunk_id for r in RECORDS)

    # Second client on the same path (as main() does via VectorStore) must work.
    store = VectorStore(persist_path=str(persist), collection_name="tmp_cosine")
    assert store.count() == 4
    again = rb.read_collection_info(persist, "tmp_cosine")
    assert again.count == 4

    # A mistyped name is an error and must not create a collection.
    with pytest.raises(rb.CollectionError):
        rb.read_collection_info(persist, "typo")
    assert "typo" not in [getattr(c, "name", c) for c in client.list_collections()]
