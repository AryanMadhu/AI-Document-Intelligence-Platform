"""Tests for Phase 4D holdout-access safeguards: split selection in
eval/retrieval_baseline.py and private-ID-free console output in
eval/dataset_splits.py. Synthetic data in tmp_path only: no Chroma, no model,
no network, no real dataset files."""

from __future__ import annotations

import copy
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


rb = _load("eval_rb_split_access_tests", "eval/retrieval_baseline.py")
ds = _load("eval_ds_split_access_tests", "eval/dataset_splits.py")
ds._RB = rb  # share one copy so exception classes match

DOC = "d.pdf"
SRC = {DOC: {"type": "reconstructed_from_chunks"}}
SHARED = "shared fact words one two three"


def _words(tag):
    return " ".join(f"w{tag}{c}" for c in "abcdef")


def _v5q(qid, split, category="benchmark", spans=None):
    """A valid version-5 question carrying question text 'SECRET Q <id>'."""
    q = {
        "id": qid, "category": category, "question": f"SECRET Q {qid}", "split": split,
        "expected": "refuse" if category == "out-of-corpus" else "answer",
    }
    if category == "out-of-corpus":
        q.update({"type": "general", "ooc_reason": "absent", "evidence": []})
    else:
        spans = spans or [(_words(qid), 2)]
        q.update({
            "type": "direct", "expected_answer": "answer",
            "evidence": [
                {"id": f"{qid}.s{i + 1}", "doc": DOC, "page": 1, "grade": g, "span": s, "rationale": "r"}
                for i, (s, g) in enumerate(spans)
            ],
        })
    return q


def _v4q(qid, category="benchmark"):
    return {
        "id": qid, "category": category, "question": f"SECRET Q {qid}",
        "expected": "refuse" if category == "out-of-corpus" else "answer",
        "evidence": [] if category == "out-of-corpus" else
        [{"id": f"{qid}.s1", "doc": DOC, "page": 1, "grade": 2, "span": _words(qid)}],
    }


def _write(tmp_path, name, questions, version=5):
    data = {"version": version, "canonical_sources": SRC, "questions": questions}
    if version == 5:
        data["corpus_version"] = "c1"
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _three_splits():
    return [
        _v5q("A1", "development"), _v5q("A2", "development"),
        _v5q("A3", "validation"),
        _v5q("A4", "holdout"), _v5q("A5", "holdout"), _v5q("A6", "holdout"),
    ]


@pytest.fixture
def dataset(tmp_path):
    return rb.load_dataset(_write(tmp_path, "pub.json", _three_splits()))


def _ids(data):
    return {q["id"] for q in data["questions"]}


# --------------------------------------------------------------------------
# CLI arguments
# --------------------------------------------------------------------------


def test_parse_args_defaults_and_validation():
    args = rb.parse_args([])
    assert args.split == "development" and args.allow_holdout is False
    assert rb.parse_args(["--split", "validation"]).split == "validation"
    assert rb.parse_args(["--split", "holdout", "--allow-holdout"]).allow_holdout is True


def test_invalid_split_name(dataset):
    with pytest.raises(SystemExit):
        rb.parse_args(["--split", "test"])
    with pytest.raises(rb.DatasetError, match="invalid split name"):
        rb.select_split(dataset, "test")


# --------------------------------------------------------------------------
# select_split
# --------------------------------------------------------------------------


def test_development_and_validation_never_contain_holdout(dataset):
    dev = rb.select_split(dataset, "development")
    val = rb.select_split(dataset, "validation")
    assert _ids(dev) == {"A1", "A2"}
    assert _ids(val) == {"A3"}
    assert not (_ids(dev) | _ids(val)) & {"A4", "A5", "A6"}
    assert set(dev["question_files"]) == _ids(dev) and set(dev["question_versions"]) == _ids(dev)


def test_holdout_requires_explicit_allow(dataset):
    with pytest.raises(rb.DatasetError, match="holdout access is refused"):
        rb.select_split(dataset, "holdout")
    out = rb.select_split(dataset, "holdout", allow_holdout=True)
    assert _ids(out) == {"A4", "A5", "A6"}
    assert out["split_selection"]["holdout_access"] is True


def test_allow_holdout_with_other_split_is_an_error(dataset):
    with pytest.raises(rb.DatasetError, match="only valid with --split holdout"):
        rb.select_split(dataset, "development", allow_holdout=True)


def test_select_split_does_not_mutate_input(dataset):
    before = copy.deepcopy(dataset)
    out = rb.select_split(dataset, "validation")
    assert dataset == before
    assert len(dataset["questions"]) == 6
    assert "split_selection" not in dataset
    assert out is not dataset and out["canonical_sources"] == dataset["canonical_sources"]
    assert out["files"] == dataset["files"]


def test_split_selection_counts(dataset):
    sel = rb.select_split(dataset, "development")["split_selection"]
    assert sel["split"] == "development" and sel["holdout_access"] is False
    assert sel["questions_selected"] == 2 and sel["questions_total"] == 6
    assert sel["excluded_by_split"] == {"validation": 1, "holdout": 3}
    assert "not blind" in sel["note"]
    sel = rb.select_split(dataset, "holdout", True)["split_selection"]
    assert sel["excluded_by_split"] == {"development": 2, "validation": 1}


def test_version4_defaults_to_development(tmp_path):
    data = rb.load_dataset(_write(tmp_path, "v4.json", [_v4q("A1"), _v4q("O1", "out-of-corpus")], version=4))
    assert rb.question_split(data["questions"][0], 4) == "development"
    assert rb.question_split(data["questions"][0], 5) is None
    assert _ids(rb.select_split(data, "development")) == {"A1", "O1"}
    with pytest.raises(rb.DatasetError, match="no questions in the selected split"):
        rb.select_split(data, "validation")


def test_empty_selection_is_an_error(tmp_path):
    data = rb.load_dataset(_write(tmp_path, "pub.json", [_v5q("A1", "development")]))
    with pytest.raises(rb.DatasetError, match="no questions in the selected split"):
        rb.select_split(data, "validation")


def test_question_without_split_is_reported_by_id(dataset):
    broken = copy.deepcopy(dataset)
    del broken["questions"][0]["split"]
    broken["question_versions"]["A1"] = 5
    with pytest.raises(rb.DatasetError, match=r"1 question\(s\) have no split: A1"):
        rb.select_split(broken, "development")


def test_public_private_selection_and_no_text_in_errors(tmp_path):
    pub = _write(tmp_path, "pub.json", [_v5q("A1", "development"), _v5q("A2", "validation")])
    priv = _write(tmp_path, "priv.json", [_v5q("P1", "development"), _v5q("P2", "holdout")])
    data = rb.load_dataset(pub, priv)
    dev = rb.select_split(data, "development")
    assert _ids(dev) == {"A1", "P1"} and "P2" not in dev["question_files"]
    messages = []
    for call in (
        lambda: rb.select_split(data, "holdout"),
        lambda: rb.select_split(data, "development", True),
        lambda: rb.select_split(data, "bogus"),
        lambda: rb.select_split(rb.load_dataset(pub), "holdout", True),
    ):
        try:
            call()
        except rb.DatasetError as exc:
            messages.append(str(exc))
    assert len(messages) == 4  # the last one fails because the public file has no holdout question
    assert all("SECRET" not in m for m in messages)


# --------------------------------------------------------------------------
# Report rendering
# --------------------------------------------------------------------------

P1 = "one two three four five six"
RECORDS = [rb.ChunkRecord("d:0", DOC, 1, P1)]


def _report(tmp_path):
    q = _v5q("B1", "validation", spans=[("one two three", 2)])
    data = rb.load_dataset(_write(tmp_path, "pub.json", [q]))
    credits = rb.derive_credits(data, RECORDS, lambda p, n: "")
    info = rb.CollectionInfo(name="c", metric="cosine", metric_source="t", records=list(RECORDS))
    result = SimpleNamespace(
        chunk=SimpleNamespace(document_name=DOC, page_number=1, chunk_text=P1), score=0.9
    )
    return rb.run_evaluation(
        data, info, credits, lambda text: [result], lambda text: [result],
        top_k=1, min_relevance_score=None, embedding_provider="p", embedding_model="m",
        started_at=datetime(2026, 1, 1),
    )


def test_render_markdown_split_line(tmp_path):
    report = _report(tmp_path)
    assert "- Split:" not in rb.render_markdown(report)
    report["split_selection"] = {
        "split": "validation", "holdout_access": False, "questions_selected": 1,
        "questions_total": 4, "excluded_by_split": {}, "note": "NOTE TEXT",
    }
    md = rb.render_markdown(report)
    assert "- Split: validation (1 of 4 questions; holdout access: no)" in md
    assert "- Note: NOTE TEXT" not in md
    report["split_selection"].update(split="holdout", holdout_access=True)
    md = rb.render_markdown(report)
    assert "holdout access: yes)" in md and "- Note: NOTE TEXT" in md


# --------------------------------------------------------------------------
# main() refuses holdout before touching Chroma
# --------------------------------------------------------------------------


def test_main_refuses_holdout_before_chroma(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    pub = _write(tmp_path, "pub.json", _three_splits())
    nochroma = tmp_path / "nochroma"
    code = rb.main(["--public", str(pub), "--public-only", "--split", "holdout",
                    "--persist-path", str(nochroma)])
    assert code == 2
    err = capsys.readouterr().err
    assert "holdout access is refused" in err and "SECRET" not in err
    assert not nochroma.exists()


# --------------------------------------------------------------------------
# dataset_splits console privacy
# --------------------------------------------------------------------------


def test_print_summary_does_not_name_private_ids(tmp_path, capsys):
    pub = _write(tmp_path, "pub.json", [_v5q("N1", "validation")])
    priv = _write(tmp_path, "priv.json", [
        _v5q("P98", "validation", "personal-fact", spans=[(SHARED, 2)]),
        _v5q("P99", "validation", "personal-fact", spans=[(SHARED + " more", 2)]),
    ])
    assert ds.main(["validate", "--public", str(pub), "--private", str(priv)]) == 0
    out = capsys.readouterr().out
    assert "P98" not in out and "P99" not in out
    assert "(private): 2 private questions" in out
    assert "private questions" in out
