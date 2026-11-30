"""Tests that PRIVATE question IDs never appear in exception messages or console
output of eval/retrieval_baseline.py, eval/dataset_splits.py and
eval/dataset_report.py. Synthetic data in tmp_path only: no Chroma, no model,
no network, no real dataset files."""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *rel.split("/")))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rb = _load("eval_rb_private_redaction_tests", "eval/retrieval_baseline.py")
ds = _load("eval_ds_private_redaction_tests", "eval/dataset_splits.py")
ds._RB = rb  # share one copy so exception classes match

DOC = "d.pdf"
SRC = {DOC: {"type": "reconstructed_from_chunks"}}
SECRET = "SECRET PRIVATE TEXT"
PRIVATE_IDS = ("PX7", "PX8", "PX9")


def _words(tag):
    return " ".join(f"w{tag}{c}" for c in "abcdef")


def _q(qid, split, text, grade=2, **extra):
    q = {
        "id": qid, "category": "benchmark", "question": text, "split": split,
        "expected": "answer", "type": "direct", "expected_answer": "an answer",
        "evidence": [
            {"id": f"{qid}.s1", "doc": DOC, "page": 1, "grade": grade, "span": _words(qid), "rationale": "r"}
        ],
    }
    q.update(extra)
    return q


def _write(tmp_path, name, questions):
    data = {"version": 5, "corpus_version": "c1", "canonical_sources": SRC, "questions": questions}
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _assert_clean(text):
    for pid in PRIVATE_IDS:
        assert pid not in text
    assert "SECRET" not in text


def _private_leak_files(tmp_path):
    pub = _write(tmp_path, "pub.json", [_q("N1", "development", "public question")])
    priv = _write(tmp_path, "priv.json", [
        _q("PX7", "development", SECRET, fact_cluster="shared"),
        _q("PX8", "validation", SECRET, fact_cluster="shared"),
    ])
    return pub, priv


def _clusters(dataset):
    return ds.compute_fact_clusters(dataset)


# 1 ---------------------------------------------------------------------


def test_redact_private_ids_unit():
    ids = {"PX7", "PX8"}
    assert rb.redact_private_ids("PX7: invalid grade", ids) == "[private]: invalid grade"
    assert rb.redact_private_ids("PX7.s2: missing", ids) == "[private]: missing"
    assert rb.redact_private_ids("spans (PX7, PX8)", ids) == "spans ([2 private])"
    assert rb.redact_private_ids("spans (N1, PX7)", ids) == "spans (N1, [private])"
    assert rb.redact_private_ids("PX70: bad", {"PX7"}) == "PX70: bad"
    assert rb.redact_private_ids("XPX7 and PX7-b", {"PX7"}) == "XPX7 and PX7-b"
    text = "PX7: bad; PX8"
    assert rb.redact_private_ids(text, set()) == text
    assert rb.private_ids_of({"questions": []}) == set()
    assert rb.private_ids_from_file("does-not-exist.json") == set()


# 2 ---------------------------------------------------------------------


def test_private_cross_split_leakage_is_detected_and_redacted(tmp_path):
    pub, priv = _private_leak_files(tmp_path)
    dataset = rb.load_dataset(pub, priv)
    with pytest.raises(ds.SplitError) as info:
        ds.validate_splits(dataset, _clusters(dataset))
    message = str(info.value)
    assert "leakage" in message
    assert "[2 private]" in message
    _assert_clean(message)


# 3 ---------------------------------------------------------------------


def test_mixed_public_private_cluster_is_privacy_error_without_private_id(tmp_path):
    pub = _write(tmp_path, "pub.json", [_q("ML-09", "development", "public question", fact_cluster="shared")])
    priv = _write(tmp_path, "priv.json", [_q("PX7", "development", SECRET, fact_cluster="shared")])
    dataset = rb.load_dataset(pub, priv)
    with pytest.raises(ds.SplitError) as info:
        ds.validate_splits(dataset, _clusters(dataset))
    message = str(info.value)
    assert "privacy" in message
    assert "ML-09" in message
    _assert_clean(message)


# 4 ---------------------------------------------------------------------


def test_conflicting_split_for_private_question_is_redacted(tmp_path):
    pub = _write(tmp_path, "pub.json", [_q("N1", "development", "public question")])
    priv = _write(tmp_path, "priv.json", [_q("PX7", "validation", SECRET)])
    dataset = rb.load_dataset(pub, priv)
    manifest = {"questions": {"PX7": {"split": "holdout"}}}
    with pytest.raises(ds.SplitError) as info:
        ds.validate_splits(dataset, _clusters(dataset), manifest)
    message = str(info.value)
    assert "conflicting split" in message
    assert "[private]" in message
    _assert_clean(message)


# 5 ---------------------------------------------------------------------


def test_splits_cli_output_has_no_private_ids(tmp_path, capsys):
    pub, priv = _private_leak_files(tmp_path)
    code = ds.main(["validate", "--public", str(pub), "--private", str(priv)])
    captured = capsys.readouterr()
    assert code == 2
    _assert_clean(captured.out + captured.err)
    assert "leakage" in captured.err


# 6 ---------------------------------------------------------------------


def test_load_dataset_schema_error_on_private_question_is_redacted(tmp_path):
    pub = _write(tmp_path, "pub.json", [_q("N1", "development", "public question")])
    priv = _write(tmp_path, "priv.json", [_q("PX7", "validation", SECRET, grade=3)])
    with pytest.raises(rb.DatasetError) as info:
        rb.load_dataset(pub, priv)
    message = str(info.value)
    assert message.startswith("1 dataset problem(s)")
    assert "[private]: invalid grade" in message
    _assert_clean(message)
    assert "PX7.s1" not in message


# 7 ---------------------------------------------------------------------


def test_select_split_missing_split_message_hides_private_id():
    dataset = {
        "questions": [{"id": "PX7", "category": "benchmark", "evidence": []}],
        "canonical_sources": SRC,
        "files": [],
        "question_files": {"PX7": "private"},
        "question_versions": {"PX7": 5},
    }
    with pytest.raises(rb.DatasetError) as info:
        rb.select_split(dataset, "development")
    message = str(info.value)
    assert "1 question(s) have no split" in message
    assert "[private]" in message
    assert "PX7" not in message


# 8 ---------------------------------------------------------------------


@pytest.mark.parametrize("first,second", [("private", "public"), ("public", "private")])
def test_duplicate_question_across_manifests_with_private_part(tmp_path, first, second):
    paths = []
    for i, part in enumerate((first, second)):
        path = tmp_path / f"m{i}.json"
        path.write_text(json.dumps({
            "manifest_version": ds.MANIFEST_VERSION, "salt": "s", "part": part,
            "questions": {"PX7": {"split": "validation"}}, "clusters": [],
        }), encoding="utf-8")
        paths.append(path)
    with pytest.raises(ds.SplitError) as info:
        ds.load_manifests(paths)
    message = str(info.value)
    assert "a private question is listed in more than one manifest" in message
    assert "PX7" not in message


# 9 ---------------------------------------------------------------------


def test_baseline_main_with_invalid_private_dataset_hides_ids(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    pub = _write(tmp_path, "pub.json", [_q("N1", "development", "public question")])
    priv = _write(tmp_path, "priv.json", [_q("PX7", "development", SECRET, grade=3)])
    persist = tmp_path / "nochroma"
    code = rb.main([
        "--public", str(pub), "--private", str(priv), "--split", "development",
        "--persist-path", str(persist), "--output-dir", str(tmp_path / "out"),
    ])
    captured = capsys.readouterr()
    assert code == 2
    _assert_clean(captured.out + captured.err)
    assert "dataset problem(s)" in captured.err
    assert not persist.exists()


# 10 --------------------------------------------------------------------


def test_public_only_leakage_still_names_public_ids(tmp_path):
    pub = _write(tmp_path, "pub.json", [
        _q("N1", "development", "public question", fact_cluster="shared"),
        _q("N2", "validation", "public question", fact_cluster="shared"),
    ])
    dataset = rb.load_dataset(pub)
    with pytest.raises(ds.SplitError) as info:
        ds.validate_splits(dataset, _clusters(dataset))
    message = str(info.value)
    assert "leakage: cluster fc-" in message
    assert "spans development, validation (N1, N2)" in message
