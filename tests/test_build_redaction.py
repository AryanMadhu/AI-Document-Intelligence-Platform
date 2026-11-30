"""Private IDs must not appear in build_relevance_v5 errors or console output.
Synthetic data only: no Chroma database, no model, no real dataset content."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "eval_build_v5_redaction_tests", os.path.join(_ROOT, "eval", "build_relevance_v5.py")
)
bv = importlib.util.module_from_spec(_spec)
sys.modules["eval_build_v5_redaction_tests"] = bv
_spec.loader.exec_module(bv)
rb = bv._rb()
ds = bv._ds()

PUB_DOC = "pub.pdf"
PRIV_DOC = "secret_person.pdf"
PUB_TEXT = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon"
PRIV_TEXT = "jane example works at acme corp since 2020 and studied at sample university with honours in physics"
RECORDS = [rb.ChunkRecord("pubdoc:0", PUB_DOC, 1, PUB_TEXT), rb.ChunkRecord("privdoc:0", PRIV_DOC, 1, PRIV_TEXT)]
SECRET = "SECRET BUILD TEXT"
TARGETS = {
    "benchmark": {"development": 1, "validation": 1},
    "personal-fact": {"development": 1, "holdout": 1},
    "out-of-corpus": {"development": 1},
}


def _public_base():
    return {
        "version": 4, "dataset_part": "public",
        "canonical_sources": {PUB_DOC: {"type": "reconstructed_from_chunks"}},
        "questions": [
            {"id": "A01", "category": "benchmark", "question": "q a01", "expected": "answer",
             "evidence": [{"id": "A01.s1", "doc": PUB_DOC, "page": 1, "grade": 2, "span": "alpha beta gamma delta"}]},
            {"id": "O01", "category": "out-of-corpus", "question": "q o01", "expected": "refuse",
             "all_chunks_irrelevant": True, "evidence": []},
        ],
    }


def _private_base():
    return {
        "version": 4, "dataset_part": "private",
        "canonical_sources": {PRIV_DOC: {"type": "reconstructed_from_chunks"}},
        "questions": [
            {"id": "PZ1", "category": "personal-fact", "question": SECRET, "expected": "answer",
             "evidence": [{"id": "PZ1.s1", "doc": PRIV_DOC, "page": 1, "grade": 2, "span": "works at acme corp"}]},
            {"id": "PZ7", "category": "personal-fact", "question": SECRET, "expected": "answer",
             "evidence": [{"id": "PZ7.s1", "doc": PRIV_DOC, "page": 1, "grade": 2, "span": "since 2020"}]},
        ],
    }


def _overlays():
    public = {
        "header": {"description": "pub v5"},
        "locked_questions": {
            "A01": {"type": "direct", "expected_answer": "alpha", "rationale": {"A01.s1": "defines alpha"}},
            "O01": {"type": "general", "ooc_reason": "unrelated", "expected_behavior": "refuse"},
        },
        "new_questions": [
            {"id": "A02", "category": "benchmark", "type": "paraphrased", "question": "q a02", "expected": "answer",
             "expected_answer": "answer 2", "fact_cluster": "tag-a2",
             "evidence": [{"id": "A02.s1", "doc": PUB_DOC, "page": 1, "grade": 2,
                           "span": "epsilon zeta eta", "rationale": "states it"}]},
        ],
    }
    private = {
        "header": {"description": "priv v5"},
        "locked_questions": {
            "PZ1": {"type": "direct", "expected_answer": "Acme", "review_status": "draft",
                    "rationale": {"PZ1.s1": "names employer"}},
            "PZ7": {"type": "direct", "expected_answer": "2020", "review_status": "draft",
                    "rationale": {"PZ7.s1": "gives year"}},
        },
        "new_questions": [
            {"id": "PZ2", "category": "personal-fact", "type": "direct", "question": SECRET, "expected": "answer",
             "expected_answer": "Sample University", "review_status": "draft", "fact_cluster": "pf-school_name",
             "evidence": [{"id": "PZ2.s1", "doc": PRIV_DOC, "page": 1, "grade": 2,
                           "span": "studied at sample university", "rationale": "names it"}]},
        ],
    }
    return public, private


def _build(**overrides):
    pub_overlay, priv_overlay = _overlays()
    kwargs = dict(
        public_base=_public_base(), private_base=_private_base(),
        public_overlay=pub_overlay, private_overlay=priv_overlay,
        targets=TARGETS, salt="s", records=RECORDS,
        pdf_page_text_fn=lambda p, n: "", collection_name="col",
    )
    kwargs.update(overrides)
    return bv.build(**kwargs)


def _assert_clean(exc_info, *needles):
    message = str(exc_info.value)
    assert message.strip()
    for needle in needles:
        assert needle in message
    for forbidden in ("PZ1", "PZ2", "PZ1.s1", "PZ9", "SECRET"):
        assert forbidden not in message


def test_private_new_question_setting_split():
    _, priv = _overlays()
    priv["new_questions"][0]["split"] = "holdout"
    with pytest.raises(bv.BuildError) as info:
        _build(private_overlay=priv)
    _assert_clean(info, "[private]: new questions must not set split or locked")


def test_private_duplicate_question_id():
    _, priv = _overlays()
    priv["new_questions"].append(dict(priv["new_questions"][0]))
    with pytest.raises(bv.BuildError) as info:
        _build(private_overlay=priv)
    _assert_clean(info, "duplicate question id", "[private]")


def test_private_locked_unknown_overlay_fields():
    _, priv = _overlays()
    priv["locked_questions"]["PZ1"]["category"] = "other-docs"
    with pytest.raises(bv.BuildError) as info:
        _build(private_overlay=priv)
    _assert_clean(info, "unknown overlay fields", "[private]")


def test_private_rationale_for_unknown_evidence():
    _, priv = _overlays()
    priv["locked_questions"]["PZ1"]["rationale"]["PZ1.s9"] = "x"
    with pytest.raises(bv.BuildError) as info:
        _build(private_overlay=priv)
    _assert_clean(info, "rationale given for unknown evidence", "[private]")


def test_missing_overlay_entry_for_private_locked_question():
    _, priv = _overlays()
    del priv["locked_questions"]["PZ1"]
    with pytest.raises(bv.BuildError) as info:
        _build(private_overlay=priv)
    _assert_clean(info, "no overlay entry for locked question", "[private]")


def test_private_span_not_found_raises_dataset_error():
    _, priv = _overlays()
    priv["new_questions"][0]["evidence"][0]["span"] = "not in the page text"
    with pytest.raises(rb.DatasetError) as info:
        _build(private_overlay=priv)
    _assert_clean(info, "missing", "[private]")


def test_unknown_non_private_pin_is_still_named():
    with pytest.raises(bv.BuildError) as info:
        _build(pinned_splits={"ZZ9": "holdout"})
    assert "ZZ9: pinned question is not in the dataset" in str(info.value)


def test_cli_stale_private_pin_is_redacted(tmp_path, capsys, monkeypatch):
    rbm = bv._rb()
    monkeypatch.setattr(
        rbm, "read_collection_info",
        lambda path, name: types.SimpleNamespace(records=RECORDS, name="col", count=len(RECORDS)),
    )
    monkeypatch.setattr(rbm, "make_pdf_page_text_fn", lambda root: (lambda p, n: ""))
    pub_overlay, priv_overlay = _overlays()
    files = {
        "public-base": _public_base(), "private-base": _private_base(),
        "public-overlay": pub_overlay, "private-overlay": priv_overlay, "targets": TARGETS,
    }
    argv = ["--salt", "s"]
    for flag, data in files.items():
        path = tmp_path / f"{flag}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        argv += [f"--{flag}", str(path)]
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps({"questions": [{"id": "PZ9", "split": "holdout"}]}), encoding="utf-8")
    pub_out = tmp_path / "out" / "pub.json"
    priv_out = tmp_path / "private" / "priv.json"
    argv += [
        "--public-out", str(pub_out), "--private-out", str(priv_out),
        "--persist-path", str(tmp_path / "nochroma"), "--pin-private", str(pin),
    ]
    assert bv.main(argv) == 2
    captured = capsys.readouterr()
    assert "pinned question is not in the dataset" in captured.err
    assert "PZ9" not in captured.err and "PZ9" not in captured.out
    assert not pub_out.exists() and not priv_out.exists()


def test_public_error_still_names_public_id():
    pub, _ = _overlays()
    pub["new_questions"][0]["split"] = "holdout"
    with pytest.raises(bv.BuildError, match="A02: new questions must not set split or locked"):
        _build(public_overlay=pub)


def test_cli_stray_unpin_does_not_name_private_id(tmp_path, capsys):
    pub_overlay, priv_overlay = _overlays()
    files = {
        "public-base": _public_base(), "private-base": _private_base(),
        "public-overlay": pub_overlay, "private-overlay": priv_overlay, "targets": TARGETS,
    }
    argv = ["--salt", "s"]
    for flag, data in files.items():
        path = tmp_path / f"{flag}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        argv += [f"--{flag}", str(path)]
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps({"questions": [{"id": "PZ1", "split": "holdout"}]}), encoding="utf-8")
    persist = tmp_path / "no_chroma"
    argv += [
        "--public-out", str(tmp_path / "pub_out.json"), "--private-out", str(tmp_path / "priv_out.json"),
        "--persist-path", str(persist), "--pin-private", str(pin), "--unpin", "PZ7",
    ]
    assert bv.main(argv) == 2
    err = capsys.readouterr().err
    assert "unpin ids not found" in err
    assert "PZ7" not in err and "PZ1" not in err
    assert not persist.exists()
