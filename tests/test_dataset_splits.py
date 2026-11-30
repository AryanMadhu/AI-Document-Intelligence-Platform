"""Tests for schema v5 support in eval/retrieval_baseline.py and the
fact-cluster split tools in eval/dataset_splits.py (Phases 4B and 4C).

Temporary files only. No Chroma database, no embedding model, no LLM. The real
dataset files are only read (and the private one only if it exists locally);
no question or span text is printed or asserted.
"""

from __future__ import annotations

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


rb = _load_module("eval_rb_for_split_tests", "eval/retrieval_baseline.py")
ds = _load_module("eval_dataset_splits_under_test", "eval/dataset_splits.py")
ds._RB = rb  # share one copy so exception classes match

PUBLIC_FILE = os.path.join(_ROOT, "eval", "relevance_set_public.json")
PRIVATE_FILE = os.path.join(_ROOT, "eval", "relevance_set_private.json")
OPAQUE = re.compile(r"^fc-[0-9a-f]{12}$")

DOC = "alpha.pdf"
SRC = {DOC: {"type": "reconstructed_from_chunks"}}
SHARED = "shared fact words one two three"


def _words(i):
    return " ".join(f"w{i}{c}" for c in "abcdef")


def _q(qid, category="benchmark", spans=None, page=1, **extra):
    ooc = category == "out-of-corpus"
    if spans is None:
        spans = [] if ooc else [(_words(qid), 2)]
    q = {
        "id": qid,
        "category": category,
        "question": f"synthetic question {qid}",
        "expected": "refuse" if ooc else "answer",
        "evidence": [
            {"id": f"{qid}.s{i + 1}", "doc": DOC, "page": page, "grade": g, "span": s}
            for i, (s, g) in enumerate(spans)
        ],
    }
    q.update(extra)
    return q


def _v5(q):
    q = json.loads(json.dumps(q))
    if q["category"] == "out-of-corpus":
        q.setdefault("type", "near-domain")
        q.setdefault("ooc_reason", "the synthetic corpus does not cover this")
    else:
        q.setdefault("type", "direct")
        q.setdefault("expected_answer", "synthetic answer")
        for ev in q["evidence"]:
            ev.setdefault("rationale", "states the fact directly")
    q.setdefault("split", "validation")
    return q


def _write(tmp_path, name, questions, version=4, **header):
    data = {"version": version, "canonical_sources": SRC, "questions": questions, **header}
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _load(tmp_path, questions, version=4, **header):
    return rb.load_dataset(_write(tmp_path, "pub.json", questions, version, **header))


def _members(clusters):
    return sorted(c["question_ids"] for c in clusters)


# --------------------------------------------------------------------------
# Schema: version 4 compatibility and the locked baseline
# --------------------------------------------------------------------------


def test_constants_are_consistent():
    assert ds.SPLITS == rb.SPLITS
    assert rb.SUPPORTED_VERSIONS == (4, 5)
    assert set(rb.QUESTION_TYPES) == {"direct", "paraphrased", "indirect", "identifier", "multi-chunk"}
    assert not hasattr(ds, "LOCKED_DEVELOPMENT_IDS")


def test_opaque_cluster_id_is_deterministic_and_hides_members():
    cid = ds.opaque_cluster_id(["P99", "A1"])
    assert OPAQUE.match(cid)
    assert cid == ds.opaque_cluster_id(["A1", "P99"])
    assert cid != ds.opaque_cluster_id(["A1"])
    assert "P99" not in cid and "A1" not in cid


def test_version4_without_new_fields_loads(tmp_path):
    data = _load(tmp_path, [_q("A1"), _q("O1", "out-of-corpus")])
    assert data["files"][0]["version"] == 4
    assert data["files"][0]["corpus_version"] is None
    assert data["question_files"] == {"A1": "public", "O1": "public"}
    assert data["question_versions"] == {"A1": 4, "O1": 4}
    assert ds.locked_ids(data) == {"A1", "O1"}


@pytest.mark.skipif(not os.path.exists(PUBLIC_FILE), reason="v4 public dataset is local-only and not available")
def test_real_public_file_still_loads_as_version4():
    data = rb.load_dataset(PUBLIC_FILE)
    assert data["files"][0]["version"] == 4
    assert len(data["questions"]) == 15
    assert ds.locked_ids(data) == {q["id"] for q in data["questions"]}


def test_v4_public_file_test_is_guarded_by_file_existence():
    """The real-file test skips exactly when the local-only v4 public file is absent."""
    marks = [m for m in test_real_public_file_still_loads_as_version4.pytestmark if m.name == "skipif"]
    assert len(marks) == 1
    assert marks[0].args[0] is (not os.path.exists(PUBLIC_FILE))


@pytest.mark.skipif(not os.path.exists(PRIVATE_FILE), reason="private dataset not available locally")
def test_real_v4_baseline_is_fully_locked_to_development():
    data = rb.load_dataset(PUBLIC_FILE, PRIVATE_FILE)
    ids = {q["id"] for q in data["questions"]}
    assert len(ids) == 24
    assert ds.locked_ids(data) == ids
    clusters = ds.compute_fact_clusters(data)
    assert all(OPAQUE.match(c["cluster_id"]) for c in clusters)
    summary = ds.validate_splits(data, clusters)
    assert sum(summary["counts"]["development"].values()) == 24
    assert summary["counts"]["validation"] == {} and summary["counts"]["holdout"] == {}


@pytest.mark.skipif(not os.path.exists(PRIVATE_FILE), reason="private dataset not available locally")
def test_public_file_does_not_name_private_p10_group_tags():
    with open(PRIVATE_FILE, encoding="utf-8") as fh:
        private = json.load(fh)
    tags = {
        ev["group"]
        for q in private["questions"] if q["id"] == "P10"
        for ev in q["evidence"] if ev.get("group")
    }
    with open(PUBLIC_FILE, encoding="utf-8") as fh:
        public_text = fh.read()
    assert tags
    assert not [t for t in tags if t in public_text]


def test_v4_questions_locked_and_v5_only_when_flagged(tmp_path):
    pub = _write(tmp_path, "pub.json", [_q("A1")])
    priv = _write(tmp_path, "priv.json", [_v5(_q("P99", "personal-fact")), _v5(_q("P98", "personal-fact", split="development", locked=True))],
                  version=5, corpus_version="c2")
    data = rb.load_dataset(pub, priv)
    assert ds.locked_ids(data) == {"A1", "P98"}


# --------------------------------------------------------------------------
# Schema: version 5 and field validation
# --------------------------------------------------------------------------


def test_version5_valid_loads(tmp_path):
    data = _load(tmp_path, [_v5(_q("A1")), _v5(_q("O1", "out-of-corpus"))], version=5, corpus_version="c1")
    assert data["files"][0]["version"] == 5
    assert data["files"][0]["corpus_version"] == "c1"
    assert data["question_versions"]["A1"] == 5
    assert ds.locked_ids(data) == set()


def _drop(key):
    def mutate(qs):
        qs[0].pop(key, None)
    return mutate


def _drop_ooc(key):
    def mutate(qs):
        qs[1].pop(key, None)
    return mutate


def _drop_rationale(qs):
    qs[0]["evidence"][0].pop("rationale")


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (_drop("type"), r"A1: type is required for version 5"),
        (_drop("expected_answer"), r"A1: expected_answer is required for version 5"),
        (_drop("split"), r"A1: split is required for version 5"),
        (_drop_ooc("ooc_reason"), r"O1: ooc_reason is required for version 5"),
        (_drop_ooc("type"), r"O1: type is required for version 5"),
        (_drop_rationale, r"A1\.s1: rationale is required for version 5"),
    ],
)
def test_version5_required_fields(tmp_path, mutate, fragment):
    qs = [_v5(_q("A1")), _v5(_q("O1", "out-of-corpus"))]
    mutate(qs)
    with pytest.raises(rb.DatasetError, match=fragment):
        _load(tmp_path, qs, version=5, corpus_version="c1")


def test_version5_requires_corpus_version(tmp_path):
    with pytest.raises(rb.DatasetError, match="public: corpus_version is required"):
        _load(tmp_path, [_v5(_q("A1"))], version=5)
    with pytest.raises(rb.DatasetError, match="public: invalid corpus_version"):
        _load(tmp_path, [_q("A1")], version=4, corpus_version="  ")


@pytest.mark.parametrize("version", [3, 6, True, "5"])
def test_unsupported_versions_rejected(tmp_path, version):
    with pytest.raises(rb.DatasetError, match="unsupported dataset version"):
        _load(tmp_path, [_q("A1")], version=version)


@pytest.mark.parametrize(
    "question, fragment",
    [
        (_q("A1", type="essay"), r"A1: invalid question type"),
        (_q("O1", "out-of-corpus", type="direct"), r"O1: invalid question type"),
        (_q("A1", type="near-domain"), r"A1: invalid question type"),
        (_q("A1", split="train"), r"A1: invalid split"),
        (_q("A1", multi_part="yes"), r"A1: multi_part must be true or false"),
        (_q("A1", locked="yes"), r"A1: locked must be true or false"),
        (_q("A1", locked=True, split="holdout"), r"A1: locked question must be in development"),
        (_q("A1", fact_cluster=" "), r"A1: invalid fact_cluster"),
        (_q("A1", expected_answer=""), r"A1: invalid expected_answer"),
        (_q("A1", ooc_reason="x"), r"A1: ooc_reason is only allowed"),
        (_q("O1", "out-of-corpus", expected_answer="x"), r"O1: out-of-corpus question must not have expected_answer"),
        (_q("O1", "out-of-corpus", ooc_reason=""), r"O1: invalid ooc_reason"),
        (_q("O1", "out-of-corpus", expected_behavior=" "), r"O1: invalid expected_behavior"),
        (_q("A1", expected_behavior="refuse"), r"A1: expected_behavior is only allowed on out-of-corpus and premise-correction questions"),
        (_q("A1", expected="refuse"), r"A1: expected must be 'refuse' for out-of-corpus"),
        (_q("O1", "out-of-corpus", expected="answer"), r"O1: expected must be 'refuse' for out-of-corpus"),
        (_q("A1", type="multi-chunk"), r"A1: multi-chunk question needs at least two evidence spans"),
        (_q("A1", variant_of="A1"), r"A1: variant_of refers to itself"),
        (_q("A1", variant_of="ZZ"), r"A1: variant_of refers to an unknown question"),
        (_q("A1", variant_of=""), r"A1: invalid variant_of"),
    ],
)
def test_optional_field_validation(tmp_path, question, fragment):
    with pytest.raises(rb.DatasetError, match=fragment):
        _load(tmp_path, [question])


def test_invalid_rationale_rejected_in_version4(tmp_path):
    q = _q("A1")
    q["evidence"][0]["rationale"] = ""
    with pytest.raises(rb.DatasetError, match=r"A1\.s1: invalid rationale"):
        _load(tmp_path, [q])


def test_existing_validations_still_apply(tmp_path):
    q = _q("A1")
    q["evidence"][0]["grade"] = 3
    q["evidence"].append({"id": "A1.s2", "doc": "missing.pdf", "page": 1, "grade": 2, "span": "x y"})
    with pytest.raises(rb.DatasetError) as info:
        _load(tmp_path, [q, _q("A1")])
    msg = str(info.value)
    assert "A1.s1: invalid grade" in msg
    assert "A1.s2: doc has no canonical_sources entry" in msg
    assert "A1: duplicate question id" in msg


def test_mixed_version4_public_and_version5_private(tmp_path):
    pub = _write(tmp_path, "pub.json", [_q("A1")])
    priv = _write(tmp_path, "priv.json", [_v5(_q("P99", "personal-fact"))], version=5, corpus_version="c2")
    data = rb.load_dataset(pub, priv)
    assert data["question_files"] == {"A1": "public", "P99": "private"}
    assert data["question_versions"] == {"A1": 4, "P99": 5}
    assert [f["corpus_version"] for f in data["files"]] == [None, "c2"]


def test_validation_messages_do_not_leak_text(tmp_path):
    q = _q("A1", spans=[("SECRETWORD alpha beta gamma", 2)], type="essay", expected_answer="SECRETANSWER")
    q["question"] = "SECRETQUESTION text"
    with pytest.raises(rb.DatasetError) as info:
        _load(tmp_path, [q, _q("A1")])
    msg = str(info.value)
    for secret in ("SECRETWORD", "SECRETANSWER", "SECRETQUESTION", "essay"):
        assert secret not in msg


def test_derive_credits_reports_span_locations():
    text = "one two three four five six seven"
    records = [rb.ChunkRecord("d:0", DOC, 1, text)]
    data = {"questions": [_q("A1", spans=[("three four five", 2)])], "canonical_sources": SRC}
    out = rb.derive_credits(data, records, lambda p, n: "")
    loc = out["span_locations"]["A1.s1"]
    assert (loc["doc"], loc["page"]) == (DOC, 1)
    assert rb.normalize_n2(text)[loc["start"]:loc["end"]] == "three four five"
    assert out["span_chunks"]["A1.s1"] == ["d:0"]


# --------------------------------------------------------------------------
# Fact clusters
# --------------------------------------------------------------------------


def test_longest_common_run():
    assert ds.longest_common_run("a b c d".split(), "x b c d y".split()) == 3
    assert ds.longest_common_run([], ["a"]) == 0


def test_spans_overlap_text_fallback_and_positions():
    a = {"id": "A.s1", "doc": DOC, "page": 1, "span": "the quick brown fox jumps over the dog"}
    b = {"id": "B.s1", "doc": DOC, "page": 1, "span": "a quick brown fox jumps over everything"}
    c = {"id": "C.s1", "doc": DOC, "page": 1, "span": "quick brown fox runs fast today"}
    d = {"id": "D.s1", "doc": DOC, "page": 1, "span": "brown fox"}
    e = {"id": "E.s1", "doc": DOC, "page": 2, "span": a["span"]}
    assert ds.spans_overlap(a, b)          # shares 5 contiguous words
    assert not ds.spans_overlap(a, c)      # only 3 contiguous words
    assert ds.spans_overlap(a, d)          # shorter span wholly contained
    assert not ds.spans_overlap(a, e)      # different page
    loc = {"A.s1": {"start": 0, "end": 10}, "C.s1": {"start": 5, "end": 20}, "D.s1": {"start": 10, "end": 12}}
    assert ds.spans_overlap(a, c, loc)     # positions overlap
    assert not ds.spans_overlap(a, d, loc)  # positions touch but do not overlap


def test_compute_fact_clusters_groups_and_uses_opaque_ids():
    questions = [
        _q("A1", spans=[(SHARED, 2)]),
        _q("A2", spans=[(SHARED + " extra", 2)]),
        _q("A3"),
        _q("A4", fact_cluster="tag-one"),
        _q("A5", fact_cluster="tag-one"),
        _q("A6", variant_of="A3"),
        _q("A7", spans=[(SHARED, 1), (_words("A7"), 2)]),
        _q("O1", "out-of-corpus"),
        _q("O2", "out-of-corpus"),
    ]
    clusters = ds.compute_fact_clusters({"questions": questions})
    assert _members(clusters) == [["A1", "A2"], ["A3", "A6"], ["A4", "A5"], ["A7"], ["O1"], ["O2"]]
    for c in clusters:
        assert OPAQUE.match(c["cluster_id"])
        assert c["cluster_id"] == ds.opaque_cluster_id(c["question_ids"])
    assert "tag-one" not in json.dumps(clusters)
    assert [c["cluster_id"] for c in clusters] == sorted(c["cluster_id"] for c in clusters)


def test_check_multi_chunk():
    data = {"questions": [_q("A1", type="multi-chunk", spans=[("x y", 2), ("z w", 1)])]}
    assert ds.check_multi_chunk(data, {"span_chunks": {"A1.s1": ["c1"], "A1.s2": ["c1"]}}) == [
        "A1: multi-chunk question is credited to fewer than two chunks"
    ]
    assert ds.check_multi_chunk(data, {"span_chunks": {"A1.s1": ["c1"], "A1.s2": ["c2"]}}) == []


# --------------------------------------------------------------------------
# Mixed public/private clusters (privacy)
# --------------------------------------------------------------------------


def _mixed_dataset(tmp_path, link="span"):
    if link == "span":
        pub_q = _v5(_q("N1", spans=[(SHARED, 2)]))
        priv_q = _v5(_q("P99", "personal-fact", spans=[(SHARED + " more", 2)]))
    else:
        pub_q = _v5(_q("N1", fact_cluster="secret-tag"))
        priv_q = _v5(_q("P99", "personal-fact", fact_cluster="secret-tag"))
    pub = _write(tmp_path, "pub.json", [pub_q, _v5(_q("N2"))], version=5, corpus_version="c1")
    priv = _write(tmp_path, "priv.json", [priv_q], version=5, corpus_version="c1")
    return rb.load_dataset(pub, priv)


@pytest.mark.parametrize("link", ["span", "tag"])
def test_mixed_cluster_rejected_without_naming_private_members(tmp_path, link):
    data = _mixed_dataset(tmp_path, link)
    clusters = ds.compute_fact_clusters(data)
    problems = ds.check_mixed_clusters(data, clusters)
    assert problems == ["privacy: a fact cluster mixes public and private questions (public: N1; private members: 1)"]
    for fn in (
        lambda: ds.validate_splits(data, clusters),
        lambda: ds.assign_splits(data, clusters, {"benchmark": {"validation": 2}, "personal-fact": {"validation": 1}}, "s"),
    ):
        with pytest.raises(ds.SplitError) as info:
            fn()
        assert "privacy" in str(info.value)
        assert "P99" not in str(info.value) and "secret-tag" not in str(info.value)


def test_partition_manifest_rejects_mixed_cluster_even_if_built_by_hand(tmp_path):
    data = _mixed_dataset(tmp_path)
    manifest = {
        "manifest_version": 1, "salt": "s", "dataset_files": data["files"], "targets": {},
        "locked_development_ids": [],
        "clusters": [{"cluster_id": "fc-000000000000", "category": "benchmark", "question_ids": ["N1", "P99"], "split": "validation"}],
        "questions": {"N1": {"split": "validation"}, "P99": {"split": "validation"}},
    }
    with pytest.raises(ds.SplitError, match="privacy"):
        ds.partition_manifest(manifest, data)


# --------------------------------------------------------------------------
# Split resolution and leakage
# --------------------------------------------------------------------------


def test_resolve_splits_locked_and_missing():
    data = {"questions": [_q("ML-01", locked=True), _q("N1"), _q("N2", split="holdout")]}
    splits, problems = ds.resolve_splits(data)
    assert splits == {"ML-01": "development", "N2": "holdout"}
    assert problems == ["N1: no split assigned"]


def test_resolve_splits_version4_questions_default_to_development():
    data = {"questions": [_q("X1")], "question_versions": {"X1": 4}}
    assert ds.resolve_splits(data) == ({"X1": "development"}, [])
    data = {"questions": [_q("X1", split="validation")], "question_versions": {"X1": 4}}
    assert ds.resolve_splits(data)[1] == ["X1: existing question must stay in development"]


def test_resolve_splits_rejects_locked_outside_development_and_conflicts():
    data = {"questions": [_q("ML-01", split="holdout", locked=True), _q("N1", split="validation"), _q("N2")]}
    manifest = {"questions": {"N1": {"split": "holdout"}, "N2": {"split": "test"}, "GHOST": {"split": "holdout"}}}
    _, problems = ds.resolve_splits(data, manifest)
    assert "ML-01: existing question must stay in development" in problems
    assert "N1: conflicting split assignments" in problems
    assert "N2: invalid split" in problems
    assert "GHOST: manifest refers to an unknown question" in problems


def test_validate_splits_detects_leakage():
    data = {"questions": [
        _q("N1", spans=[(SHARED, 2)], split="validation"),
        _q("N2", spans=[(SHARED, 2)], split="holdout"),
        _q("N3", split="holdout"),
    ]}
    clusters = ds.compute_fact_clusters(data)
    with pytest.raises(ds.SplitError, match=r"leakage: cluster fc-[0-9a-f]{12} spans holdout, validation \(N1, N2\)"):
        ds.validate_splits(data, clusters)


def test_validate_splits_summary_and_stale_manifest():
    data = {"questions": [_q("ML-01", locked=True), _q("N1", split="holdout"), _q("O9", "out-of-corpus", split="validation")]}
    clusters = ds.compute_fact_clusters(data)
    summary = ds.validate_splits(data, clusters)
    assert summary["counts"] == {
        "development": {"benchmark": 1},
        "validation": {"out-of-corpus": 1},
        "holdout": {"benchmark": 1},
    }
    stale = {"questions": {"N1": {"split": "holdout", "cluster_id": "fc-000000000000"}}}
    with pytest.raises(ds.SplitError, match="N1: manifest cluster is out of date"):
        ds.validate_splits(data, clusters, stale)


# --------------------------------------------------------------------------
# Assignment and manifests
# --------------------------------------------------------------------------


def _assign_dataset():
    return {"questions": [_q("ML-01", locked=True)] + [_q(f"N{i}") for i in range(1, 7)] + [
        _q("N7", spans=[(SHARED, 2)]),
        _q("N8", spans=[(SHARED, 2)]),
    ]}


TARGETS = {"benchmark": {"development": 1, "validation": 4, "holdout": 4}}


def test_assign_splits_is_deterministic_and_respects_clusters():
    data = _assign_dataset()
    clusters = ds.compute_fact_clusters(data)
    a1, rem1 = ds.assign_splits(data, clusters, TARGETS, "salt-1")
    a2, _ = ds.assign_splits(data, clusters, TARGETS, "salt-1")
    assert a1 == a2
    assert a1["ML-01"] == "development"
    assert a1["N7"] == a1["N8"]
    assert sorted(a1.values()).count("validation") == 4
    assert sorted(a1.values()).count("holdout") == 4
    assert rem1 == {"benchmark": {"development": 0, "validation": 0, "holdout": 0}}
    ds.validate_splits(data, clusters, {"questions": {q: {"split": s} for q, s in a1.items()}})


def test_locked_cluster_pulls_overlapping_new_question_into_development():
    data = {"questions": [_q("ML-01", spans=[(SHARED, 2)], locked=True), _q("N1", spans=[(SHARED + " x", 2)]), _q("N2")]}
    clusters = ds.compute_fact_clusters(data)
    assignment, _ = ds.assign_splits(data, clusters, {"benchmark": {"development": 2, "holdout": 1}}, "s")
    assert assignment["ML-01"] == assignment["N1"] == "development"


def test_assign_splits_errors():
    data = _assign_dataset()
    clusters = ds.compute_fact_clusters(data)
    with pytest.raises(ds.SplitError, match="non-empty salt"):
        ds.assign_splits(data, clusters, TARGETS, " ")
    with pytest.raises(ds.SplitError, match="no split targets for category benchmark"):
        ds.assign_splits(data, clusters, {"other-docs": {"holdout": 1}}, "s")
    with pytest.raises(ds.SplitError, match="invalid split"):
        ds.assign_splits(data, clusters, {"benchmark": {"test": 1}}, "s")
    with pytest.raises(ds.SplitError, match="non-negative integers"):
        ds.assign_splits(data, clusters, {"benchmark": {"holdout": -1}}, "s")
    bad = {"questions": [_q("N1", spans=[(SHARED, 2)], split="validation"), _q("N2", spans=[(SHARED, 2)], split="holdout")]}
    with pytest.raises(ds.SplitError, match="conflicting fixed splits"):
        ds.assign_splits(bad, ds.compute_fact_clusters(bad), TARGETS, "s")


def _manifest_files(tmp_path):
    pub = _write(tmp_path, "pub.json", [
        _v5(_q("ML-01", split="development", locked=True, fact_cluster="pub-tag")),
        _v5(_q("N1", split="validation")),
        _v5(_q("N2", split="holdout")),
    ], version=5, corpus_version="c1")
    priv = _write(tmp_path, "priv.json", [
        _v5(_q("P99", "personal-fact", split="holdout", fact_cluster="secret-tag")),
        _v5(_q("P98", "named-entity", split="validation")),
    ], version=5, corpus_version="c1")
    return pub, priv


MANIFEST_TARGETS = {"benchmark": {"development": 1, "validation": 1, "holdout": 1},
                    "personal-fact": {"holdout": 1}, "named-entity": {"validation": 1}}


def test_manifest_build_partition_and_merge(tmp_path):
    pub, priv = _manifest_files(tmp_path)
    data = rb.load_dataset(pub, priv)
    clusters = ds.compute_fact_clusters(data)
    assignment, _ = ds.assign_splits(data, clusters, MANIFEST_TARGETS, "salt-x")
    assert assignment == {"ML-01": "development", "N1": "validation", "N2": "holdout", "P99": "holdout", "P98": "validation"}
    manifest = ds.build_split_manifest(data, clusters, assignment, "salt-x", MANIFEST_TARGETS)
    public_part, private_part = ds.partition_manifest(manifest, data)

    assert set(public_part) == {"manifest_version", "salt", "part", "dataset_files", "targets",
                                "locked_development_ids", "clusters", "questions"}
    assert set(public_part["questions"]) == {"ML-01", "N1", "N2"}
    assert set(private_part["questions"]) == {"P98", "P99"}
    assert public_part["targets"] == {"benchmark": MANIFEST_TARGETS["benchmark"]}
    assert set(private_part["targets"]) == {"personal-fact", "named-entity"}
    assert [f["label"] for f in public_part["dataset_files"]] == ["public"]
    assert [f["label"] for f in private_part["dataset_files"]] == ["private"]
    assert public_part["locked_development_ids"] == ["ML-01"] and private_part["locked_development_ids"] == []
    public_text = json.dumps(public_part)
    for forbidden in ("P99", "P98", "secret-tag", "pub-tag", "personal-fact", "named-entity",
                      "synthetic question", "synthetic answer", "states the fact"):
        assert forbidden not in public_text
    public_ids = {c["cluster_id"] for c in public_part["clusters"]}
    private_ids = {c["cluster_id"] for c in private_part["clusters"]}
    assert public_ids.isdisjoint(private_ids)
    assert all(OPAQUE.match(cid) for cid in public_ids | private_ids)

    p1 = ds.write_json_exclusive(tmp_path / "m_pub.json", public_part)
    p2 = ds.write_json_exclusive(tmp_path / "private" / "m_priv.json", private_part)
    merged = ds.load_manifests([p1, p2])
    ds.validate_splits(data, clusters, merged)
    with pytest.raises(ds.SplitError, match="already exists"):
        ds.write_json_exclusive(p1, public_part)
    with pytest.raises(ds.SplitError, match="more than one manifest"):
        ds.load_manifests([p1, p1])
    other = dict(private_part, salt="other")
    p3 = ds.write_json_exclusive(tmp_path / "m_other.json", other)
    with pytest.raises(ds.SplitError, match="different salts"):
        ds.load_manifests([p1, p3])
    with pytest.raises(ds.SplitError, match="not found"):
        ds.load_manifests([tmp_path / "missing.json"])


# --------------------------------------------------------------------------
# CLI (temporary files; no Chroma)
# --------------------------------------------------------------------------


def test_cli_validate_and_assign(tmp_path, capsys):
    pub, priv = _manifest_files(tmp_path)
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(MANIFEST_TARGETS), encoding="utf-8")
    m_pub, m_priv = tmp_path / "m_pub.json", tmp_path / "private" / "m_priv.json"
    base = ["--public", str(pub), "--private", str(priv)]
    assert ds.main(["assign", *base, "--salt", "s1", "--targets", str(targets),
                    "--public-manifest", str(m_pub), "--private-manifest", str(m_priv)]) == 0
    assert m_pub.exists() and m_priv.exists()
    text = m_pub.read_text(encoding="utf-8")
    assert "P99" not in text and "P98" not in text and "secret-tag" not in text
    assert ds.main(["validate", *base, "--manifest", str(m_pub), "--manifest", str(m_priv)]) == 0
    out = capsys.readouterr()
    assert "leakage: none detected" in out.out
    assert "synthetic question" not in out.out + out.err
    assert "secret-tag" not in out.out + out.err
    assert ds.main(["assign", *base, "--salt", "s1", "--targets", str(targets),
                    "--public-manifest", str(m_pub), "--private-manifest", str(m_priv)]) == 2


def test_cli_reports_leakage_without_text(tmp_path, capsys):
    pub = _write(tmp_path, "pub.json", [
        _v5(_q("N1", spans=[(SHARED, 2)], split="validation")),
        _v5(_q("N2", spans=[(SHARED, 2)], split="holdout")),
    ], version=5, corpus_version="c1")
    assert ds.main(["validate", "--public", str(pub), "--public-only"]) == 2
    err = capsys.readouterr().err
    assert "leakage" in err and "synthetic question" not in err and SHARED not in err


def test_cli_parse_args():
    args = ds.parse_args(["validate", "--public-only", "--manifest", "a.json"])
    assert args.command == "validate" and args.public_only and args.manifest == ["a.json"]
    with pytest.raises(SystemExit):
        ds.parse_args(["assign", "--salt", "x"])
