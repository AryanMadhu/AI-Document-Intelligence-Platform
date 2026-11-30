# Evaluation Dataset Expansion Plan (Phase 4A)

Status: planning document only. No questions, spans or datasets have been created or changed.
Scope: retrieval-relevance evaluation (`eval/relevance_set_public.json`, `eval/relevance_set_private.json`, `eval/retrieval_baseline.py`).
Out of scope: the LLM answer-quality set `eval/eval_set.json` used by `eval/run_eval.py` (unchanged).

Privacy note: this file is eligible for version control (`!eval/*.md`). It contains question IDs, counts and synthetic examples only. It contains no private question text, answers, names, contact details, document text or evidence spans.

---

## 1. Audit of the existing 24-question dataset

### 1.1 Files inspected

| File | Status |
|---|---|
| `eval/relevance_set_public.json` | present, version 4, 15 questions, 34 spans |
| `eval/relevance_set_private.json` | present, version 4, 9 questions, 29 spans (inspected by script; only IDs and counts printed) |
| `eval/retrieval_baseline.py` | present (loader, N2 span credit, metrics, reports) |
| `eval/results/retrieval_baseline_20261108_171949.json` | present (MiniLM baseline, 24 questions) |
| `eval/results/qwen3_experiment_20261112_172732.json` | present (Qwen3 run, same labels) |
| `eval/results/qwen3_comparison_20261112_173122.json` | present (B4 comparison) |
| `tests/test_retrieval_baseline.py`, `tests/test_qwen_experiment.py`, `tests/test_eval_metrics.py` | present |
| `eval/README.md` | present; documents only the Task 16/17 LLM evaluation, not the relevance sets |

No requested file was missing.

### 1.2 Current schema (version 4)

- Shared header blocks in both files: `scale`, `interpretations`, `normalization` (N2), `span_rules`, `retired_span_ids`, `provenance_statement`, `metrics`, `canonical_sources`, `counts` (combined), `part_counts`.
- Question fields: `id`, `category` (`benchmark`, `personal-name`, `personal-fact`, `other-docs`, `out-of-corpus`), `question`, `expected` (`answer` or `refuse`), `evidence`, and `all_chunks_irrelevant` for out-of-corpus questions.
- Evidence fields: `id` (`<QID>.sN`), `doc`, `page`, `grade` (1 or 2), `span`, optional `group`.
- Grading: grade 2 = direct evidence needed to answer; grade 1 = relevant supporting context; any uncredited chunk = grade 0. Strict = grade 2; lenient = grade >= 1.
- N2 normalization: NFKD, drop combining marks, lowercase, non-`[a-z0-9]` to space, collapse whitespace.
- Span rules (enforced by `derive_credits`): whole-word exact match exactly once per (doc, page); a chunk is credited only if it wholly contains the span; partial overlaps are reported, never credited; missing, ambiguous, uncovered and unlocatable spans are hard errors.
- Provenance: `pdf_reextraction` (ML, NN, NLP PDFs in `data/`) or `reconstructed_from_chunks` (the other four documents; original PDFs are not in the repository).

Schema gaps relative to Phase 4 requirements:

- No `expected_answer` field: the expected answer is implied by the spans, not stated.
- No per-evidence explanation of why the span supports the answer.
- No question-type tag (direct, paraphrase, indirect, identifier, multi-chunk).
- No split assignment or fact-dependency (cluster) field.
- No documented reason for out-of-corpus questions.

### 1.3 Question IDs and distribution

| Category | Count | IDs | File |
|---|---:|---|---|
| benchmark (technical/academic) | 9 | ML-01, ML-02, ML-03, NN-01, NN-02, NN-03, NLP-01, NLP-02, NLP-03 | public |
| other-docs | 2 | G01, G02 | public |
| out-of-corpus | 4 | O01, O02, O03, O04 | public |
| personal-name | 4 | P01, P02, P03, P04 | private |
| personal-fact | 5 | P05, P06, P08, P09, P10 | private |
| **Total** | **24** | | 15 public / 9 private |

Retired IDs (never reused): `P07` (question excluded) and span `P10.s3`.

Span totals: 63 (51 grade 2, 12 grade 1); 26 `pdf_reextraction`, 37 `reconstructed_from_chunks`.

Per-question evidence shape (counts only):

| ID | spans (g2/g1) | pages | ID | spans (g2/g1) | pages |
|---|---|---|---|---|---|
| ML-01 | 5 (2/3) | 3 docs | P01 | 1 (1/0) | 1 |
| ML-02 | 3 (3/0) | 2 docs | P02 | 3 (1/2) | 1, 2 |
| ML-03 | 4 (3/1) | 2 docs | P03 | 1 (1/0) | 1 |
| NN-01 | 3 (3/0) | 1 | P04 | 3 (1/2) | 1, 2 |
| NN-02 | 2 (2/0) | 1 | P05 | 1 (1/0) | 2 |
| NN-03 | 2 (2/0) | 1 | P06 | 4 (3/1) | 2 |
| NLP-01 | 2 (2/0) | 1 | P08 | 1 (1/0) | 1 |
| NLP-02 | 3 (3/0) | 1 | P09 | 11 (11/0) | 1, 2 |
| NLP-03 | 4 (3/1) | 2 pages | P10 | 4 (3/1) | 1, 2 |
| G01 | 2 (1/1) | 2 pages | O01-O04 | 0 | - |
| G02 | 4 (4/0) | 1 | | | |

### 1.4 Corpus that the dataset can draw on

The active corpus is 7 documents, 17 pages, 18 chunks (700-token chunks; almost every page is one chunk).

| Document (public label) | Pages | Approx. size (MiniLM tokens) | Provenance | Existing questions |
|---|---:|---|---|---|
| ML fundamentals | 3 | ~160-210 per page | PDF | 3 (+ supporting spans) |
| Neural networks primer | 3 | ~160-210 per page | PDF | 3 |
| NLP basics | 3 | ~160-210 per page | PDF | 3 |
| Sample ML basics | 1 | ~116 | chunks only | supporting spans only |
| Operating System syllabus | 3 | ~500-700 per page | chunks only | 1 |
| Data Communication syllabus | 2 | ~250-450 per page | chunks only | 1 |
| Personal document | 2 | ~440-840 per page | chunks only | 9 (private) |

Consequences:

- With 18 chunks, top-5 covers 28% of the corpus, so Recall@5 is a lenient metric here.
- Multi-chunk evidence nearly always means multi-page or multi-document evidence, because pages are single chunks (one personal page is the only page split into two chunks).
- All questions share the same 18 chunks, so chunk-level independence between questions is impossible; leakage control must work at the fact/span level (Section 7).

### 1.5 Audit findings and retention decision

Retain all 24 questions with their IDs unchanged (comparability with the MiniLM and Qwen reports depends on them). Per-question notes:

| Finding | IDs | Action in Phase 4B |
|---|---|---|
| Compound two-part questions | ML-01, ML-02, ML-03, NLP-03 | retain; tag `multi_part` |
| Multi-document or multi-page evidence | ML-01, ML-02, ML-03, NLP-03, G01, P02, P04, P09, P10 | retain; tag `multi_chunk` where evidence spans more than one chunk |
| Out-of-corpus questions are all general knowledge, far from the corpus domain | O01-O04 | retain; add harder near-domain cases |
| Other-documents category has only 2 questions | G01, G02 | expand |
| No stated expected answer | all 20 answerable | backfill `expected_answer` (private answers stay in the private file) |
| Heavily inspected during diagnosis (rankings, spans, chunk positions) | all 24, especially P05, P09 | assign to the development split only; never to holdout |

Privacy finding: the public file's `metrics.group_recall_at_k` block names the P06 and P10 group tags. The P10 tags may identify personal projects or an employer. Phase 4B should replace them with neutral tags or move that block to the private file (requires approval to modify the dataset).

Privacy finding: `.gitignore` re-includes `!eval/*.json` and ignores only the exact path `eval/relevance_set_private.json`. Any new private JSON placed directly in `eval/` under a different name would be committable. Phase 4B must ignore a dedicated private directory before any new private file is created.

### 1.6 Statistical power of the current set

Paired bootstrap on the existing reports (strict reciprocal rank, application top-5, 20 answerable questions, 10,000 resamples, seed 0):

- MiniLM strict MRR 0.7767, 95% CI [0.625, 0.910].
- Qwen minus MiniLM strict MRR: -0.0525, 95% CI [-0.162, +0.068]. 12 ties, 6 worse, 2 better (two-sided sign test p ~ 0.29).

The B4 verdict (FAIL against the agreed criteria) stands, but the current set cannot distinguish the two models with confidence. A +0.05 MRR threshold is smaller than the current confidence half-width (~0.11-0.14). This is the main motivation for expansion.

---

## 2. Proposed 90-question allocation

Existing questions carry over; "new" is what Phase 4B must author.

| Category | Target | Existing | New | Public / private |
|---|---:|---:|---:|---|
| Technical / academic (`benchmark`) | 25 | 9 | 16 | public |
| Personal-name (`personal-name`) | 15 | 4 | 11 | private |
| Personal-fact (`personal-fact`) | 20 | 5 | 15 | private |
| Other-document (`other-docs`) | 15 | 2 | 13 | public |
| Out-of-corpus (`out-of-corpus`) | 15 | 4 | 11 | 12 public / 3 private |
| **Total** | **90** | **24** | **66** | 52 public / 38 private |

Category names in the data stay unchanged (`benchmark` remains the stored value for technical/academic) so existing reports and harness checks remain valid.

### 2.1 Question-type mix per category (targets, including existing questions)

| Type | Technical | Other-docs | Personal-name | Personal-fact | Out-of-corpus |
|---|---:|---:|---:|---:|---:|
| Direct factual | 7 | 4 | 3 | 5 | - |
| Paraphrased | 6 | 3 | 3 | 4 | - |
| Indirect / contextual | 5 | 2 | 3 | 4 | - |
| Exact names, dates, numbers, identifiers | 3 | 4 | 4 | 4 | - |
| Multi-chunk (multi-page or multi-document) | 4 | 2 | 2 | 3 | - |
| General knowledge, unrelated domain | - | - | - | - | 4 (existing) |
| Near-domain but absent from the corpus | - | - | - | - | 5 |
| False premise / near-miss of a real fact | - | - | - | - | 3 |
| Personal-adjacent, absent from the personal document | - | - | - | - | 3 (private) |
| **Total** | **25** | **15** | **15** | **20** | **15** |

### 2.2 Feasibility against the current corpus (must be confirmed by the Phase 4B fact inventory)

| Category | Assessment |
|---|---|
| Technical (16 new) | Plausible but close to saturation: 10 short pages (~1.8k tokens). Needs a page-level fact inventory to confirm 16 distinct facts not already used as grade-2 evidence. |
| Other-docs (13 new) | Feasible: the two syllabi contain units, topics, outcomes, practical lists, references and identifiers. Provenance is chunk reconstruction only. |
| Personal-name (11 new) | Not feasible without repetition from a single two-page personal document. Identity-type facts are few. |
| Personal-fact (15 new) | Doubtful: about 1.3k tokens, already covered by 9 questions and 29 spans (skills, education, projects). |
| Out-of-corpus (11 new) | Feasible; every candidate needs a documented absence check. |

Two options for the personal categories (decision required, Section 10):

- **Option A, keep 90:** add more private documents of different types (examples of document types only: an academic transcript or mark sheet, a certificate, a cover letter, an internship or offer letter, a project report). These would have to be ingested, which changes the corpus and requires a new baseline for every model.
- **Option B, corpus-limited (no new documents):** personal-name about 6-8 (2-4 new) and personal-fact about 12-14 (7-9 new), total about 73-77 questions. Remaining slots are not filled with near-duplicates.

Separately, adding public distractor documents on overlapping topics would make retrieval harder and Recall@5 more informative, but it also invalidates direct comparison with the existing baselines. This is a separate decision from dataset expansion.

---

## 3. Missing source documents and evidence gaps

| Gap | Effect | Proposed handling |
|---|---|---|
| Original PDFs for the OS syllabus, DC syllabus, sample ML document and personal document are not in `data/` | Spans on these four documents can only be validated against indexed chunk text, not independently | Keep `reconstructed_from_chunks` provenance and the existing provenance statement; optionally supply the originals later for `pdf_reextraction` |
| Only one personal document | Personal categories cannot reach 35 questions without repetition | Option A or Option B (Section 2.2) |
| Sample ML document is one ~116-token page | At most 1-2 new questions | Use mainly as supporting or competing evidence |
| No stated expected answers | Answer ground truth is implicit | Add `expected_answer` to every answerable question |
| Out-of-corpus questions are easy | Retrieval of irrelevant chunks is not stress-tested near the corpus domain | Add near-domain, false-premise and personal-adjacent cases |
| No documentation of the relevance sets | Methodology lives in JSON headers and reports only | Add a section to `eval/README.md` in Phase 4B |

---

## 4. Question-design guidelines

### 4.1 Rules

1. One question tests one information need. Compound questions are allowed only as explicit `multi_part` items.
2. Every answerable question needs at least one grade-2 span. Grade-1 spans are optional supporting context.
3. Do not reuse a grade-2 span set already tested unless the new question is a deliberate `variant_of` another question (at most one variant per fact, always in the same split).
4. Paraphrased questions must avoid the span's key content words where natural; record this as `type: paraphrase`.
5. Indirect questions describe a need or situation instead of naming the concept.
6. Identifier questions target exact names, dates, numbers, course codes, unit numbers, authors or publishers that appear verbatim in the source.
7. Multi-chunk questions must need spans from at least two chunks; each span is graded independently.
8. Out-of-corpus questions must state why the corpus cannot answer them and pass the absence check (Section 5.3).
9. Never invent facts, names, dates, sources or answers. If a fact cannot be located verbatim, the question is dropped.
10. Personal questions, answers, spans and personal-adjacent out-of-corpus questions are written only into private files.

### 4.2 Synthetic examples (fictional source "Greenhouse Basics Handbook"; not for use in the dataset)

| Type | Example question | Grade-2 span pattern |
|---|---|---|
| Direct | What is drip irrigation? | "drip irrigation delivers water directly to the roots" |
| Paraphrase | Which watering method sends water straight down to a plant's roots? | same span, different wording |
| Indirect | I want to waste less water on tomato beds; what method does the handbook suggest? | span describing the method, plus a grade-1 span on water savings |
| Identifier | Which edition of the handbook introduced the soil-testing chapter? | "the third edition added a chapter on soil testing" |
| Multi-chunk | How do the handbook's ventilation and humidity recommendations relate? | one span from each page |
| Near-domain out-of-corpus | What hydroponic nutrient ratio does the handbook recommend? | none; the handbook never covers hydroponics (absence checked) |
| False premise | Why does the handbook recommend watering at noon? | none; no such recommendation exists |

Personal-type pattern with a fictional person "Alex Example" (pattern only; real personal questions are private):

| Type | Example question |
|---|---|
| Personal-name | What is the name of the organization where Alex Example completed an internship? |
| Personal-fact, identifier | In which year did Alex Example finish the diploma? |
| Personal-adjacent out-of-corpus | What is Alex Example's blood group? (absent from the fictional document) |

---

## 5. Ground-truth validation procedure

### 5.1 Authoring

1. Build a page-level fact inventory per document before writing questions (fact ID, doc, page, short span). For private documents, the inventory lives only in the private directory.
2. Write each question from the inventory, choose spans verbatim from the canonical source, assign grades, and write `expected_answer` and a one-line `rationale` per span.
3. Tag `type`, `fact_cluster` and, where relevant, `variant_of`, `multi_part`, `ooc_reason`.

### 5.2 Automated checks (reuse existing code paths; no model required)

1. Schema validation with `load_dataset` (extended for version 5 fields): unique IDs, ID prefixes, grades in {1, 2}, no placeholders, no retired IDs, required fields per category.
2. Span validation with `derive_credits` against the production collection, read-only: zero missing, ambiguous, uncovered or unlocatable spans; partial overlaps reported.
3. Duplicate checks: identical grade-2 span sets across questions must be declared `variant_of`; near-identical question texts flagged by token overlap.
4. Counts: per category, per type, per split, public versus private, grade-2 versus grade-1, provenance.
5. Freeze: record SHA-256 of each dataset file in the split manifest; any later change requires a new version.

### 5.3 Out-of-corpus absence check

For each out-of-corpus question, list its key terms, then N2-search every chunk text and every available PDF page. A question is accepted only if no chunk states the answer; matches on the key terms are reviewed manually and the outcome is recorded in `ooc_reason`. False-premise questions also record the real fact they distort (by fact ID only).

### 5.4 Human review

A second review pass (by the dataset owner for private items) confirms each expected answer, each grade and each out-of-corpus reason. Review outcomes are recorded per question ID.

---

## 6. Public/private separation strategy

Current handling (verified):

- Personal questions live only in `eval/relevance_set_private.json`, which is git-ignored by exact path.
- `retrieval_baseline.py` combines both files in memory; reports contain IDs, ranks, scores, grades and aggregates only; errors carry IDs and counts only.
- Reports in `eval/results/` are git-ignored.

Proposed:

1. Create `eval/private/` and ignore it explicitly before any new private file exists (Phase 4B `.gitignore` change, approval required).
2. Store new private files there: private questions, private fact inventory, private split manifest entries, review notes.
3. Keep public files limited to public documents; neutralize private group tag names in public headers (Section 1.5).
4. Personal-adjacent out-of-corpus questions are private because their wording reveals what is being asked about the person.
5. Console output, logs and reports show question IDs and aggregates only, as today. Tests continue to assert that report output contains no question text, span text, chunk text or document names.
6. The expansion preserves the current approach; no personal data needs to move into public files.

---

## 7. Development / validation / holdout split

### 7.1 Leakage units

- Unit of assignment: the `fact_cluster`, not the question. Questions sharing any grade-2 span location (same doc and page with overlapping span range), or declared `variant_of`, form one cluster.
- A cluster is assigned to exactly one split.
- Chunk sharing cannot be avoided in an 18-chunk corpus and is not treated as leakage; fact sharing is.

### 7.2 Proposed allocation (illustrative for 90; final numbers only after clustering)

| Category | Dev | Validation | Holdout | Total |
|---|---:|---:|---:|---:|
| Technical | 10 (9 existing) | 7 | 8 | 25 |
| Other-docs | 4 (2 existing) | 5 | 6 | 15 |
| Personal-name | 4 (4 existing) | 5 | 6 | 15 |
| Personal-fact | 6 (5 existing) | 6 | 8 | 20 |
| Out-of-corpus | 6 (4 existing) | 4 | 5 | 15 |
| **Total** | **30** | **27** | **33** | **90** |

- All 24 existing questions go to development: they were inspected in detail during diagnosis and tuning.
- Holdout gets about one third of the questions and at least 5 per category. Per-category holdout results will still have wide intervals; holdout is primarily an overall confirmation.

### 7.3 Reproducible assignment

1. Compute clusters from the frozen dataset.
2. Order clusters by `sha256(salt + cluster_id)`; fill per-category quotas in that order; record the salt.
3. Write a split manifest (public part and private part) with question IDs, cluster IDs, split and the dataset file hashes.

### 7.4 Keeping the holdout untouched

- Holdout questions are authored and frozen before any further tuning.
- The harness gains a `--split` filter; `holdout` is refused unless an explicit `--final` flag is passed.
- Each holdout run appends an entry (timestamp, configuration, dataset hashes) to a ledger file; one holdout run per final candidate configuration.
- Development and validation reports never include holdout IDs.
- Limitation: the dataset author has seen the holdout questions; this is unavoidable and should be stated in reports.

---

## 8. Evaluation metrics and acceptance methodology

### 8.1 Metrics preserved for comparability

- Strict and lenient MRR, Recall@5 and evidence-span Recall@5.
- Mean irrelevant chunks in top 5.
- Out-of-corpus diagnostics: irrelevant@5 and top-1 score, reported within one model only. Raw cosine scores are never compared across embedding models as if calibrated.
- Category-level metrics and per-question rank changes in comparisons.
- Application top-5 and the diagnostic full ranking, as today.

### 8.2 Additions for small-sample honesty

- 95% bootstrap confidence intervals (question-level resampling, fixed seed) for every headline metric.
- Paired bootstrap interval of the difference for model comparisons, plus win/tie/loss counts and a sign test.
- Question counts (n) printed beside every category metric; categories with n < 10 are labelled "indicative".
- Optional supplementary Recall@1 and Recall@3, because Recall@5 covers 28% of the current corpus. These do not replace existing metrics.

### 8.3 Acceptance methodology (proposal)

1. Pre-register criteria before running a candidate.
2. Tune on development only.
3. Compare candidates on validation: primary metric strict MRR; a candidate is preferred only if the paired 95% interval of the difference excludes zero, or meets a pre-registered non-inferiority margin when the goal is cost or speed.
4. Guardrails: core categories (technical, other-docs) non-inferior within a pre-registered margin; no increase in irrelevant chunks for out-of-corpus questions; question-level deterioration count reported.
5. Confirm the selected configuration once on the holdout and report it with intervals and the stated limitations.

---

## 9. Dataset quality checklist

- [ ] Every question ID is unique and follows the prefix scheme; retired IDs are not reused.
- [ ] Every answerable question has `expected_answer`, at least one grade-2 span, a rationale per span, doc and page references.
- [ ] Every span passes N2 validation (no missing, ambiguous, uncovered or unlocatable spans).
- [ ] Every out-of-corpus question has `ooc_reason` and a recorded absence check.
- [ ] No duplicate grade-2 span sets without `variant_of`.
- [ ] Category and type targets met, or shortfalls documented.
- [ ] Public files contain no personal data; private files are in an ignored location.
- [ ] Clusters assigned to a single split; split manifest written with file hashes and salt.
- [ ] Existing 24 IDs retained unchanged and assigned to development.
- [ ] Second review completed and recorded.

---

## 10. Recommended Phase 4B steps

1. Decide the open items below.
2. Add `eval/private/` to `.gitignore`; neutralize private group tags in the public header.
3. Define schema version 5 (`expected_answer`, `rationale`, `type`, `fact_cluster`, `variant_of`, `multi_part`, `ooc_reason`, `split`); extend `load_dataset` to accept versions 4 and 5; add tests.
4. Build the page-level fact inventories (public in the repository, private in `eval/private/`).
5. Backfill `expected_answer`, rationales and type tags for the 24 existing questions without changing IDs, spans or grades.
6. Author new questions per the allocation; run the automated checks; run the absence checks; complete the human review.
7. Cluster, assign splits, write the manifest, freeze the files.
8. Add `--split` and `--final` handling plus bootstrap intervals to the harness and comparison; add tests.
9. Re-run the MiniLM baseline on development and validation only (holdout untouched) to establish a new reference.

### Open decisions

1. Option A (add private documents to reach 90) or Option B (corpus-limited, about 73-77 questions).
2. Whether to add public distractor documents (requires new baselines for all models).
3. Whether to supply the original PDFs for the four reconstructed documents.
4. Who authors and reviews the personal questions (dataset owner versus assisted drafting into private files only).
5. Final split sizes after clustering.
6. Non-inferiority margins and the primary metric for future acceptance decisions.
