# Task 16 — Evaluation Corpus

This is an original, public-safe starter corpus for the AI Document Intelligence Platform.

## Contents
- `data/machine_learning_fundamentals.pdf`
- `data/neural_networks_primer.pdf`
- `data/natural_language_processing_basics.pdf`
- `eval/eval_set.json`

Each PDF has exactly three deliberately separated pages. The JSON contains nine answerable questions (three per document). Source page numbers are 1-based PDF page numbers. Essential facts are short literal phrases from the corresponding source page to support the project's deterministic fact-coverage metric.

## Use
1. Copy the three PDFs into the project's `data/` directory.
2. Upload/index them through the application's normal ingestion workflow.
3. Preserve filenames exactly; `eval_set.json` references those names.
4. Confirm all three appear in the indexed-document list.
5. Run the evaluation script only after Task 17 implements it.

No personal resume or private document is included. No unanswerable questions are included in this initial baseline; add those only if the evaluation schema and metrics explicitly support them.

This is a small baseline corpus, not a comprehensive benchmark. The PDFs are original educational material created for this project.

## Evaluation metrics (Task 17)

The evaluation harness (`eval/run_eval.py`) runs every question through the real RAG pipeline and reports three metrics: **Retrieval Hit Rate**, **Answer Fact Coverage**, and **Citation Validity**. Fact coverage supports two matching modes.

### Answer Fact Coverage — matching modes

**Substring mode (default).** Exact, normalized substring matching: both the answer and each `essential_fact` are whitespace-normalized (runs of whitespace collapsed to a single space), stripped, and lowercased, then each fact must appear as a literal substring of the answer. This is the conservative baseline — it never credits a fact unless its exact wording is present, so it undercounts correct answers that paraphrase or reformat the expected phrase.

**Overlap mode (opt-in).** Deterministic content-token overlap. Each fact and the answer are tokenized; stopwords are removed; a light plural normalization (a heuristic, not a true lemmatizer) maps common plurals to a shared stem (for example `categories` → `category`, `values` → `value`). A fact is counted as covered when the fraction of its distinct content tokens that also appear in the answer's content tokens is at least the threshold (default **0.85**). This credits correct answers that reword or reorder the expected phrasing.

### Running the evaluation

Run from the project root. These make live Gemini calls, so trigger them manually:

```
# Substring mode (default, conservative baseline)
.venv\Scripts\python.exe eval\run_eval.py

# Token-overlap mode (opt-in), with the default 0.85 threshold
.venv\Scripts\python.exe eval\run_eval.py --coverage-mode overlap

# Token-overlap mode with an explicit threshold
.venv\Scripts\python.exe eval\run_eval.py --coverage-mode overlap --overlap-threshold 0.85
```

Results are written (git-ignored) to `eval/results/` as timestamped `.md` and `.json` files. The chosen mode and threshold are recorded in each result file so runs are self-describing and reproducible.

### Important limitations

- **Overlap mode can over-credit.** It is bag-of-words set overlap: it ignores word order and does not understand meaning, so an answer that merely contains a fact's content words — in a different arrangement or a different sense — can be scored as covered even when it does not actually state the fact. The plural heuristic can also over-stem (for example `values` → `valu`); this is harmless for matching because the same stemmer is applied to both sides, but it is not a real lemmatizer and will not handle irregular plurals.
- **Neither mode is a true semantic correctness evaluator.** Substring is a conservative lower bound; overlap is a looser upper-leaning estimate. Both are deterministic, offline, and cheap, but neither verifies that an answer is factually correct or faithful to the source — only whether expected wording (substring) or expected content tokens (overlap) are present. A semantic LLM-as-judge scorer is a documented Stretch improvement (Task 17.3), intentionally not implemented here.

### Current baseline

Recorded from a run against the three-document, nine-question corpus:

| Metric | Value |
|---|---|
| Retrieval Hit Rate | 100% (9/9) |
| Citation Validity | 100% (9/9) |
| Answer Fact Coverage — substring (default) | 27.8% |
| Answer Fact Coverage — token-overlap @ 0.85 | 77.8% |

Run configuration: LLM model `gemini-3.5-flash-lite`, embedding model `all-MiniLM-L6-v2`, `top_k` = 5.

The large gap between substring (27.8%) and overlap (77.8%) coverage reflects that the generated answers are largely correct but paraphrase or reformat the benchmark's exact wording — the substring metric undercounts them. Per project policy, the benchmark questions and expected facts are NOT edited to raise the score; the two modes are reported side by side so the baseline stays honest.

## Retrieval relevance datasets (schema v5) and category mapping

The retrieval-only evaluator (`eval/retrieval_baseline.py`) reads a public and a private relevance file. The private file is git-ignored and must never be committed.

| File | Role |
|---|---|
| `eval/relevance_set_public.json`, `eval/relevance_set_private.json` | Frozen schema-v4 baseline (24 questions). Used by every historical report; never edited. **Both files are local only and not in the repository**: the public v4 header describes evidence categories of private questions. |
| `eval/relevance_set_public_v5.json`, `eval/private/relevance_set_private_v5.json` | Schema v5 revision 1 (77 questions). **Historical and superseded**; kept byte-for-byte for traceability and used only as the split pin for revision 2. It still uses the `personal-name` label, so the current validator rejects it. This is intentional: no compatibility shim was added to load an obsolete revision. |
| `eval/relevance_set_public_v5r2.json`, `eval/private/relevance_set_private_v5r2.json` | Schema v5 revision 2. **Active revision.** Generated by `eval/build_relevance_v5.py` from the overlays `eval/relevance_v5r2_public_overlay.json` and `eval/private/relevance_v5r2_private_overlay.json`. Revision 2 was regenerated once after a private wording fix; the public file and public manifest were byte-identical before and after. |
| `eval/split_manifest_public_v5r2.json`, `eval/private/split_manifest_private_v5r2.json` | Fact-cluster split manifests (opaque cluster ids). |

### Category mapping (historical comparisons)

| Version 4 label (historical reports, frozen files) | Version 5 label (current dataset) |
|---|---|
| `benchmark` | `benchmark` |
| `personal-name` | `named-entity` |
| `personal-fact` | `personal-fact` |
| `other-docs` | `other-docs` |
| `out-of-corpus` | `out-of-corpus` |
| (none) | `premise-correction` (new; see below) |

- `named-entity` means the answer is a named entity from the personal document: the person, an organization, institution, project or event. It covers more than the person's own name, which is why the label changed.
- The mapping is also exported as `CATEGORY_MAP_V4_TO_V5` in `eval/retrieval_baseline.py`, recorded in every v5 file header and in every new report (`category_mapping_v4_to_v5`). Locked questions keep their original label in a `v4_category` field and any revised wording in `v4_question`.
- When comparing a v5 run with a historical v4 report, map `personal-name` to `named-entity` before comparing category rows. Questions whose wording changed in v5 (`v4_question` present) are not directly comparable with their historical results.

### Separately scored cases

- **Out-of-corpus** (`expected: refuse`): every chunk is irrelevant; reported as irrelevant@k and top-1 score only. Personal-adjacent out-of-corpus questions stay in this group.
- **Premise-correction** (`expected: correct-premise`, type `false-premise`): the question contains a false premise; the dataset records the evidence that contradicts it and the intended behavior (correct the premise from that evidence). The evaluator measures only whether the correcting evidence is retrieved. These questions are excluded from the answerable aggregates and from the out-of-corpus aggregates, reported in a separate section, and never counted as refusal successes.
- **Multi-part and grouped questions** carry `components` (named lists of grade-2 span ids). **Component retrieval coverage** is reported per component: a component is fully covered only when all its spans are in the top-k retrieved chunks, and a question's retrieval is complete only when every component is fully covered. This is not answer-level component coverage. Markdown reports show counts only.
- **Time-sensitive** questions (`time_sensitive: true`) describe a snapshot of the indexed document version.

### Evaluation scope: retrieval quality only

`eval/retrieval_baseline.py` measures **retrieval quality**. It does not generate answers and does not judge whether any generated answer is correct.

What it measures:

- MRR (strict and lenient) and Recall@K over the retrieved chunks.
- Evidence-span recall@K.
- Component retrieval coverage for multi-part and grouped questions.
- Premise-correction evidence retrieval for O08: whether the chunks containing the correcting evidence are retrieved.
- Ordinary out-of-corpus retrieval behavior: irrelevant chunks in the top K and the uncalibrated top-1 score.

What it does not measure:

- Whether a generated answer is correct, complete or faithful to the evidence.
- Whether a generated answer covers every component of a multi-part question. Full component retrieval coverage only shows the evidence was available.
- Whether a generated answer to O08 actually corrects the false premise. Retrieving the correcting evidence does not prove the answer used it.
- Whether a generated answer to an out-of-corpus question refuses appropriately.

`eval/run_eval.py` is a separate, older answer-level harness. It uses `eval/eval_set.json` (nine public benchmark questions), not the relevance files, so it does not cover components, premise correction or the private questions.

### Limitations and future work

- Answer-level scoring (component coverage in generated answers, premise correction, refusal quality, faithfulness) is future work. It needs an approved scoring method and approved ground truth before it is built; no automatic answer matching or scoring threshold has been introduced for these cases.
- The holdout is not blind: the dataset author wrote and has seen every question.
- Private items are drafts until the dataset owner verifies them (`review_status: draft-pending-owner-verification`). None has been approved.
- Revision 1 cannot be loaded by the current validator (see the file table above); this is documented rather than worked around.

### Split selection and holdout access (Phase 4D)

`eval/retrieval_baseline.py` evaluates exactly one split per run:

| Command option | Questions evaluated |
|---|---|
| (none) | development (default) |
| `--split validation` | validation |
| `--split holdout --allow-holdout` | held-out split; refused without `--allow-holdout` |

- An invalid split name is rejected by the argument parser. `--allow-holdout` together with any split other than `holdout` is an error.
- The split is applied right after the dataset is loaded, before span credits are derived or any query is embedded, so held-out questions never reach a development or validation run.
- Every report records the selection under `split_selection` (split, number selected, total, number excluded per other split) and the Markdown report prints it.
- Version-4 files have no `split` field. Their questions are treated as development (the locked baseline), so the historical default run still evaluates all 24 questions.
- The held-out split is held out, not blind: the dataset author has seen every question.

### Structural validation report (Phase 4D)

`eval/dataset_report.py` reads the active dataset, both split manifests and the production collection (read-only, no model) and writes two reports exclusively (it refuses to overwrite):

```
.venv\Scripts\python.exe eval\dataset_report.py --manifest eval\split_manifest_public_v5r2.json --manifest eval\private\split_manifest_private_v5r2.json --targets eval\split_targets_v5r2.json --public-overlay eval\relevance_v5r2_public_overlay.json --private-overlay eval\private\relevance_v5r2_private_overlay.json --owner-review eval\private\OWNER_REVIEW_private_v5.md --public-out eval\dataset_validation_v5r2.json --private-out eval\private\dataset_validation_v5r2_private.json
```

- The public report holds aggregate counts, public file hashes, the corpus fingerprint, boolean checks and a leak scan of the public files. It holds no private question IDs, text, tags, document names or private file hashes.
- The private report, under `eval/private/`, adds the private file hashes and private-only counts.
- `content_digest` hashes each report without its timestamp and test summary, so two runs over the same inputs give the same digest.
- `structurally_valid` and `owner_approved` are separate. A structurally valid dataset is not an approved dataset, and owner review covers the private questions only. The report never changes a review status and always records `frozen: false`.

### Validation report runs and content digests

| Run | Public report | Private report | Status |
|---|---|---|---|
| First run | `eval/dataset_validation_v5r2.json` | `eval/private/dataset_validation_v5r2_private.json` | **Superseded.** Records `structurally_valid: false` caused by a leak-scanner false positive: two private tag names are ordinary words that also occur in public evidence text. No private data was exposed. Kept unchanged for traceability. |
| Run 2 | `eval/dataset_validation_v5r2_run2.json` | `eval/private/dataset_validation_v5r2_run2_private.json` | **Historical.** First corrected result (`structurally_valid: true`, `owner_approved: false`), produced after the scanner exempted private tag names that occur as whole words in public evidence spans. It records the validation-script hashes from before the private-ID redaction changes. Kept unchanged. |
| Run 3 | `eval/dataset_validation_v5r2_run3.json` | `eval/private/dataset_validation_v5r2_run3_private.json` | **Latest corrected result.** Same active r2 datasets and manifests; records the current validation-script hashes. `structurally_valid: true`, `owner_approved: false`, `frozen: false`; 77 questions, 137 spans, 67 fact clusters, splits 28/25/24, no leakage; 29 of 29 private questions pending owner verification. |

- `content_digest` is computed per report: the SHA-256 (first 16 hex characters) of the report JSON with sorted keys, excluding `generated_at`, `test_summary` and `content_digest`. Everything else contributes, including counts, checks, file hashes, the corpus fingerprint and the hashes of the validation scripts, so a code change to those scripts also changes the digest.
- The public and private reports have different digests. The private report contains the public content plus private file hashes, per-status review counts and private-only counts, so a private-only change changes only the private digest, while a public change changes both. Aggregate counts in the public report include private questions, so a change to a private question's category, type or split also changes the public digest without revealing which question changed.
- Content digests: run 3 (latest) public `46deccd135ce0949`, private `17f81a1baba065b3`; run 2 (historical) public `2e7188b19e9e5e57`, private `c04b8d711dc8f213`; first run (superseded) public `680255b09f6c626c`, private `dbd90a5629794c13`.
- The dataset is not frozen. Structural validity is not owner approval: all 29 private questions are still `draft-pending-owner-verification`.

### Private IDs in error messages

Validation, split, leakage and build errors from `eval/retrieval_baseline.py`, `eval/dataset_splits.py`, `eval/dataset_report.py` and `eval/build_relevance_v5.py` never name private question or evidence IDs. They are replaced with `[private]` (or `[N private]` for a list), while public question IDs stay in the message. Detection is unchanged; only the wording differs.

### Reproducibility limitation

Revision 2 cannot be rebuilt from a fresh clone of the repository, and a sanitized public-only build base would not change that:

- `eval/build_relevance_v5.py` always builds the public and private parts together. Split assignment runs over fact clusters and per-category quotas of all 77 questions, the public file's `counts` header holds combined totals, the build pins splits to both revision-1 parts, and the privacy check reads the private part.
- The corpus fingerprint and span validation read the local Chroma collection, which includes chunks of the private document.
- The required inputs that stay local are the frozen v4 files, the private overlay, the private revision-1 file and the Chroma collection.

What the repository does provide: the committed public r2 dataset, public overlay, public manifest and split targets, plus `eval/dataset_validation_v5r2_run3.json`, which records their SHA-256 hashes and the corpus fingerprint. Anyone can verify that the committed public files match those hashes and validate their structure with `--public-only`. Exact regeneration requires the local private inputs.

### Rebuilding revision 2 (reads the production collection read-only; no model)

```
.venv\Scripts\python.exe eval\build_relevance_v5.py --salt phase4c-relevance-v5-20261112 --public-overlay eval\relevance_v5r2_public_overlay.json --private-overlay eval\private\relevance_v5r2_private_overlay.json --targets eval\split_targets_v5r2.json --public-out <new public file> --private-out <new private file> --pin-public eval\relevance_set_public_v5.json --pin-private eval\private\relevance_set_private_v5.json --unpin O08
```

Splits are pinned to revision 1. Only O08 is unpinned: as a premise-correction case its evidence is the same fact that ML-09 and ML-11 test, so it moved from holdout to validation to stay in their fact cluster.
