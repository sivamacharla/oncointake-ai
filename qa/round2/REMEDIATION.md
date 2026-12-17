# QA round 2: remediation report

Independent demonstration on synthetic data only. No clinical validation and no HIPAA compliance are claimed.

The independent QA engineer added 12 edge-case tests (`qa/independent2/test_intake_variants.py`). Seven of them failed. The test file and its log are kept exactly as delivered; CI verifies them against `qa/independent2/SHA256SUMS` before running them. No test expectation was changed.

Baseline: `main` at `c858208` (after QA round 1). The raw outputs are in `qa/round2/before/` and `qa/round2/after/`.

## Results

| Check | Before | After |
|---|---|---|
| New independent variants (`qa/independent2`) | 5 / 12 pass (7 fail) | **12 / 12 pass** |
| Original independent audit (`oncointake_audit.py`) | 28 / 28 | 28 / 28 |
| Original independent integration (`oncointake_integration_audit.py`) | 10 / 10 | 10 / 10 |
| Backend pytest (offline) | 195 passed, 3 skipped | 263 passed, 3 skipped (68 new in `tests/test_round2.py`) |
| Backend model tests (`ONCO_RUN_MODEL_TESTS=1 pytest -m models`) | n/a | 2 passed |
| Frontend vitest | 38 passed | 38 passed |
| Frontend lint / typecheck / build | clean (CI on PR #1) | clean |
| ruff | clean | clean |
| Guardrail cases (evaluation) | 29 / 29 | 29 / 29 (identical outcomes) |
| Seed-data intake (6 patients x 4 strategies, every field's status and values) | reference | 0 differences |

Evaluation framework, same 41 queries, 16 off-topic queries and 6 patients:

| Configuration | Strategy | R@5 before → after | MRR before → after | Held-out off-topic abstained | Answerable false abstentions |
|---|---|---|---|---|---|
| Real models (MiniLM + cross-encoder) | BM25 | 0.7561 → 0.7561 | 0.7195 → 0.7195 | 8/8 → 8/8 | 6 → 6 |
| | Vector | 0.9512 → 0.9512 | 0.8228 → 0.8228 | 8/8 → 8/8 | 0 → 0 |
| | Hybrid | 0.9634 → 0.9634 | 0.8671 → 0.8671 | 8/8 → 8/8 | 0 → 0 |
| | Hybrid + rerank | 0.9878 → 0.9878 | 0.9256 → 0.9256 | 8/8 → 8/8 | 0 → 0 |
| Offline hashing, no reranker | Vector | 0.7683 → 0.7683 | 0.7358 → 0.7358 | 8/8 → 8/8 | 6 → 6 |
| | Hybrid | 0.7927 → 0.7927 | 0.7215 → 0.7215 | 8/8 → 8/8 | 6 → 6 |

Intake accuracy, missing, pending and conflict detection are unchanged for every strategy in both configurations. Only latency moved, by an amount consistent with run-to-run noise (offline BM25 intake mean 1.66 → 1.87 ms).

## Items 1 to 6: extraction

All six fixes are rules over a class of phrasing, not matches on the test sentences. `tests/test_round2.py` checks each one with sentences that do not appear in the QA file, and checks that the patient's own findings are still kept.

### 1. Stages of non-cancer conditions

- **Failure:** "Stage III chronic kidney disease." became the cancer stage "Stage III".
- **Cause:** `STAGE_RE` matched any "stage + numeral" and never looked at what the stage belonged to.
- **Fix** (`onboarding/extract.py`, `_non_oncology_stage`): a stage is dropped when a staged non-cancer condition is named right next to it. That means within four words after it ("Stage 2 pressure injury") or directly before it ("CKD stage 3"), inside the same clause. The list of conditions is fixed: chronic kidney disease or CKD, pressure injury, hypertension, heart failure, COPD, liver fibrosis or cirrhosis, lymphedema and others. A cancer term that comes first wins, so "CKD, stage IIIA non-small cell lung cancer" still gives Stage IIIA.

### 2. Doubt stated after the finding

- **Failure:** "Stage IV remains a possibility." became Stage IV.
- **Cause:** the post-finding uncertainty cues covered "is suspected" and "not confirmed", but not "remains/represents a possibility/concern/consideration". They also missed "appears likely", "is in the differential", "not yet established", and a bare doubt word after the finding ("Stage IV likely.", "Stage II vs III").
- **Fix** (`onboarding/assertions.py`): the post cues are now one pattern, `_UNCERTAIN_POST`. It combines a linking verb (is, was, remains, seems, appears, represents) with a doubt word or noun. A bare doubt word directly after the finding counts only when it ends the clause, so "Stage II, likely to need surgery first" is still Stage II.

### 3. Relatives named after the finding

- **Failure:** "Breast cancer diagnosed in mother." became the patient's diagnosis.
- **Cause:** the family subject was only looked for before the finding.
- **Fix:** `_FAMILY_POST` finds a relative after the finding, within six words and in the same clause:
  - after "in", "of", "for", "affecting" or "among", optionally with his/her/the/a and maternal/paternal;
  - inside parentheses;
  - followed by "only".
- **Kept:** the patient's own findings ("in 2023", "in the patient's tumor") are not affected. Relatives named before the finding were already handled.

### 4. A relative's biomarker result

- **Failure:** "EGFR: positive (mother only)" became the patient's EGFR result.
- **Fix:** each "marker: result" line now passes through the same subject check as items 3 and 4. When the subject is not the patient, the line is skipped.

### 5. Placeholder values

- **Failure:** "EGFR: null" and "EGFR: —" became values.
- **Fix:** `is_placeholder` recognises values that only stand in for a missing one. These include blank, dashes of any kind, "?", null, None (a JSON null), N/A, unknown, TBD, and "[blank]". A placeholder marker line is reported as "not available", the same as "EGFR: unavailable". The same check stops "Pending documents: none" from being read as a pending item, and stops "N/A" from being read as a patient goal.

### 6. Marker names in any case

- **Failure:** "egfr: negative" was not recognised.
- **Fix:** marker names are matched in any case and reported under their canonical name ("EGFR: negative", "PD-L1", "Ki-67").
  - Lower-case "er" and "pr" are ordinary words, so in running text only "ER" and "PR" count. On a "marker: result" line every marker counts in any case.
  - The guardrails use the same matcher (`find_markers`), so a statement "EGFR: negative" citing "egfr: negative" is accepted, and "EGFR: positive" against that evidence is still rejected.

## Items 7 and 8: offline Recall@5 and the six false abstentions

Reproduce with `python ../qa/round2/hashing_gate_analysis.py` from `backend/`. Output: `qa/round2/after/hashing_gate_analysis.json`.

**What changed between 0.8780 and 0.7927.** Round 1 added a calibrated no-answer rule for the hashing embedder: a dense hit counts only if the query shares at least one content word with the patient's records. Running the offline evaluation with that rule off and then on gives:

| Hashing, no reranker | R@5 | MRR | Held-out off-topic queries abstained | Answerable false abstentions |
|---|---|---|---|---|
| Hybrid, rule off | 0.8780 | 0.7691 | 0 / 8 | 0 |
| Hybrid, rule on | 0.7927 | 0.7215 | 8 / 8 | 6 |

The difference is 0.0854 = 3.5 / 41, exactly the recall the rule removed from q12 (0.5), q31, q37 and q39 (1.0 each). The other 35 queries return identical results, because the rule only acts when a query shares no word with the records.

**The six queries.** They are q12, q25, q31, q37, q39 and q41, all paraphrases.

| Query | Shared content words | Sections in the patient's records | Random-order R@5 | Hybrid R@5, rule off | Real-model hybrid R@5 |
|---|---|---|---|---|---|
| q12 "what kind of tumor was found in the chest" | 0 | 12 | 0.417 | 0.5 | 1.0 |
| q25 "inherited gene test" | 0 | 9 | 0.556 | 0.0 | 1.0 |
| q31 "which documents have not arrived yet" | 0 | 5 | 1.000 | 1.0 | 1.0 |
| q37 "how many infusion rounds were given" | 0 | 10 | 0.500 | 1.0 | 1.0 |
| q39 "when are the next scans" | 0 | 10 | 0.500 | 1.0 | 1.0 |
| q41 "is the tumor DNA mismatch-repair proficient" | 0 | 13 | 0.385 | 0.0 | 1.0 |
| Mean | | | 0.560 | 0.583 | 1.0 |

The random-order column is the R@5 of a random ordering of the patient's sections, min(5, N) / N.

- **Why they abstain.** None of the six shares a content word with its patient's records, even after stop-word removal and plural stemming. BM25 therefore finds nothing, and the rule drops the dense candidates. The labelled passages say the same thing in different words:
  - q12: "adenocarcinoma of the right lung" for "tumor found in the chest";
  - q31: "reports to follow" for "documents not arrived";
  - q37: "six cycles of chemoimmunotherapy" for "infusion rounds";
  - q39: "follow-up imaging" for "next scans";
  - q41: "Microsatellite stable (MSS)" for "mismatch-repair proficient".

  Five of the six are therefore vocabulary mismatches. Character trigrams do not bridge them: the closest word in the records scores 0.13–0.38 Jaccard, while off-topic queries score 0–1.0 ("email" appears in one record).
- **q25 is different.** "inherited gene test" against "BRCA1 and BRCA2 testing has been ordered" misses only because the tokenizer stems plurals and not "-ing", so "test" and "testing" are different tokens. `qa/round2/stemming_experiment.py` patches the stemmer in memory to also strip "-ing" and "-ed" (output in `qa/round2/after/stemming_experiment.txt`). On the offline evaluation:
  - hybrid R@5 rises from 0.7927 to 0.8171 and MRR from 0.7215 to 0.7459;
  - vector R@5 rises from 0.7683 to 0.8171;
  - false abstentions fall from 6 to 5;
  - 8/8 held-out off-topic queries are still rejected, and intake accuracy is unchanged.

  It was left out of the first pass because it changes BM25 and the hashing features for every query, and the real-model evaluation and calibration had to be re-run first. It was then applied and re-measured at the user's request; see **Follow-up: -ing / -ed stemming** below.
- **The recall lost was chance-level.** With the rule off, these six averaged R@5 0.583, against 0.560 for a random ordering of the same patients' sections. q31's patient has only five sections, so any top 5 contains the answer.
- **No hashing score separates them from off-topic queries.**
  - Their top-1 cosine is 0.049–0.135; off-topic queries score 0.033–0.209.
  - Their z-score against the patient's other sections is 1.51–1.99; off-topic queries score 1.17–2.64.
  - A cosine floor low enough to keep all six would still answer 14 of the 16 off-topic queries. A z-score floor would still answer 10 of 16.
- **With real models there is no such loss.** MiniLM hybrid retrieves all six (R@5 1.0 each) and still abstains on 8/8 held-out off-topic queries.

**Decision.**

- **The rule stays.** In the offline (lexical) configuration these six questions have no lexical evidence. Answering them would require a synonym list written for these queries, which would be tuning to the test set, or a semantic model, which the real-model configuration already is. Removing the rule would make the offline system return five passages for "weather forecast for the weekend".
- **One change:** when the rule is the reason for a no-answer, the search result now says so. It adds a warning that the query shares no word with the records, that the offline embedder matches words rather than meaning, and that the wording used in the records or a semantic model may find the answer. Before, the only message was the generic "no passage met the relevance threshold".
- **How to read the headline numbers.** The offline R@5 of 0.7927 is the honest number for that configuration. It should not be compared with the real-model 0.9634 as if the two systems were the same.

## Regression checks

- Every field's status and values for the six seed patients under all four strategies are identical before and after (snapshot diff, 0 differences).
- All retrieval, intake and guardrail evaluation metrics are identical; only latency differs.
- The round-1 QA suites pass unchanged, and their checksums still verify.

## Remaining limitations

- **The non-cancer stage list is fixed.** A staged condition missing from `NON_ONCOLOGY_STAGED` (for example a rare grading scale written as "stage") would still be read as a cancer stage. A stage followed by its condition more than four words later, or after a comma, is not linked to it.
- **Assertion cues are lexical windows.** Pre-cues reach 8 words and post-cues 6 words, within one clause; a relative or a doubt word further away is missed. A relative after "in"/"of" is taken as the finding's subject. So "breast cancer discussed in front of her daughter" would be read as family and dropped. That is the conservative direction, because the field then falls back to a follow-up question.
- **Placeholders are a closed list.** A marker line whose whole value is "none" is reported as not available rather than as a result. "none detected" is kept as a value.
- **Lower-case "er" and "pr"** in running prose are not recognised as markers (only on a "marker: result" line or in capitals).
- **Offline paraphrase recall.** The hashing configuration cannot answer questions that share no word with the records (five queries after the stemming follow-up). Use the semantic embedding model for paraphrased questions.
- **The stemmer is crude.** It strips plural endings, "-ing" and "-ed", but does not restore a dropped "e" ("completed" and "complete" stay different) and leaves words of four letters or fewer after the suffix alone. A standard stemmer (Porter or Snowball) was not tried, so as not to pick a stemmer by its score on this evaluation set.
- **Small, author-written test sets.** The 41 queries, 16 off-topic queries, 29 guardrail cases and 68 new regression tests were written alongside the system. They show that the rules generalise beyond the QA sentences, not that they hold on real clinical text.
- **The LLM path is still tested only with mocks.** No live model was called.

## Follow-up: -ing / -ed stemming (applied 2026-12-17)

The tokenizer (`backend/app/retrieval/text.py`) now strips "-ing" and "-ed" after the plural ending, when at least four letters remain. The same tokenizer feeds BM25, the hashing embedder, the offline no-answer rule and the guardrail coverage check. Exactly the rule from `stemming_experiment.py` was applied; no variant was tried against the evaluation set.

What was re-run (outputs in `qa/round2/stemming/`):

- **Calibration** (`scripts/calibrate_retrieval.py`): the rules did not change.
  - hashing-384 keeps the lexical rule; answerable queries kept rose from 85.4% to 87.8%, and Youden's J from 0.729 to 0.753.
  - MiniLM keeps its cosine floor of 0.1898.
  - The cross-encoder still has no floor.
- **Tests:** backend 266 passed and 3 opt-in skipped (3 new tests). All 38 original and 12 new independent QA tests pass. Model tests 2/2, frontend 38, ruff clean.
- **Guardrail cases:** 29/29, with the same decisions. A rejection message now lists the statement's own words ("tolerated", "growing") rather than their stems.

| Configuration | Strategy | R@5 | MRR | nDCG@5 | Held-out off-topic abstained | False abstentions |
|---|---|---|---|---|---|---|
| Real models | BM25 | 0.7561 → 0.7805 | 0.7195 → 0.7439 | 0.7252 → 0.7516 | 8/8 → 8/8 | 6 → 5 |
| | Vector, hybrid, hybrid + rerank | unchanged | unchanged | unchanged | 8/8 | 0 |
| Offline hashing | BM25 | 0.7561 → 0.7805 | 0.7195 → 0.7439 | 0.7252 → 0.7516 | 8/8 → 8/8 | 6 → 5 |
| | Vector | 0.7683 → 0.8171 | 0.7358 → 0.7813 | 0.7293 → 0.7811 | 8/8 → 8/8 | 6 → 5 |
| | Hybrid | 0.7927 → 0.8171 | 0.7215 → 0.7459 | 0.7394 → 0.7657 | 8/8 → 8/8 | 6 → 5 |

Per query (`comparison_vs_round2.txt`):

- **No query got worse** in either configuration.
- **q25 is now answered** by BM25, vector and hybrid (R@5 0 → 1).
- **Offline vector also ranks four other paraphrases better:** q04 R@5 0 → 0.5; q16 0.5 → 1.0; q23 and q28 keep their recall but rank the answer higher.
- **Real-model intake metrics are unchanged.** Offline intake accuracy is unchanged too, but offline vector and hybrid cite one sentence fewer (49 instead of 50 citations checked). ONC-1003's diagnosis is still documented, with two supporting sentences instead of three; "Stage III adenocarcinoma of the sigmoid colon." no longer reaches the diagnosis top-k.
- **The five remaining offline false abstentions** (q12, q31, q37, q39, q41) share no word with the records even after stemming.
  - With the rule off they average R@5 0.700, against 0.560 for a random ordering of their patients' sections.
  - No hashing score separates them from off-topic queries: a cosine floor that kept all five would still answer 15 of 16 off-topic queries, and a z-score floor 11 of 16 (`stemming/hashing_gate_analysis.json`).

## Files changed

- `backend/app/onboarding/assertions.py`: post-finding uncertainty and family cues.
- `backend/app/onboarding/extract.py`: non-cancer stage check, placeholders, marker case and canonical names, subject check on marker lines.
- `backend/app/llm/guardrails.py`: the same marker matcher as extraction.
- `backend/app/retrieval/service.py`: the reason for an offline no-answer.
- `backend/app/retrieval/text.py`: "-ing" / "-ed" stemming (follow-up).
- `backend/app/llm/guardrails.py`: coverage messages name the statement's own words (follow-up).
- `backend/data/eval/retrieval_calibration.json`: re-calibrated after the stemming change; same rules.
- `backend/tests/test_round2.py`: 71 regression tests (68 for the QA items, 3 for the stemming follow-up).
- `qa/independent2/`: the delivered QA files and their checksums.
- `qa/round2/`: this report, the before and after outputs, the analysis script and the stemming experiment.
- `.github/workflows/ci.yml`: runs the new suite after verifying its checksum.
- `.gitattributes`: keeps the new QA files byte-exact.
- `README.md`, `docs/evaluation.md`, `docs/api.md`: limitations, result tables and evaluation notes.
- `eval_results/`: re-run after the stemming follow-up (numbers above).
