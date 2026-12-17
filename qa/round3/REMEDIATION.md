# QA round 3: remediation report

Independent demonstration on synthetic data only. No clinical validation and no HIPAA compliance are claimed.

The third QA cycle added 12 edge-case tests (`qa/independent3/test_round3.py`). Four failed. The test file is kept exactly as delivered, and CI checks it against `qa/independent3/SHA256SUMS` before running it. The delivered logs and evaluation output are in `qa/independent3/original_report/`. No test expectation and no evaluation data were changed.

Baseline: `main` at `d62b5f7` (after QA round 2). Raw outputs are in `qa/round3/before/` and `qa/round3/after/`.

## Results

| Check | Before | After |
|---|---|---|
| Round 3 independent tests (`qa/independent3`) | 8 / 12 | **12 / 12** |
| Round 2 independent tests (`qa/independent2`) | 12 / 12 | 12 / 12 |
| Original independent audit and integration (`qa/independent`) | 38 / 38 | 38 / 38 |
| **All independent QA tests** | 58 / 62 | **62 / 62** |
| Backend pytest (offline) | 266 passed, 3 skipped | 311 passed, 3 skipped (45 new in `tests/test_round3.py`) |
| Backend model tests (`ONCO_RUN_MODEL_TESTS=1 pytest -m models`) | 2 passed (round 2) | 2 passed |
| Frontend vitest | 38 passed | 38 passed |
| Frontend lint / typecheck / build | clean | clean |
| ruff | clean | clean |
| Guardrail cases | 29 / 29 | 29 / 29 (identical outcomes) |
| Seed data: every extracted finding, and every field's status and values for 6 patients x 4 strategies | reference | 0 differences |

The evaluation framework was re-run with real models and with the offline hashing configuration. Every retrieval, intake and guardrail number is identical to the baseline. Only latency moved, so the committed `eval_results/` were left as they were; the re-run is in `qa/round3/after/eval/`, and the comparison is in `qa/round3/after/comparison_vs_before.txt`.

| Configuration | Hybrid R@5 | Hybrid + rerank R@5 | Held-out off-topic abstained | Answerable false abstentions (vector / hybrid) |
|---|---|---|---|---|
| Real models | 0.9634 | 0.9878 | 8 / 8 | 0 / 0 |
| Offline hashing | 0.8171 | 0.8171 (no reranker) | 8 / 8 | 5 / 5 |

## Items 1 to 4: assertion handling

### 1. Stages of other conditions

**Failure:** "Stage II acute kidney injury." became the cancer stage "Stage II".

**Cause:** round 2 recognised non-cancer conditions from a fixed list, and "acute kidney injury" was not on it.

**Fix** (`onboarding/extract.py`, `_non_oncology_stage`): conditions are now recognised by the form of the words, not by name:

- **Head nouns:** injury, failure, insufficiency, syndrome, ulcer, sore, wound, hypertension, infection.
- **Word endings:** -itis, -osis, -pathy, -emia, -edema.
- **Organ diseases:** "kidney disease", "liver disease", "Alzheimer's disease".
- **Common abbreviations:** CKD, AKI, ESRD, COPD, CHF, NAFLD, HIV.
- **Named conditions carried over from round 2 that have none of these forms:** emphysema, syphilis, Lyme, labour, Alzheimer's, Parkinson's. Nothing the round-2 list caught is lost.

**Precedence:**

- A cancer word named first still wins.
- Cancer words with those endings are never read as other conditions ("leukemia", "carcinomatosis", "myelofibrosis").
- Nodal findings count as cancer context, so "Mediastinal lymphadenopathy, stage IIIA" keeps Stage IIIA even though "lymphadenopathy" ends in -pathy.
- A bare "Stage IV disease" stays a cancer stage.
- The look-back for "CKD stage 3" now stops at the clause boundary, so "History of CKD; stage IIA." keeps Stage IIA.

### 2. Retracted, withdrawn, corrected and erroneous findings

**Failure:** "Stage IV was entered in error." became Stage IV.

**Fix** (`onboarding/assertions.py`): the assertion classifier has a fifth status, **retracted**, next to affirmed, negated, uncertain and hypothetical. It is checked before uncertainty and negation.

**Cues after the finding:**

- "was entered / documented / charted in error";
- "was retracted / withdrawn / rescinded / invalidated / superseded";
- "was corrected / amended";
- "(retracted)", "(entered in error)", "entered on the wrong patient", "no longer valid".

**Cues before the finding:** "erroneously", "incorrectly", "previously reported as", "originally documented as".

**"Corrected"** counts only for the value that was corrected. "Stage IV was corrected to stage IIIA" keeps IIIA, and "ER: positive (corrected report)" is kept.

**Where it applies:** like every non-affirmed status, a retracted finding never becomes a documented value. This now covers every clinical field:

- diagnosis, stage and treatment received, through the shared classifier;
- "no prior treatment", stage-pending and pending-document statements;
- biomarker results (items 3 and 4);
- the guardrails: a statement that asserts a finding the cited text retracts is rejected.

### 3 and 4. Uncertain or invalidated biomarker results

**Failures:**

- "EGFR: possibly positive" and "EGFR: positive (entered in error)" became documented results.

**Cause:**

- Marker lines were only checked for whose result they were. Their status was never checked, because a negation check would wrongly drop "EGFR: negative" and "EGFR: not detected".

**Fix:**

- **`assess_value`** classifies the result text itself:
  - retracted: "entered in error", "(retracted)";
  - uncertain: possibly, likely, suspected, preliminary, unconfirmed, "?", versus;
  - hypothetical: "if confirmed".
- **Negation is deliberately not checked** here, because "negative" and "not detected" are results.
- **Such lines yield no value.** The field falls back to a follow-up question, as an uncertain stage does.
- **Confirmed results are kept,** including "HER2: equivocal (IHC 2+)", "PD-L1: 50% (TPS)" and "KRAS: wild-type".

### Generalisation checks

`tests/test_round3.py` (45 tests) uses sentences that are not in the QA file, across stage, diagnosis, treatment, pending items and biomarkers. It checks both directions:

- **Excluded as intended:** for example "AKI stage 2", "Stage 3 lymphedema", "Erroneously reported as stage IV", "Completed four cycles of chemotherapy (entered in error)", "KRAS: G12C detected?" and "ROS1: positive, documented in error".
- **Still kept:** for example "Stage IV metastatic disease", "Stage IVB leukemia", "Stage IV was corrected to stage IIIA" (IIIA is kept), "EGFR: not detected" and "HER2: equivocal (IHC 2+)".

## Retrieval: the five remaining false abstentions

Reproduce with `python ../qa/round3/false_abstention_analysis.py` from `backend/`. It loads MiniLM; the output is in `qa/round3/after/false_abstention_analysis.json`.

The table shows where the labelled passage ranks under each embedder, with its cosine score.

| Query | Content words found in the patient's records | Hashing: labelled passage rank (cosine) | MiniLM: rank (cosine) | MiniLM margin over its 0.1898 floor |
|---|---|---|---|---|
| q12 "what kind of tumor was found in the chest" | none of kind, tumor, found, chest | 1 of 12 (0.069) | 1 (0.526) | +0.336 |
| q31 "which documents have not arrived yet" | none of document, arriv, yet | 4 of 5 (−0.068) | 1 (0.200) | **+0.010** |
| q37 "how many infusion rounds were given" | none of many, infusion, round, given | 5 of 10 (0.024) | 1 (0.292) | +0.102 |
| q39 "when are the next scans" | none of next, scan | 2 of 10 (0.078) | 1 (0.401) | +0.211 |
| q41 "is the tumor DNA mismatch-repair proficient" | none of tumor, dna, mismatch, repair, proficient | 10 of 13 (−0.003) | 1 (0.361) | +0.171 |

Off-topic queries for comparison:

- **Hashing:** top cosines are 0.032–0.137.
- **MiniLM:** held-out top cosines are at most 0.166, below the floor. The highest calibration query, about a pharmacy, scores 0.297.

**What this shows:**

- **No word in common.** None of the five shares a content word with its patient's records, even after the round-2 stemming. BM25 therefore returns nothing, and the offline no-answer rule (a dense hit needs one shared word) refuses the query.
- **No partial-word overlap either.** The closest record word to each query word, by character trigrams, is unrelated and scores at most 0.29 Jaccard ("chest" and "test", "repair" and "report", "proficient" and "patient"). A stronger stemmer or fuzzy matching would not connect them.
- **The hashing embedder has no usable signal.** Two of the five labelled passages rank in the top 2, and the others rank 4th, 5th and 10th, at cosines inside the off-topic range.
- **The real-model configuration already answers all five.** MiniLM ranks every labelled passage first, above its calibrated floor, while still rejecting 8 of 8 held-out off-topic queries. q31 clears the floor by only 0.010, so it is the case most likely to flip if the floor is recalibrated.

**Options considered, with measured effects where available:**

| Option | Effect on the five | Effect on no-answer protection | Decision |
|---|---|---|---|
| Turn the offline rule off | Hybrid R@5 0.817 → 0.902 (round-2 follow-up) | 8/8 → 0/8 held-out off-topic rejected | Rejected |
| Replace the rule with a hashing cosine floor | To keep all five, the floor must sit below 0.024 | 15 of 16 off-topic queries would be answered | Rejected |
| Stronger stemming or fuzzy word matching | No query word has a related word in the records | Unchanged | No gain |
| Synonym or abbreviation list (e.g. rounds → cycles, scans → imaging, mismatch repair → microsatellite) | Could recover some or all five | Unknown without new held-out data | **Not done.** The list would be written from these five failing queries, which fits the system to its own test set and would inflate the reported recall. |
| Semantic embedder (the default configuration) | All five rank first; 0 false abstentions | 8/8 held-out off-topic rejected | Already in place |

**Conclusion.**

- **No change was made to retrieval.** The five abstentions are a property of the offline lexical configuration, not a defect that a general rule can remove.
- **Answering reworded questions needs a semantic model,** which the default configuration provides.
- **Offline recall stays 0.8171,** with no-answer protection unchanged.
- **Next step, if offline paraphrase recall matters:** the QA package suggests checking calibration with held-out paraphrases and unrelated queries. A held-out set of reworded questions, written by someone other than the author, would be needed before any synonym list could be measured fairly.

## Remaining limitations

- **Conditions are recognised by form within a few words of the stage.**
  - A condition that has none of the forms above and is not named (for example "Stage 2 thrombocytopenia") is still read as a cancer stage.
  - So is a condition more than four words after the stage, or after a comma ("Stage IV, pancreatitis" keeps Stage IV).
  - A condition named just before the stage wins even across a comma, so "Pancreatitis, stage IV" loses the stage. Nodal findings are the one exception made for this.
  - "Stage 3 lung disease" is read as a cancer stage, because "lung" is a cancer site and a bare "disease" is deliberately not a condition form.
- **Retraction is read within one sentence.** A later document that says an earlier result was entered in error does not cancel the earlier value. Both are kept for the conflict and supersession logic, which does not yet treat retraction notes specially.
- **Retracted and uncertain mentions are dropped, not listed.**
  - The field falls back to a follow-up question, and the passage stays visible in the retrieval debugger.
  - The intake does not show a separate "needs review" list of excluded mentions (the QA notes suggest preserving them for review). That would be a new feature and was left out of this correction cycle.
- **The cue lists are lexical.**
  - A value-level doubt word anywhere in a marker line drops the whole line, even if it refers to something else ("EGFR: negative; prior positive result was entered in error" is dropped). That is the conservative direction.
  - "Preliminary" results are treated as unconfirmed.
- **Offline paraphrase recall** is unchanged, as explained above.
- **The test sets are small and written by the author.** That includes the 45 new tests and the evaluation queries. The LLM path is still tested only with mocks.

## Files changed

- `backend/app/onboarding/assertions.py`: the retracted status, the post- and pre-cues for it, and `assess_value` for reported values.
- `backend/app/onboarding/extract.py`:
  - non-cancer conditions recognised by form;
  - retraction and value checks for biomarkers, pending items and "no prior treatment".
- `backend/app/llm/guardrails.py`: a statement must match a retracted status in the cited text.
- `backend/tests/test_round3.py`: 45 regression tests.
- `qa/independent3/`: the delivered test file, its checksum and the delivered logs.
- `qa/round3/`: this report, before and after outputs, and the false-abstention analysis.
- `.github/workflows/ci.yml` and `.gitattributes`: the new suite runs in CI and is kept byte-exact.
- `README.md` and `docs/evaluation.md`: limitations and evaluation notes.
