# OncoIntake AI: fixes for the independent QA findings (2026-12-16)

This is an independent demonstration that uses synthetic data only. It is not a clinical tool: there is no clinical validation and no HIPAA claim. Every number below was produced on this machine (Windows 11, 12 logical CPUs, CPU only, Python 3.12.2, Node 24). The raw logs are in `qa/before/` and `qa/after/`.

## Results: before and after

| Suite | Kind | Before | After |
|---|---|---|---|
| Original backend `pytest -q` | offline + mocked | 168 passed, 3 skipped | **195 passed, 3 skipped** (the 168 original tests plus 27 new; see "Changed tests") |
| Independent QA `oncointake_audit.py` (28) | offline | 11 passed, **17 failed** | **28 passed** |
| Independent QA `oncointake_integration_audit.py` (10) | offline (embedded Qdrant, hashing embedder, fake reranker) | 3 passed, **7 failed** | **10 passed** |
| Frontend Vitest | offline, jsdom; fetch mocked with fixtures exported from the real API | 31 passed | **38 passed** (31 original plus 7 new) |
| Frontend lint, typecheck, build; backend ruff | static | clean | clean |
| Real-model tests (`ONCO_RUN_MODEL_TESTS=1 pytest -m models`) | live local models, no network | 2 passed | 2 passed |
| Live LLM test | live API | not run (no API key) | **not run** (no API key) |
| Docker Compose stack (Qdrant server, state volume) | live integration | verified earlier, in-memory only | **verified 2026-12-17**: upload and correction survived `docker compose restart backend` (upload restored as `source: restored`, job record kept; `qa/after/docker_persistence_check.txt`) |

The QA scripts were run exactly as delivered: `python -I ../qa/independent/<file>` from `backend/`. Their SHA-256 sums are pinned in `qa/independent/SHA256SUMS`, and CI now checks them before running both suites.

### RAG evaluation (`scripts/run_eval.py`)

These are real models: all-MiniLM-L6-v2 plus the ms-marco-MiniLM-L-6-v2 reranker, on 41 answerable queries at k = 5.

| Strategy | MRR before → after | R@5 before → after | Off-topic test queries abstained (held out, 8) | False abstentions on answerable queries |
|---|---|---|---|---|
| BM25 | 0.720 → 0.720 | 0.756 → 0.756 | 8/8 | 6 (q12, q25, q31, q37, q39, q41) |
| Vector | 0.823 → 0.823 | 0.951 → 0.951 | 0/8 → **8/8** | 0 |
| Hybrid | 0.862 → 0.867 | 0.951 → 0.963 | 0/8 → **8/8** | 0 |
| Hybrid + rerank | 0.907 → 0.926 | 0.963 → 0.988 | 0/8 → **8/8** | 0 |

Notes on these numbers:
- **BM25's six false abstentions are not new.** Those queries share no words with the record, so BM25 returned nothing for them before the fixes too. They are now labelled as no-answer.
- **Where the gain comes from.** `qa/after/eval_threshold_ablation_real_models.json` reruns the current code with the thresholds off. That run reproduces the old numbers exactly, so the whole ranking gain comes from the calibrated vector floor removing low-similarity candidates before fusion.
- **The sample is small.** It is 41 queries and 8 held-out off-topic queries. Differences of about 0.01 are not meaningful.
- **Intake metrics did not change.** That covers all 36 labelled fields under every strategy.
- **Guardrail cases:** recall went from 0.833 to 1.000, and precision stayed 1.000 (29/29). Caveat: the three hard cases h01–h03 were known before the coverage check was written, so 29/29 is not an unbiased estimate.

**Offline hashing baseline (CI configuration): this is a regression.**
- The hashing embedder cannot separate off-topic queries from paraphrases. Both share no words with the record, and their cosines sit at noise level (−0.11 to 0.08).
- The calibration therefore chose a lexical-overlap gate: a vector hit needs at least one shared word.
- Result: vector MRR fell from 0.783 to 0.736, and paraphrase recall fell from 0.667 to 0.472.
- The 8 held-out off-topic queries now all abstain (8/8).
- The default real-model configuration has no such loss.

## Root causes and fixes

| # | QA tests | Root cause | Fix (files) |
|---|---|---|---|
| 1, 2 | audit 02–06, integration 07 | Extractors turned any sentence that matched a stage or cancer regex into a finding. They ignored negation ("ruled out"), hypotheticals ("if"), uncertainty ("possible", "not confirmed") and who the sentence was about (family). "received" matched without checking for negation. | New `onboarding/assertions.py`, a NegEx/ConText-style classifier: status (affirmed, negated, uncertain or hypothetical), subject (patient, family or other), clause scoping, pseudo-negation masking. Extractors keep only patient-affirmed mentions, skip FAMILY sections, and drop sentence-level uncertainty such as "diagnosis not confirmed". (`onboarding/extract.py`) |
| 3 | audit 11–14, 16 | `check_statement` checked each term separately for presence anywhere in the cited text. There was no marker-to-value relation, no polarity check, and no check that the citation was about the field. Any abstention phrase passed a missing field. Any disclosure word passed a conflict. A statement with no known terms passed outright. | `llm/guardrails.py` now checks in layers: (a) field relevance for each citation; (b) term presence; (c) polarity and subject, using the same assertion rules; (d) marker→result relations; (e) extractive coverage, where at most 25% of content words may be absent from the cited text; (f) missing fields, where every sentence must abstain; (g) conflicts, where every conflicting value must be named. `GuardrailContext` gains `conflict_values`, filled from the intake; the positional signature is unchanged. Questions also get the field-relevance check. |
| 4 | audit 22, 23, integration 04 | `json.loads` keeps the last duplicate key. `split_header` overwrote repeated keys. The service compared only the final ID. "PATIENT ID:" lines on later pages were never checked. | Duplicate JSON keys are rejected (422). A repeated header key with a different value gives `conflicting_metadata`. The service collects IDs from JSON metadata, the header and identity lines anywhere in the body, and more than one is rejected. Documents with no stated ID get `patient_id_verified=false`, a warning, and an "ID not stated" badge in the UI. (`ingestion/extract.py`, `metadata.py`, `service.py`, `models.py`, `App.tsx`) |
| 5 | integration 08 (09 kept) | `_resolve` let any later value in a field supersede any pending item. | Findings carry `subjects` (marker names). A pending item is superseded only when every subject has a later result. A pending panel with no named marker needs a later biomarker report. (`onboarding/engine.py`, `extract.py`) |
| 6 | audit 07, 08, 10 (09 kept) | Any word after "EGFR:" counted as a result. "pending" or "requested" matched even next to "received" or "no … pending". | Findings now have kinds: value, pending, unavailable. Added completed, no-pending and unavailable cues, with per-clause pending detection. Gaps show as "Pending" or "Not available" (engine, `FieldCard.tsx`). "The stage is unknown." still gives no finding (missing), because an original test asserts that. |
| 7 | integration 01 | Vector search always returns the top-k neighbours, so an off-topic query always got passages. | `scripts/calibrate_retrieval.py` fits a floor per model on the calibration half of 16 new off-topic queries plus the answerable queries, choosing the rule by Youden's J. Output: `data/eval/retrieval_calibration.json`. `RetrievalResult` gains `no_answer`, `thresholds` and `below_threshold`; the evaluation reports no-answer on the held-out half. The reranker floor was measured and not adopted, because it rejected 0% of off-topic queries. Settings can override or disable the floors. |
| 8 | audit 24, 26 | `chunk_pages` de-duplicated globally by (section, text). Repeated text on another page, and repeated identical spans, were dropped along with their page numbers. | Every span is kept. Identical passages are merged only when shown in retrieval results, as `duplicate_chunk_ids` plus `pages`. Chunk size and overlap are validated. (`ingestion/chunking.py`, `retrieval/service.py`) |
| 9 | integration 02 | A weight of 0 still added that ranking's IDs (score 0) to the fused list. Duplicate IDs in one ranking counted more than once. | A weight of 0 skips the ranking, a negative weight raises, duplicates count once at their best rank, and k > 0 is enforced. Config rejects both weights being 0. (`retrieval/fusion.py`, `config.py`) |
| 10 | integration 03, 10 | `max_size=0` was falsy, so the cache was unbounded. Eviction removed one entry per batch, so a batch could overflow the limit. nDCG counted duplicate relevant IDs twice, giving a value above 1. | 0 disables the cache, a negative size raises, and eviction loops until the cache is within its limit; the same rules apply to the rerank and LLM caches. All metrics de-duplicate the ranked list, and k < 1 raises. (`retrieval/embeddings.py`, `rerank.py`, `llm/generator.py`, `evaluation/metrics.py`) |
| 11 | P2 notes | Everything beyond the seed data lived in memory. Pages of a PDF were extracted before the size check. The frontend accepted non-JSON 2xx responses, had no timeout, and showed stale results after a patient switch. | Optional SQLite state (`ONCO_STATE_DB_PATH`, in `app/persistence.py`): uploads are replayed through the normal pipeline at startup, corrections are restored, and interrupted jobs are marked failed. Compose gets a state volume. PDF extraction stops once the character limit is passed. Frontend: `invalid_response` and `timeout` errors, a job-polling deadline, and a stale-response guard. CI runs the QA suites. |
| 12 | — | — | Seed-data regression snapshot (6 patients × 4 strategies): **0 of 144 intake statuses changed**. Exactly one finding changed kind: ONC-1002 "Regimen details and treatment dates are unavailable." went from pending to unavailable. |

## Changed tests (disclosed)

- **`backend/tests/test_evaluation.py`.** It asserted that h01–h03 *are missed*, to keep the old lexical limit visible. They are now rejected, so I replaced that line with the invariant it protected: every misclassified case appears in `missed`. No other original test was changed.
- **The independent QA files are byte-identical** (checksums above).
- **Frontend fixtures were regenerated** from the real API with the existing `scripts/export_frontend_fixtures.py`. That adds the new fields, and the evaluation fixture had drifted from the committed results. No frontend test expectation changed.

## Regression risks

- **The guardrail coverage check is strict.** Real LLM paraphrases that add words will be rejected more often, and the deterministic quoted summary will be used instead. This has not been measured with a live LLM.
- **Assertion rules are lexical windows.** "cannot be ruled out" → uncertain, and "Father's sister…" → family. But I measured these misses:
  - "No family history of cancer; patient has breast cancer" is handled correctly, yet a long sentence can push the target term outside the 8-word cue window.
  - Temporality is not modelled: "History of … in 2015, now in remission" is affirmed as a current fact.
- **Pending biomarker panels are now stricter.** A panel with no named marker clears only when a later biomarker report arrives.
- **Thresholds are tied to the model.** An embedder that isn't in the calibration file gets no floor (this is logged), which means no no-answer behaviour until `calibrate_retrieval.py` is re-run. With MiniLM, off-topic queries that use medical vocabulary can still pass the floor: calibration query n02 scored 0.297.
- **Persistence is single-process SQLite.** It is not encrypted and has no migrations. Startup re-embeds every stored upload. If a stored upload fails to restore, it is kept and reported as a health warning.

## Remaining limitations

- No live-LLM measurement, no real-browser E2E, and no load or soak tests.
- The assertion and guardrail rules were not evaluated on an independent held-out set. The new regression tests were written by the author.
- No authentication or audit trail, and a single replica only.
- PDF decompression relies on pypdf 7.4's per-stream limit (75 MB). There is no OCR.

## Reproduce (from `backend/`)

```
pytest -q
python -I ../qa/independent/oncointake_audit.py
python -I ../qa/independent/oncointake_integration_audit.py
python scripts/calibrate_retrieval.py            # rewrites data/eval/retrieval_calibration.json
python scripts/run_eval.py                        # real models -> ../eval_results
python scripts/run_eval.py --embedding-backend hashing --no-reranker --out ../eval_results/offline_hashing
cd ../frontend; npm test; npm run lint; npm run typecheck; npm run build
```
