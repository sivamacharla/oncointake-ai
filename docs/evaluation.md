# Evaluation notes

How the numbers in the README were produced, and how to reproduce them.

## Dataset (`backend/data/eval/`)

The author wrote all of it, for this project, on top of the six synthetic patients in `backend/data/synthetic/`. No real data is involved.

| Part | Size | Label |
|---|---|---|
| Retrieval queries | 41: 19 keyword, 18 paraphrase, 4 multi-concept | Relevant `doc_id::SECTION` pairs. A hit counts if any chunk of a relevant section is retrieved; duplicate chunks of one section count once |
| Leakage probes | 7 | Queries aimed at *another* patient's distinctive content. Any hit from a different patient counts as leakage |
| Intake expectations | 6 patients × 6 fields = 36 | Expected status per field, plus expected normalised stage values |
| Guardrail cases | 29 simulated model outputs | `accept` or `reject`: 11 valid, 15 to reject (unsupported claim, invalid or cross-patient citation, injection-following, advice, undisclosed conflict, question about a documented field, malformed question), and 3 **hard** cases to reject whose terms all appear in the cited text but whose claims do not (a term-only checker misses them) |
| No-answer queries | 16 off-topic queries | Gibberish and everyday questions that no record answers. `split: calibration` (8) sets the relevance floors; `split: test` (8) is held out and only used to measure abstention |

The scenarios are built to exercise specific behaviour. ONC-1001 has a stage conflict and no biomarkers. ONC-1002 has pending results. ONC-1003 is fully documented. ONC-1004 has a histology conflict and a prompt-injection message. ONC-1005 has sparse records and a duplicate. ONC-1006 has a treatment contradiction.

## Metrics (`backend/app/evaluation/metrics.py`)

- **P@k / R@k:** the share of the top k that is relevant, and the share of relevant sections found in the top k.
- **MRR:** the mean of 1 / rank of the first relevant hit (0 if none in the top k).
- **nDCG@k:** binary gains with a log2 discount, normalised by the ideal ordering.
- **Hit@1:** the share of queries whose top result is relevant.
- **Latency:** wall-clock time per `retrieve()` call after one warm-up query per strategy. The query-embedding and rerank-score caches are cleared before each strategy, so no strategy benefits from work done by an earlier one.
- **Intake status accuracy:** correct field statuses out of 36.
- **Missing / pending / conflict detection:** precision, recall, F1 and accuracy for each status, treated as a binary label per field.
- **Stage-value accuracy:** the normalised stage values match the labels exactly, including both values of a conflict.
- **Citation accuracy:** every citation in every intake field quotes text that appears verbatim in the cited chunk, and that chunk belongs to the same patient.
- **Deterministic unsupported-claim rate:** offline summary statements that fail the same guardrail checks used for model output.
- **Guardrail rejection precision and recall:** "positive" means the case should be rejected.
- **No-answer abstention rate:** the share of held-out off-topic queries that return no hits (`no_answer: true`). **Answerable false abstentions:** labelled queries that returned no hits. The floors come from `scripts/calibrate_retrieval.py`, which picks a rule per model by Youden's J on the answerable queries and the calibration half; it never sees the test half.
- **Ranked lists are de-duplicated** before scoring, and k must be at least 1, so P@k, R@k, MRR and nDCG@k stay within 0–1.

## Reproduce

```powershell
cd backend
.venv\Scripts\python scripts\run_eval.py                                   # real models → ../eval_results
.venv\Scripts\python scripts\run_eval.py --embedding-backend hashing --no-reranker --out ..\eval_results\offline_hashing
```

You can also use **Run evaluation** in the dashboard, or `POST /api/evaluation/run`. Either builds a separate temporary index, writes `results.json` plus three CSV files, and leaves the live index untouched.

## Checks that the numbers are stable

- **Docker, Linux, Qdrant server mode.** The run inside the Compose stack on 2026-12-16 used Python 3.12.16, Linux under WSL2, and the Qdrant 1.20.4 server. It reproduced the host's quality metrics exactly (nDCG@5: 0.725, 0.845, 0.877 and 0.921 for BM25, vector, hybrid and hybrid + rerank, and 0 leakage). Latency differed: hybrid + rerank had a median of 128 ms in the container against 86 ms on the Windows host.
- **Code changes after the committed run.** The rerank score cache, the startup warm-up and single-flight intake builds were added after the committed run, and none of them changes a metric:
  - the caches are cleared before each strategy, and each (query, passage) pair occurs once per strategy;
  - the warm-up runs before measurement starts;
  - the evaluation builds intakes one at a time.

  The container run above already used the current code.

## What the results can and cannot support

- They can show how this pipeline behaves on these scenarios, and compare strategies *on this set*.
- They cannot support claims about clinical accuracy, real-world documents, or statistically significant differences between strategies. With 41 queries, one query changes MRR by up to 0.024.
- The guardrail numbers describe hand-written outputs, not a real model's behaviour. No live LLM was evaluated. Since the QA fixes all 29 cases are classified correctly, but the 3 hard cases were known before the coverage check was written, so that is not an unbiased estimate.
- **After the QA fixes (2026-12-16).** Turning the relevance floors off reproduces the earlier real-model retrieval numbers exactly (`qa/after/eval_threshold_ablation_real_models.json`); the floors raised hybrid MRR from 0.862 to 0.867 and hybrid + rerank from 0.907 to 0.926. The offline hashing baseline lost paraphrase recall to its lexical gate (vector MRR 0.783 to 0.736). Intake metrics did not change. The earlier Docker-run check above predates these fixes.
- **After the second QA round (2026-12-17).** The extraction fixes (non-cancer stages, doubt and relatives named after a finding, placeholders, marker case) left every retrieval, intake and guardrail metric unchanged; only latency moved, by run-to-run noise. The offline hashing R@5 drop from 0.878 to 0.793 was traced to six paraphrase queries with no word in common with the records. Their pre-gate recall was at chance level, so the gate was kept (`qa/round2/REMEDIATION.md`, `qa/round2/hashing_gate_analysis.py`). One of the six (q25) missed only because "test" and "testing" were different tokens. The tokenizer now also strips "-ing" and "-ed" (re-calibrated; rules unchanged). That raised BM25 R@5 from 0.756 to 0.780 in both configurations and offline hybrid R@5 from 0.793 to 0.817, with no query worse, 8/8 held-out off-topic queries still rejected, and real-model vector, hybrid and rerank metrics, intake accuracy and guardrail decisions unchanged (`qa/round2/stemming/`).
- **After the third QA round (2026-12-17).** Linking stages to non-cancer conditions by form, the new "retracted" status and value-level checks on biomarker results changed no retrieval, intake or guardrail metric; only latency moved, so the committed `eval_results/` were kept and the re-run is in `qa/round3/after/eval/`. The five remaining offline false abstentions were analysed with both embedders (`qa/round3/false_abstention_analysis.py`). None of them can be recovered offline without semantic knowledge, and MiniLM ranks all five first.
