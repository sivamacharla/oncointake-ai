# Independent OncoIntake AI QA — 2026-12-16
Reviewed archive commit 64647f88559de21a363171749e9f942edf7e9ee6. Original source unmodified.

## Results
- Original backend: 168 passed, 3 skipped (real embeddings/reranker and live LLM).
- Original frontend: 31 passed; production build and ESLint passed.
- Independent extractor/guardrail/ingestion tests: 11 passed, 17 failed (28 total).
- Independent integration/configuration tests: 3 passed, 7 failed (10 total).
- Total independent: 14 passed, 24 failed; failure count is assertions, not unique bugs. Some cover the same defect at different layers.
- Independent offline evaluation: 41 retrieval queries, hashing-384 (lexical), no reranker. Zero cross-patient hits on the supplied evaluation dataset. Guardrail rejection recall 83.33%, accuracy 89.66%; three known heuristic misses h01/h02/h03. Reproduced data included.
- The existing frontend tests use a simulated DOM; no real-browser end-to-end or load tests were executed. No Docker, external Qdrant, semantic embedding, real cross-encoder, or live LLM validation.

## Run independent regression tests
Copy the two Python files into your backend folder (or run by absolute path while current directory is backend).
Install requirements-dev.txt, then run:
    python oncointake_audit.py
    python oncointake_integration_audit.py
Both suites deliberately assert safer expected behavior; do not change tests just to make them pass. Use only bundled synthetic records. Integration tests use embedded Qdrant and a fake reranker.

## Triage
P0 before recruiter demo:
1. Duplicate conflicting patient metadata: extract.py JSON parser accepts duplicate keys; metadata.py split_header overwrites duplicate keys. Reject ambiguous identity in parser and at ingestion, even when final ID matches route. Identifiers missing from source must be visibly unverified.
2. Onboarding extract.py: classify negated/hypothetical stage, family history, and uncertain diagnosis without marking confirmed; avoid treatment false-positive on negated treatment statements. Track subject, temporality, assertion status and provenance.
3. Guardrails: check_statement currently tests terms independently; rejects neither reversed biomarker value associations nor negated evidence, unsupported vague missing-field statements, incomplete conflict disclosure, or generic unrelated citations. Require field-scoped evidence, value/polarity relation, every conflicting value cited, and exact/extractive fallback on uncertain entailment.
4. engine.py _resolve: any newer value supersedes any pending finding in the same field. Match marker/test and record identity before superseding; unrelated new marker must leave older pending intact.
P1:
5. Unknown or unavailable marker results must remain pending/missing; completed requests not pending.
6. chunking.py chunk_pages dedupes globally by section and text, erasing page provenance and repeated identical segments. Preserve offsets and all page occurrences; dedupe only at document/evidence presentation level.
7. retrieval/service.py and vector_store.py: unrelated query returns results (vector retrieval always top-K); add calibrated abstention/thresholds, not a hardcoded arbitrary score. Zero RRF weight should exclude that ranking. Distinguish retrieval results from confirmed evidence.
8. embeddings.py cache size zero currently means unbounded rather than disabled; define semantics, enforce cache bound and report config.
9. evaluation/metrics.py nDCG can exceed 1 with duplicate ranked IDs; normalize/dedupe and validate rank input.
P2 / scope improvements:
- Replace in-memory document registry, corrections, job state with durable versioned storage before production; source explicitly resets Qdrant on startup. Do not imply persistence.
- Real authorization, consent and audit before any real patient data; current existence check is intentional demo policy.
- Document parsing resource limits before decompression, OCR/scanned PDFs, multiple-page conflicting IDs, extraction fallback, Unicode/abbreviation robustness.
- Frontend non-JSON 2xx response, timeout/cancel, stale patient switch, real browser flows, restart recovery, load and soak testing.
- Validate actual semantic models, reranking, live LLM structured output, fallback, external Qdrant and Docker build. Evaluate held-out records with negation, family history, temporality and duplicate data, not only seeded examples. Never claim clinical validation.
