# API reference

The base path is `/api`. Interactive OpenAPI docs are served at `/api/docs` and the schema at `/api/openapi.json`. The request and response models are in `backend/app/models.py` and `backend/app/api/routes.py`.

## Conventions

- **Errors** always use this shape, whatever the status code:

  ```json
  {"error": {"code": "duplicate_document", "message": "This record is already on file as ONC-1005/referral_letter.txt.", "details": {"duplicate_of": "ONC-1005/referral_letter.txt"}, "request_id": "4f1c2a9b8e7d"}}
  ```

  Request-validation failures return `422 validation_error` with `details.problems` listing each field and reason. Unhandled exceptions return `500 internal_error` without a stack trace, and the request ID is logged.
- **`X-Request-ID`** is echoed back if you send one; otherwise the server generates one. It appears in the structured JSON logs.
- **Patient IDs** must match `^[A-Za-z0-9_-]{1,40}$`. An unknown patient returns `404 patient_not_found`.
- **`strategy`** is one of `bm25`, `vector`, `hybrid` or `hybrid_rerank`. The default is `ONCO_DEFAULT_STRATEGY`.
- Responses carry `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.

## System

### `GET /api/health`
Returns `status` (`ok`, or `degraded` if the vector store is down or a model fell back), `version`, `uptime_s`, and `components`:

- `vector_store`: mode (`embedded` or `server`), target, point count;
- `embedder`: name, kind, dimension, cache hits/misses/batches;
- `reranker`: name, availability, score-cache stats;
- `llm`: provider, whether it is configured, model, calls saved by the cache.

It also returns `knowledge` (patients, documents, chunks, flagged chunks, version), `persistence` (`{"mode": "memory"}`, or `sqlite` with the file path and stored upload, correction and job counts) and `warnings`.

### `GET /api/config`
Returns the strategies, the defaults (`top_k`, `candidate_k`, `rrf_k`, weights, `rerank_limit`, `field_top_k`, chunk size and overlap), `max_upload_bytes`, the model names, `llm_available`, and the six intake fields with their labels.

## Patients and documents

### `GET /api/patients`
`[{patient_id, label, scenario, document_count, chunk_count}]`

### `GET /api/patients/{patient_id}/documents`
`[{doc_id, filename, format, document_type, title, date, facility, pages, chunk_count, source, flags, content_hash, ingested_at}]`

### `POST /api/patients/{patient_id}/documents`
A multipart form with a `file` field (`.pdf`, `.txt` or `.json`).

- **Rejected synchronously** (no job is created): `415 unsupported_type`, `400 empty_document`, `413 document_too_large`, `404 patient_not_found`.
- **Otherwise** the response is `202` with a `Job`. Ingestion runs in the background through the stages `extracting` → `chunking` → `embedding` → `indexing` → `refreshing_intake`.
- **Failures inside the job** are reported in `job.error`: `corrupted_document` (422), `patient_mismatch` (422), `conflicting_metadata` (422: the document states more than one patient ID, in a repeated header key, JSON metadata or a `PATIENT ID:` line anywhere in the text; `details.patient_ids` lists them), `ambiguous_document` (422: duplicate JSON keys), `duplicate_document` (409, with `details.duplicate_of`), `empty_document`, `document_too_large` (extracted text over the limit), or `interrupted` (the service restarted before the job finished; only with persistence on).
- A document that states no patient ID is accepted for the patient it was uploaded to, with a warning and `patient_id_verified: false` on its `DocumentRecord`.

### `GET /api/jobs/{job_id}`
`job_id` is 16 hex characters. The response is:

```json
{"job_id": "…", "kind": "ingest", "status": "running", "stage": "embedding", "progress": 55,
 "stages": [{"stage": "extracting", "ms": 0.4}, {"stage": "chunking", "ms": 0.2}], "result": null, "error": null}
```

`stages` lists the stages that have finished, with their durations. When the job completes, `result` holds `ingest` (document, chunks, flagged chunks, warnings) and `intake_status` (field → status).

## Intake

### `GET /api/patients/{patient_id}/intake?strategy=`
Returns `IntakeResult`:

- `fields[]`: `{field, label, status, record_status, summary, values[], pending_items[], correction, retrieved_chunk_ids}`. Each value is `{value, normalized, citations[]}`, and each citation is `{chunk_id, doc_id, document_type, title, date, section, page_start, page_end, quote}`.
- `conflicts[]`: `{field, label, message, values[]}`
- `quarantined[]`: `{chunk_id, doc_id, title, date, patterns[], text}`
- `follow_up_questions[]`: `{field, reason: missing|pending|conflict, question, citations, origin}`
- `completeness` (`{resolved, total}`), `knowledge_version`, `timings_ms`, `disclaimer`

The result is cached per (patient, strategy, knowledge version). Concurrent identical requests share one build.

### `GET /api/patients/{patient_id}/summary?mode=offline|llm&strategy=`
Returns `GeneratedSummary`:

- `generation_mode`: `deterministic_offline`, `llm` or `deterministic_fallback`
- `provider`, `model`
- `statements[]`: `{field, text, citations, origin}`
- `follow_up_questions[]`
- `guardrails`: `{checked, accepted, rejected[{kind, field, text, reasons}], backfilled}`
- `fallback_reason`: for example `llm_not_configured`, `llm_timeout: …`, `invalid_structured_output: …` or `guardrail_rejections: 3/5`
- `cached`, `latency_ms`, `note`

### `PUT /api/patients/{patient_id}/corrections/{field}`
The body is `{"value": "Stage II", "note": "confirmed by phone"}`; the value must not be blank and is at most 500 characters. Returns the updated `IntakeResult`. The field's `status` becomes `user_confirmed`; `record_status` keeps what the records alone say.

### `DELETE /api/patients/{patient_id}/corrections/{field}`
Returns the updated `IntakeResult`, or `404 correction_not_found`.

## Retrieval debugger

### `POST /api/retrieval/search`
```json
{"patient_id": "ONC-1002", "query": "biomarker panel", "strategy": "hybrid_rerank", "top_k": 5}
```
`query` must be 1–500 non-blank characters, and `top_k` must be between 1 and 50. The response is a `RetrievalResult`:

- `hits[]`: `{rank, score, chunk, stages: {bm25|vector|rrf|rerank: {rank, score}}, duplicate_chunk_ids, pages}`. Chunks with identical text in the same document and section are shown once; the others are listed in `duplicate_chunk_ids` and every page they occur on in `pages`. Hits are retrieval candidates, not confirmed facts.
- `stage_rankings`: the full ranked list from each stage
- `timings_ms`: `bm25_ms`, `embed_query_ms`, `vector_ms`, `fusion_ms`, `rerank_ms`, `total_ms`
- `warnings`, for example "Reranker unavailable: results use RRF order."
- `blocked_cross_patient`: the number of foreign chunks dropped by the post-filter; 0 is expected
- `no_answer`: `true` when no passage passed the relevance thresholds (an off-topic query); `hits` is then empty
  With the offline hashing embedder, a query that shares no word with the patient's records always gets `no_answer`, and `warnings` says so: a reworded question can have an answer the lexical model cannot find.
- `thresholds`: the floors in force (`vector_min_score`, `rerank_min_score`, `vector_rule`: `cosine_floor` or `lexical_overlap`, `source`: `calibration` or `settings`), and `below_threshold`: how many candidates each stage dropped
- `embedder`, `reranker`

### `POST /api/retrieval/compare`
Takes the same body as `/search`; `strategy` is ignored. Returns `{patient_id, query, results: {bm25, vector, hybrid, hybrid_rerank}}`.

## Evaluation

| Endpoint | Description |
|---|---|
| `GET /api/evaluation/results` | The latest `results.json`, or `404 no_evaluation_results` |
| `GET /api/evaluation/results/{retrieval.csv\|intake.csv\|per_query.csv\|results.json}` | File download |
| `POST /api/evaluation/run` | `202` job, or `409 evaluation_running` if one is already in progress. Builds a temporary index (and a temporary Qdrant collection in server mode), measures every strategy, writes the files, and removes the temporary collection |
