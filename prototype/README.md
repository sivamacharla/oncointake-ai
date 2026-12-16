# Intake Evidence Lab

An independent AI engineering portfolio prototype inspired by Radical Health's oncology onboarding and record-connection workflow. It is not affiliated with Radical Health. It uses **entirely fictional records** and does not provide diagnosis, clinical recommendations, or treatment decisions.

## Problem
Onboarding quality affects the quality of downstream AI reports. Patients may have incomplete records, inconsistent staging documentation, or pending test results. Instead of treating all fields as equally required or silently guessing, this demo grounds intake in available records and asks only the questions needed to resolve uncertainty.

## Quick start (Python 3.10+; no dependencies or API keys)

    python app.py

Open http://127.0.0.1:8000. Choose Case A (conflicting stage documentation, missing biomarkers) or Case B (pending biomarkers, incomplete treatment history). Expand source citations. Use the retrieval debugger to test queries such as "pathology diagnosis" and "stage". Stop with Ctrl+C.

## Architecture

    Synthetic records → patient-ID metadata filter → BM25 retrieval
       → field-specific evidence selection → conflict/missing checks
       → deterministic grounded summary + exact source citations
       → targeted follow-up questions
       → optional LLM prioritization + strict output validation

The base demo intentionally uses lexical BM25 (not embeddings) and deterministic extractive generation. Records are pre-chunked and labeled by field for transparency. It is a retrieval-augmented intake prototype, not a full clinical or generative RAG system. Optional model-based prioritization exercises the retrieval-to-LLM pipeline without permitting unsupported clinical claims.

## Optional LLM demonstration
Install the OpenAI Python SDK with python -m pip install openai. Set OPENAI_API_KEY through your environment, never commit it. Run:

    python llm_demo.py --case A --model YOUR_AVAILABLE_MODEL

The Responses API receives only fictional unresolved fields with retrieved source snippets. It orders prewritten questions, and the code validates that the output contains exactly the unresolved field IDs with no additions or duplicates. The renderer retains original approved text. This optional path incurs API usage costs; it was not live-run without a key. See https://developers.openai.com/api/docs/guides/text for the API pattern. The base demo does not contact external services.

## Testing

    python -m unittest -v

Tests check patient isolation, retrieval top hits, grounded citations, missing evidence abstention, conflict preservation, pending results, follow-up targeting, unknown case handling, and invalid model output rejection. They use a tiny synthetic corpus; the tests do not establish clinical accuracy, HIPAA compliance, or production security.

## Production evolution
- Replace toy field tags with document parsing, provenance, section-aware chunking; add dense embedding retrieval and a cross-encoder reranker.
- Apply verified patient-level authorization before retrieving records; store consent and audit events. A patient ID filter alone is not authorization.
- Evaluate retrieval recall@k, MRR, evidence attribution precision, contradiction detection, missing-field recall, and onboarding completion rate on appropriately governed data.
- Treat notes as untrusted data; constrain model output, use confidence/error reporting and human review. Resolve clinical conflicts through the patient's healthcare team rather than silently choosing an answer.
- Connect a record ingestion system and use appropriately validated clinical extraction and human review before any patient deployment.

## How to demonstrate in 60 seconds
1. Select case A. Show conflicting staging documents and exact citations.
2. Show the absent biomarker report is marked missing rather than invented.
3. Switch to case B. Show field status and citations change, with no cross-case records.
4. Search a keyword in the debugger. Explain that patient filtering precedes relevance scoring and BM25 is not clinical confidence.
5. Show the automated test results, then discuss hybrid retrieval and a production evaluation plan.
