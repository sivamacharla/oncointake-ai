OncoIntake update d62b5f77b662830af9584e501f9e3b628becf6ac

Run from backend after installing requirements-dev.txt. Replace PATH with the extracted QA directory.
python PATH/oncointake_audit.py
python PATH/oncointake_integration_audit.py
python PATH/test_intake_variants.py
python PATH/test_round3.py

The original 50 checks pass. The new 12 synthetic tests use isolated ingestion, BM25 and deterministic summaries. Four fail. Keep retracted and uncertain findings out of documented values, preserve the source text for review and link each stage to its condition. Test uncertainty and corrections across fields. Preserve all confirmed controls. See round3.log for exact outputs. No project source edits.

Offline hybrid Recall@5 improved from 79.27% to 81.71% on 41 unchanged questions. Five false abstentions remain (q12, q31, q37, q39, q41). Use held-out paraphrases and unrelated queries to check calibration. Hashing only, no real neural reranker or live LLM. Frontend used previously installed dependencies with matching package lock.
