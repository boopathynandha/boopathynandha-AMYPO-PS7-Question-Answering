# Upgrade notes — v2.0.0

## Delivered changes

- Added natural-language SQLite database questions with generated, read-only SQL.
- Added SQL database upload/query UI and `POST /api/v1/sql/ask`.
- Added SQLite authorizer restrictions for writes, schema changes, attach/detach and PRAGMA.
- Enforced one SELECT/WITH statement and a 100-row result cap.
- Removed the RAG fallback that automatically cited the top passage when the model omitted citations.
- Added prompt-injection resistance wording for retrieved context.
- Added lexical overlap boost to vector retrieval.
- Improved index replacement so the previous version is retained until the new version is indexed.
- Reconcile new/changed documents during startup.
- Disabled query logging by default.
- Added optional API key protection for document upload/delete endpoints.
- Clarified that the displayed confidence value is only a retrieval-strength heuristic.
- Updated README, environment example and automated tests.

## Validation performed

- Python syntax/AST parsing passed for all Python source files.
- Five automated tests passed: citation parsing, uncited-answer refusal, SQLite read-only enforcement and SQLite SELECT execution.
- FastAPI app import and route registration passed in the available environment.

## Not verified here

The environment used for this upgrade did not have ChromaDB, Streamlit or Groq installed, and outbound GitHub access was unavailable. Therefore the full Streamlit runtime, live Groq inference, ChromaDB indexing/retrieval, deployed Streamlit URL and end-to-end benchmark were not run. The project still needs a redeploy to update the live app.
