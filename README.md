# Highwatch AI — Google Drive RAG System

A minimal, end-to-end Retrieval-Augmented Generation (RAG) service that connects to Google Drive, ingests PDF, Google Docs, DOCX, and TXT files, stores normalized embeddings in FAISS, and answers grounded questions with source citations.

## Architecture

```text
highwatch-rag/
├── connectors/gdrive.py   # Google Drive connector (Service Account or OAuth2) + local folder sync
├── processing/parser.py   # PDF, DOCX, TXT extraction, text normalization, overlapping word chunking
├── embedding/embedder.py  # Batch SentenceTransformers embeddings (all-MiniLM-L6-v2)
├── search/store.py        # FAISS IndexFlatIP vector store + incremental sync (add/update/delete)
├── api/main.py            # FastAPI endpoints: POST /sync-drive, POST /ask, GET /health
├── check.py               # Automated end-to-end self-check + incremental sync verification
└── demo.mp4               # Live API walkthrough (sync + grounded Q&A)
```

### Pipeline Flow
1. **Sync (`POST /sync-drive`)**: Lists non-trashed files from Google Drive (exporting Google Docs as plain text and downloading PDF/DOCX/TXT locally to `data/raw/`), or scans a local directory when `local_dir` is passed.
2. **Process**: Extracts text (gracefully skipping corrupt, encrypted, empty, or unsupported files), cleans whitespace, chunks text into overlapping 180-word segments (35-word overlap), and attaches metadata (`doc_id`, `file_name`, `source="gdrive"`, `modified_time`).
3. **Incremental Index**: Only new or modified documents are re-embedded in batches; deleted files are pruned from the FAISS index (`data/index/faiss.index`) and metadata store (`data/index/store.json`).
4. **Query (`POST /ask`)**: Embeds the query, retrieves the top-K relevant chunks (with optional `source` metadata filtering), passes grounded context to the LLM (Groq `qwen/qwen3.8-27b`), and returns `{"answer": "...", "sources": [...]}`.

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Set `GROQ_API_KEY` in `.env`. For live Google Drive sync, set either:
   - `GOOGLE_SERVICE_ACCOUNT_FILE=service_account.json` (share your Drive folder with the service account email), **or**
   - `GOOGLE_OAUTH_CREDENTIALS_FILE=credentials.json` (first sync opens OAuth consent and caches `token.json`).

3. Start the FastAPI server:
   ```bash
   uvicorn api.main:app --reload
   ```
   Interactive API docs are available at `http://127.0.0.1:8000/docs`.

## API Usage

### Sync Documents
```bash
# Live Google Drive sync (uses GOOGLE_DRIVE_FOLDER_ID or passed folder_id)
curl -X POST http://127.0.0.1:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{"folder_id": "YOUR_DRIVE_FOLDER_ID"}'

# Or sync the included Nimbus sample dataset locally
curl -X POST http://127.0.0.1:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{"local_dir": "nimbus_sample_data/drive_upload"}'
```

### Ask a Question
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is our refund policy?"}'
```

## Sample Queries & Outputs

Verified via `python check.py` against `nimbus_sample_data/`:

1. **Initial Sync**: `15` documents indexed (`37` chunks), `4` edge-case files skipped cleanly (`Board_Minutes_Locked.pdf`, `Corrupt_Report.pdf`, `Empty_Notes.txt`, `Vendor_Agreement_Scanned.pdf`).
2. **Idempotent Re-sync**: `0` added, `0` updated, `0` deleted, `15` unchanged.
3. **Sample Q&A**:

```json
// Query: "What is our refund policy?"
{
  "answer": "Current Refund Policy (Version 2.0, effective 1 April 2026): 14-day refund window from delivery; items must be unused and in original packaging (perishables and gift cards non-refundable); approved refunds processed within 7 working days; no restocking fee.",
  "sources": ["Refund_Policy_2024.pdf", "Refund_Policy.pdf", "Supplier_Email.txt", "Compliance_Policy.docx"]
}
```

```json
// Query: "What is the hotel limit for grade G7 in a Tier 2 city?"
{
  "answer": "The hotel limit for grade G7 in a Tier 2 city is 6,400 INR.",
  "sources": ["Travel_Expense_Policy.pdf"]
}
```

```json
// Query: "What should I do if I lose my laptop?"
{
  "answer": "Report to the IT helpdesk within 2 hours, file a police report within 24 hours if stolen, and escalate immediately to the CISO if severity 1 (IT will lock the account and remotely wipe the device).",
  "sources": ["IT_Security_SOP.txt", "Copy of security steps FINAL(2).txt"]
}
```

```json
// Query: "What is our stock option policy?" (unanswerable)
{
  "answer": "I could not find this information in the synced documents.",
  "sources": []
}
```

4. **Incremental Sync Verification** (after replacing `Refund_Policy.pdf` with Version 3.0, renaming `IT_Security_SOP.txt`, and deleting `Leave_Policy.docx`):
   - Sync delta: `added: 1, updated: 1, deleted: 2, unchanged: 12`
   - Re-querying `"What is our refund policy?"` immediately returns **Version 3.0 (10-day window, effective 1 December 2026)**.

## Verification

```bash
python check.py
```

## Demo Video

A walkthrough of the live FastAPI endpoints (`POST /sync-drive` and `POST /ask`) is included directly in this repository: **[demo.mp4](./demo.mp4)**.
