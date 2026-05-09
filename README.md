# Smart Document Q&A

A FastAPI-based document question-answering system. Users can upload PDFs or DOCX files, wait for asynchronous indexing, and ask grounded questions over one or many documents with source-backed answers and conversation follow-ups.

## Features

- Upload PDF and DOCX documents through a clean REST API or the `/demo` UI.
- Process documents asynchronously with Celery and Redis so uploads return immediately.
- Extract semantically aware chunks with heading-aware context and paragraph-first splitting.
- Embed `contextual_text` with Sentence Transformers and search using FAISS `IndexFlatIP`.
- Support both single-document and multi-document conversations in the same API and demo UI.
- Answer questions through a single OpenAI-compatible chat client path with automatic local fallback when `OPENAI_API_KEY` is absent.
- Support follow-up questions by rewriting them into standalone retrieval queries.
- Verify grounding by requiring retrieved chunk citations and filtering unsupported answer lines.

## Tech Stack

- API: FastAPI
- Database: SQLAlchemy + Alembic + PostgreSQL
- Background tasks: Celery + Redis
- Vector search: FAISS
- Embeddings: Sentence Transformers (`infgrad/Jasper-Token-Compression-600M`)
- LLM: OpenAI-compatible chat API via `OPENAI_BASE_URL`
- UI: Static HTML/CSS/JavaScript demo

## Architecture

```text
Client (/demo or API consumer)
  -> FastAPI
      -> PostgreSQL for documents, chunks, conversations, FAISS bytes
      -> Redis broker
      -> Celery worker for extraction/chunking/embedding/indexing
      -> OpenAI-compatible LLM endpoint for rewrite + answer generation
```

## Design Decisions

### Why use a single OpenAI-compatible client?

The LLM integration uses one client path for local and hosted modes. If `OPENAI_API_KEY` is present, the app uses OpenAI-compatible hosted mode. If the key is missing, the app automatically falls back to a local OpenAI-compatible endpoint and defaults to the smallest reasoning-capable local model, `qwen3:0.6b`. That keeps the code path single while making local development simpler.

### Why semantic-aware chunking with contextual text?

Retrieval quality matters more than raw chunk count. Each chunk keeps headings attached to the content, preserves paragraph boundaries when possible, and embeds a `contextual_text` representation that includes the heading path and parent context. This improves retrieval without changing the evidence excerpt shown to users.

### Why store uploads and FAISS indexes in PostgreSQL?

The API and worker can run on separate containers or services. Storing original file bytes and serialized indexes in PostgreSQL avoids shared-disk assumptions and keeps the hosted deployment simple.

### Why verify grounding after generation?

The answer step requires line-level citations to retrieved chunk IDs. Post-processing rejects uncited lines and citations outside the retrieved evidence set. If grounding is weak, the API returns a safe no-answer response instead of hallucinating.

## API Overview

- `POST /documents`
- `GET /documents`
- `GET /documents/{document_id}`
- `GET /documents/{document_id}/status`
- `DELETE /documents/{document_id}`
- `POST /documents/{document_id}/questions`
- `POST /questions`
- `GET /conversations/{conversation_id}`
- `POST /conversations/{conversation_id}/questions`
- `GET /health`
- `GET /docs`
- `GET /demo`

## Environment Variables

Copy `.env.example` to `.env`.

### Automatic local fallback

If `OPENAI_API_KEY` is blank or missing, the app switches to local mode automatically.

```env
OPENAI_BASE_URL=
OPENAI_API_KEY=
OPENAI_MODEL=
LOCAL_LLM_BASE_URL=http://host.docker.internal:11434/v1
LOCAL_LLM_API_KEY=local-dev
LOCAL_LLM_MODEL=qwen3:0.6b
```

### Hosted or real OpenAI mode

```env
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=
OPENAI_MODEL=gpt-4.1-mini
```

Everything else can stay the same between modes. You can still override `OPENAI_BASE_URL` and `OPENAI_MODEL` directly if your local server uses a different URL or model name.

### Embedding mode

The default embedder is `infgrad/Jasper-Token-Compression-600M`. The loader enables `trust_remote_code`, uses the model's `query` prompt for query embeddings when supported, and applies a default `EMBEDDING_COMPRESSION_RATIO=0.5` as a quality-first balance between speed and recall.

```env
EMBEDDING_MODEL=infgrad/Jasper-Token-Compression-600M
EMBEDDING_DEVICE=cpu
EMBEDDING_BATCH_SIZE=4
EMBEDDING_TRUST_REMOTE_CODE=true
EMBEDDING_QUERY_PROMPT_NAME=query
EMBEDDING_COMPRESSION_RATIO=0.5
EMBEDDING_TOKENIZER_PADDING_SIDE=left
```

If you change `EMBEDDING_MODEL` after documents have already been indexed, reprocess or re-upload them so FAISS indexes are rebuilt in the new embedding space.

## Local Setup

1. Copy the env file.
   ```bash
   cp .env.example .env
   ```
2. If `OPENAI_API_KEY` is blank, make sure your local OpenAI-compatible LLM server is already running and reachable at `LOCAL_LLM_BASE_URL` or your explicit `OPENAI_BASE_URL` override.
3. Start the stack.
   ```bash
   docker-compose up --build
   ```
4. Open:
   - Demo UI: `http://localhost:8000/demo`
   - Swagger docs: `http://localhost:8000/docs`
   - Health: `http://localhost:8000/health`

## Sample Documents

The repo includes 3 synthetic sample documents under [`sample_docs`](/Users/amar/Documents/hirehub_task_amar/sample_docs). They happen to use recruitment-style content, but the API and UI are designed for general document Q&A:

- `complete_backend_hiring_packet.pdf`
- `candidate_profiles_packet.pdf`
- `interview_policy_and_scorecard.docx`

Suggested questions:

- `What are the must-have skills for this role?`
- `Which candidate best matches the backend engineer role?`
- `Who has Celery and Redis experience?`
- `What happens if system design score is below 3?`
- `What is the offered salary?`

## Example API Calls

Upload a document:

```bash
curl -X POST "http://localhost:8000/documents" \
  -F "file=@sample_docs/complete_backend_hiring_packet.pdf"
```

Check status:

```bash
curl "http://localhost:8000/documents/<document_id>/status"
```

Ask the first question:

```bash
curl -X POST "http://localhost:8000/documents/<document_id>/questions" \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the must-have skills for this role?"}'
```

Ask the first question across multiple documents:

```bash
curl -X POST "http://localhost:8000/questions" \
  -H "Content-Type: application/json" \
  -d '{"question":"Which candidate best matches the role?","document_ids":["<document_id_1>","<document_id_2>"]}'
```

Ask a follow-up:

```bash
curl -X POST "http://localhost:8000/conversations/<conversation_id>/questions" \
  -H "Content-Type: application/json" \
  -d '{"question":"Which of those are mandatory?"}'
```

## Failure Handling

- Unsupported file type: `415 Unsupported file type`
- Oversized file: `413 File too large`
- Corrupt or unreadable document: status becomes `failed`
- Question before document readiness: `409 Document is still processing`
- Weak retrieval or unsupported question: safe grounded no-answer response
- Queue outage: `503 Queue unavailable`
- LLM outage: request fails with a clear `503` message and the UI shows the returned error

## Testing

Run:

```bash
pytest
```

The tests cover semantic chunking, grounding verification, retrieval thresholds, upload and processing flow, multi-document conversation creation, and follow-up handling with retrieval-backed sources.

## Deployment Notes

The app is structured so a hosted evaluator-facing deployment can swap from local fallback to real OpenAI by changing only:

- `OPENAI_BASE_URL`
- `OPENAI_API_KEY`
- `OPENAI_MODEL`

The codebase does not need provider-specific changes for that switch.
