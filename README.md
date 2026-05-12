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
![alt text](docs/architecture.png)
The full architecture, ingestion flow, retrieval modes, deployment topology, configuration behavior, and troubleshooting notes live in [docs/architecture.md](./docs/architecture.md).

Use that document as the deeper source of truth for:

- runtime components and module ownership
- upload -> queue -> extract -> chunk -> verify -> profile -> embed -> index -> persist
- question routing, retrieval, grounding, and fallback behavior
- local Docker, Hugging Face Space, and Railway deployment shapes

## Design Decisions

### Why use a single OpenAI-compatible client?

The LLM integration uses one client path for local and hosted modes. If `OPENAI_API_KEY` is present, the app uses OpenAI-compatible hosted mode. If the key is missing, the app automatically falls back to a local OpenAI-compatible endpoint. The current local default is `Qwen/Qwen3-0.6B`, which keeps the code path single while making local development lighter than a large hosted-class fallback.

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
LOCAL_LLM_BASE_URL=http://host.docker.internal:8000/v1
LOCAL_LLM_API_KEY=local-dev
LOCAL_LLM_MODEL=Qwen/Qwen3-0.6B
RUN_MIGRATIONS_ON_START=true
```

### Hosted or real OpenAI mode

```env
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=
OPENAI_MODEL=gpt-4.1-mini
```

Everything else can stay the same between modes. You can still override `OPENAI_BASE_URL` and `OPENAI_MODEL` directly if your local server uses a different URL or model name.

For the current local fallback, run an OpenAI-compatible local server for `Qwen/Qwen3-0.6B` and point `LOCAL_LLM_BASE_URL` at that server, for example `http://host.docker.internal:8000/v1`.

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

If `HF_TOKEN` is present, embeddings are fetched from Hugging Face Inference Providers instead of loading the embedding model inside the API and worker processes. That is useful for hosted environments with tighter memory limits.

For API-backed embeddings with a different primary model, set:

```env
HF_INFERENCE_PROVIDER=auto
HF_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
```

In that setup, `HF_EMBEDDING_MODEL` is the primary remote embedder and `EMBEDDING_MODEL` remains the local fallback model if the API request fails. The current fallback model is `infgrad/Jasper-Token-Compression-600M`.

If you change `EMBEDDING_MODEL` after documents have already been indexed, reprocess or re-upload them so FAISS indexes are rebuilt in the new embedding space.

### Migration behavior

`RUN_MIGRATIONS_ON_START=true` is the local default so `docker-compose up` works without extra steps. For hosted deployment, set `RUN_MIGRATIONS_ON_START=false` on the API and worker services and let the Railway pre-deploy command run Alembic once per API deployment.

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

The repo includes 4 synthetic sample documents under [`sample_docs`](./sample_docs). They happen to use recruitment-style content, but the API and UI are designed for general document Q&A:

- `Amar_Agnihotri_Resume.pdf`
- `interview_policy_and_scorecard.docx`
- `sample_one_page_resume.pdf`
- `sample_one_page_resume.docx`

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

## Evaluation Snapshot

On May 12, 2026, I ran a live local Docker latency-mode evaluation after ingesting only [`sample_docs/Amar_Agnihotri_Resume.pdf`](./sample_docs/Amar_Agnihotri_Resume.pdf). The run used the local OpenAI-compatible `qwen3:0.6b` model.

Latency report artifact:

- [reports/amar_resume_eval_report_latency_mode_live.json](./reports/amar_resume_eval_report_latency_mode_live.json)

Measured results on the 15-question set:

- `latency` mode retrieval: `13/15` pass (`86.7%`)
- `latency` mode answer quality: `12/15` pass (`80.0%`)
- `latency` mode no-match count: `0`

Remaining non-pass buckets from this run:

- retrieval misses:
  - `q1`: focused retrieval missed the most relevant evidence section for a narrow list-style lookup
  - `q4`: retrieval stayed on adjacent technical/project context instead of the exact field the question was asking for
- answer-quality misses:
  - `q1`: the final answer was incomplete for a field-extraction question
  - `q9`: the final answer anchored on the wrong work item/entity
  - `q13`: the broad summary answer was partially correct but repetitive and missed some key highlights

On May 12, 2026, I also ran a live local Docker quality-mode evaluation on the same fresh [`sample_docs/Amar_Agnihotri_Resume.pdf`](./sample_docs/Amar_Agnihotri_Resume.pdf) ingestion, again using the local OpenAI-compatible `qwen3:0.6b` model.

Quality report artifact:

- [reports/amar_resume_eval_report_quality_mode_live.json](./reports/amar_resume_eval_report_quality_mode_live.json)

Measured results on the 15-question set:

- `quality` mode retrieval: `13/15` pass (`86.7%`)
- `quality` mode answer quality: `12/15` pass (`80.0%`)
- `quality` mode no-match count: `0`

Remaining non-pass buckets from this run:

- retrieval misses:
  - `q4`: retrieval found related technical context but not the exact evidence needed for the requested field
  - `q9`: retrieval was relevant but not specific enough to resolve the requested role/detail confidently
- answer-quality misses:
  - `q9`: the final answer attached to the wrong work item/entity
  - `q10`: the evaluator/judge output could not be parsed cleanly
  - `q12`: the evaluator/judge output could not be parsed cleanly after the broad full-document answer path

## Deployment Notes

The app is structured so a hosted evaluator-facing deployment can swap from local fallback to real OpenAI by changing only:

- `OPENAI_BASE_URL`
- `OPENAI_API_KEY`
- `OPENAI_MODEL`

The codebase does not need provider-specific changes for that switch.

## Live Demo

- Demo: [https://agni512-hirehub-smart-document-qa.hf.space/demo](https://agni512-hirehub-smart-document-qa.hf.space/demo)
- API docs: [https://agni512-hirehub-smart-document-qa.hf.space/docs](https://agni512-hirehub-smart-document-qa.hf.space/docs)
- Health: [https://agni512-hirehub-smart-document-qa.hf.space/health](https://agni512-hirehub-smart-document-qa.hf.space/health)

## Hugging Face Space Deployment

This repo also includes a free-tier Hugging Face Docker Space path that preserves the same application architecture inside one container:

- FastAPI app
- Celery worker
- PostgreSQL
- Redis

The public Space for this submission is:

```text
https://huggingface.co/spaces/agni512/hirehub-smart-document-qa
```

### Hosted configuration

The running Space uses:

```env
APP_ENV=production
DEMO_MODE=true
OPENAI_BASE_URL=https://router.huggingface.co/v1
OPENAI_MODEL=openai/gpt-oss-20b
HF_INFERENCE_PROVIDER=auto
HF_TOKEN=<hugging-face-token-with-inference-permission>
OPENAI_API_KEY=<same token when using the HF router>
HF_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
EMBEDDING_MODEL=infgrad/Jasper-Token-Compression-600M
EMBEDDING_DEVICE=cpu
EMBEDDING_BATCH_SIZE=2
EMBEDDING_TRUST_REMOTE_CODE=true
```

### Space notes

- The Space starts PostgreSQL, Redis, the Celery worker, and the FastAPI API from [`deploy/huggingface-space/start-space.sh`](./deploy/huggingface-space/start-space.sh).
- Uploaded files, chunk metadata, conversations, and serialized FAISS indexes remain stored in PostgreSQL.
- The bundled Space files live in [`deploy/huggingface-space`](./deploy/huggingface-space), and the generated upload bundle is built into [`build/hf-space`](./build/hf-space).
- The hosted Space uses `Qwen/Qwen3-Embedding-8B` through the Hugging Face router for primary embeddings and falls back to a local `infgrad/Jasper-Token-Compression-600M` embedder if the API-backed request is unavailable.

## Railway Deployment

This repo includes Railway-ready service configs:

- API: [`deploy/railway/api.toml`](./deploy/railway/api.toml)
- Worker: [`deploy/railway/worker.toml`](./deploy/railway/worker.toml)
- Notes: [`deploy/railway/README.md`](./deploy/railway/README.md)

### Hosted architecture

- `api` service: FastAPI app, serves `/demo`, `/docs`, and `/health`
- `worker` service: Celery worker
- `db` service: Railway PostgreSQL template
- `redis` service: Railway Redis template

The application already stores uploaded file bytes, chunks, conversations, and serialized FAISS indexes in PostgreSQL, so the API and worker can stay stateless in Railway.

### Railway service setup

1. Create a new Railway project.
2. Add PostgreSQL from the Railway template marketplace.
3. Add Redis from the Railway template marketplace.
4. Add a service from this repository for the API.
5. In the API service settings, set the config-as-code path to `/deploy/railway/api.toml`.
6. Add a second service from this same repository for the worker.
7. In the worker service settings, set the config-as-code path to `/deploy/railway/worker.toml`.

### Required service variables

Set these on both the API and worker services:

```env
APP_ENV=production
DEMO_MODE=true
SERVICE_ROLE=api # set worker on the worker service
DATABASE_URL=<Railway PostgreSQL connection string>
REDIS_URL=<Railway Redis connection string>
OPENAI_API_KEY=<real hosted key>
OPENAI_MODEL=gpt-4.1-mini
OPENAI_BASE_URL=
HF_TOKEN=<hugging-face-token-with-inference-permission>
HF_INFERENCE_PROVIDER=auto
HF_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
RUN_MIGRATIONS_ON_START=true # api only; set false on worker
CELERY_CONCURRENCY=1
EMBEDDING_MODEL=infgrad/Jasper-Token-Compression-600M
EMBEDDING_DEVICE=cpu
EMBEDDING_BATCH_SIZE=4
EMBEDDING_TRUST_REMOTE_CODE=true
EMBEDDING_QUERY_PROMPT_NAME=query
EMBEDDING_COMPRESSION_RATIO=0.5
EMBEDDING_TOKENIZER_PADDING_SIDE=left
```

Notes:

- Railway injects `PORT` automatically. [`scripts/start-api.sh`](./scripts/start-api.sh) now respects that value.
- [`scripts/start-service.sh`](./scripts/start-service.sh) dispatches the image to `api` or `worker` based on `SERVICE_ROLE`.
- [`scripts/predeploy.sh`](./scripts/predeploy.sh) still supports the per-service config-as-code path, but the hosted setup can also rely on `RUN_MIGRATIONS_ON_START=true` for the API service if you deploy both services from the same default image command.
- The worker does not expose an HTTP port and should set `RUN_MIGRATIONS_ON_START=false`.

### Hosted smoke test

After both services are healthy:

1. Open the API public domain.
2. Verify `/health` returns `200`.
3. Open `/docs` and `/demo`.
4. Upload the sample documents from [`sample_docs`](./sample_docs).
5. Verify:
   - document ingestion moves from `queued` to `ready`
   - single-document Q&A works
   - multi-document conversations work
   - `Fast` and `High Quality` modes both answer successfully

### Deployment link

Current live demo: [https://agni512-hirehub-smart-document-qa.hf.space/demo](https://agni512-hirehub-smart-document-qa.hf.space/demo)
