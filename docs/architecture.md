# Project Architecture

## Project Purpose

Smart Document Q&A is a FastAPI-based retrieval-augmented question-answering system for uploaded PDF and DOCX documents. The product goal is straightforward: upload one or more documents, wait for asynchronous indexing to finish, and ask grounded questions that return source-backed answers instead of free-form chat guesses.

The codebase is organized around two long-lived workflows:

- document ingestion, which converts uploaded files into verified searchable chunks plus a persisted FAISS index
- question answering, which resolves conversation scope, chooses either ordered full-document context or partial retrieval, generates an answer through an OpenAI-compatible LLM path, and verifies that the answer stays grounded in retrieved chunks

This document describes the current system exactly as it exists in the repository today, including real operational quirks and degraded paths.

## High-Level System Overview

At runtime, the system is split into a synchronous API layer and an asynchronous ingestion layer.

- The FastAPI app in `app/main.py` exposes REST endpoints, serves the `/demo` UI, and handles question-answering requests.
- Celery workers in `app/worker/tasks.py` process uploaded documents in the background so uploads can return immediately.
- PostgreSQL stores uploaded file bytes, document metadata, chunk rows, FAISS index bytes, conversations, and messages.
- Redis is used as the Celery broker.
- FAISS provides exact inner-product search over per-document embedding indexes.
- LLM and embedding behavior is config-derived. The repo defaults to local LLM mode unless `OPENAI_API_KEY` is present, while embeddings can use either Hugging Face inference or a local SentenceTransformer path depending on `HF_TOKEN`.

The main product surfaces are:

- `/documents` for upload, listing, inspection, status tracking, and deletion
- `/questions`, `/documents/{id}/questions`, and `/conversations/{id}/questions` for first-turn and follow-up Q&A
- `/conversations/{id}` for replaying a conversation
- `/demo` for the browser-based demo UI
- `/docs` for the OpenAPI surface
- `/health` for operational checks

## Public API Surface

The main request and response shapes live in `app/api/schemas.py`.

- `AskQuestionRequest` accepts `question`, optional `conversation_id`, optional `document_ids`, and `retrieval_mode`
- `FollowUpQuestionRequest` accepts `question` and `retrieval_mode`
- `QuestionResponse` returns `answer`, `conversation_id`, `rewritten_query`, `sources`, `status`, and `retrieval_mode`
- `DocumentStatusResponse` exposes the current ingestion state through `status`, `processing_stage`, `progress_percent`, `chunk_count`, and timestamps

The current routed endpoints are:

- `GET /`
- `GET /health`
- `POST /documents`
- `GET /documents`
- `GET /documents/{document_id}`
- `GET /documents/{document_id}/status`
- `DELETE /documents/{document_id}`
- `POST /questions`
- `POST /documents/{document_id}/questions`
- `POST /conversations/{conversation_id}/questions`
- `GET /conversations/{conversation_id}`
- `GET /demo`
- `GET /docs`

## Runtime Components and Responsibilities

### API service

The FastAPI application is created in `app/main.py`. It is responsible for:

- registering routers from `app/api`
- serving `/demo` and `/static`
- exposing `/docs`
- handling synchronous question-answering requests

Routers are grouped by responsibility:

- `app/api/health.py`: liveness plus current LLM mode/model
- `app/api/documents.py`: upload, list, inspect, status, and delete documents
- `app/api/questions.py`: first-turn and follow-up question endpoints
- `app/api/conversations.py`: replay a conversation and its messages

### Celery worker

The worker task entrypoint is `app/worker/tasks.py`. It delegates to `app/services/document_processor.py`, which runs the ingestion pipeline for one document at a time.

### PostgreSQL

Postgres is the durable source of truth for:

- uploaded file bytes
- document processing state
- verified chunks
- serialized FAISS indexes
- conversation state and assistant/user messages

This design allows the API and worker to stay stateless across deployments.

### Redis

Redis is used as the Celery broker in local Docker, Hugging Face Space, and Railway deployments.

### Model providers

The code supports multiple model paths, but the default path depends on config rather than a fixed provider policy.

- Chat requests always go through `app/services/llm_client.py` and one OpenAI-compatible interface.
- If `OPENAI_API_KEY` is present, the client uses hosted mode first and can retry against the configured local fallback on hosted failure.
- If `OPENAI_API_KEY` is absent, local mode is the primary path and no hosted-first retry path exists.
- Embeddings use Hugging Face inference when `HF_TOKEN` is present and fall back to the local SentenceTransformer path on HF failure.
- If `HF_TOKEN` is absent, embeddings use the local SentenceTransformer path directly.

## Codebase Module Map

### `app/api`

Defines the HTTP surface, request/response schemas, and dependency injection wrappers.

### `app/services`

Contains orchestration logic:

- `app/services/document_service.py`: upload validation, persistence, queueing, and document readiness checks
- `app/services/document_processor.py`: background ingestion pipeline
- `app/services/qa_service.py`: end-to-end Q&A orchestration
- `app/services/llm_client.py`: OpenAI-compatible client with hosted-first plus local-fallback behavior only when a hosted key is configured

### `app/rag`

Contains the document and retrieval pipeline:

- extraction from PDFs and DOCX
- semantic-aware chunking
- post-chunk LLM verification
- document profile generation
- embeddings
- FAISS indexing and search
- query scope routing
- query expansion and HyDE-style broadening
- latency retrieval and quality retrieval
- grounding verification, repair prompting, and extractive fallback answering
- prompts and shared RAG data types

### `app/repositories` and `app/models`

Implements persistence operations and SQLAlchemy entity definitions:

- `app/models/entities.py`
- `app/repositories/documents.py`
- `app/repositories/conversations.py`

### `app/worker`

Defines the Celery app and task entrypoints used by the worker container or process.

## Data Model and Storage Strategy

The main persistent entities live in `app/models/entities.py`.

### `Document`

Stores:

- upload metadata such as filename, content type, and size
- original file bytes in `file_bytes`
- derived document profile fields such as `title`, `summary_text`, `keyphrases`, `entities`, and `section_titles`
- processing state such as `status`, `processing_stage`, `progress_percent`, `error_message`, `celery_task_id`, and lifecycle timestamps

### `DocumentChunk`

Stores the verified searchable units for a document:

- `raw_text` for user-visible excerpts and evidence
- `contextual_text` for embedding and retrieval
- `section_title`, `heading_path`, and `page_number`
- `metadata_json` for semantic chunk metadata, including verification outcome, completed batch info, and source chunk indices
- `prev_chunk_id` and `next_chunk_id` to preserve adjacency after persistence

### `DocumentIndex`

Stores one FAISS index per document:

- serialized bytes in `faiss_index_bytes`
- `embedding_model`
- `dimension`
- ordered `chunk_ids`

The current index implementation in `app/rag/faiss_store.py` uses exact `IndexFlatIP`, not HNSW.

### `Conversation`, `ConversationDocument`, and `Message`

Conversation state is stored separately from document ingestion:

- `Conversation` retains a primary `document_id` anchor for compatibility
- `ConversationDocument` stores the ordered multi-document conversation scope
- `Message` stores user and assistant turns, plus `rewritten_query` and serialized `sources`

This allows a single conversation to span multiple uploaded documents while still replaying the source evidence shown in the UI.

## Ingestion Pipeline

The ingestion pipeline is orchestrated in `app/services/document_processor.py`.

### Conceptual pipeline

The logical ingestion flow is:

1. upload
2. queue
3. extract
4. chunk
5. verify
6. profile
7. embed
8. index
9. persist

### Exposed processing stages

The states visible through `/documents/{id}/status` are driven by `processing_stage`, `status`, and `progress_percent`. The current stage names used by the code are:

- `queued`
- `extracting`
- `chunking`
- `verifying_chunks`
- `embedding`
- `indexing`
- `ready`
- `failed`

The conceptual `profile` and `persist` steps happen inside the worker flow, but they are not exposed as standalone `processing_stage` values.

### Upload and queueing

`POST /documents` is handled by `app/api/documents.py`, which calls `app/services/document_service.py`. The upload service:

- validates file type and size
- stores the document row and file bytes in Postgres
- enqueues a Celery task
- returns `202 Accepted` with `document_id` and `task_id`

### Extraction

`app/rag/extraction.py` converts the uploaded file into a parsed document with typed blocks such as headings, paragraphs, bullets, and table-like content where possible.

### Chunking

`app/rag/chunking.py` builds first-pass semantic chunks. It is structure-aware and tries to keep headings with their content, prefer paragraph boundaries, and avoid splitting coherent local sections when possible.

### Chunk verification

After deterministic chunking, `app/rag/chunk_verification.py` performs LLM-based boundary verification.

Current behavior:

- verification is enabled by default through `chunk_verification_enabled`
- every adjacent chunk boundary is enumerated
- boundaries are batched in groups of up to `chunk_verification_max_windows`
- the verifier returns `merge` or `keep` decisions
- merge decisions are accumulated across completed batches
- if a later batch fails after earlier batches succeeded, the final chunk set is preserved as `verified_partial` instead of discarding earlier merge work

Verification metadata is stored inside `DocumentChunk.metadata_json`, including:

- `verification_status`
- `verification_action`
- `verified_from_chunk_indices`
- `verification_completed_batches`
- optional `verification_reasons`

If verification cannot run before any batch succeeds, ingestion degrades to deterministic chunks with a skipped verification status instead of failing the document.

### Document profiling

`app/rag/document_profile.py` derives lightweight document metadata from the parsed document and verified chunks:

- `summary_text`
- `keyphrases`
- `entities`
- `section_titles`

This profile is later reused for query expansion and query scope routing.

### Embedding and indexing

Embeddings are produced from each chunk's `contextual_text` by `app/rag/embeddings.py`. The result is indexed by `app/rag/faiss_store.py` and persisted through `app/repositories/documents.py`.

Persistence is replace-based per document:

- existing chunks for the document are deleted
- the verified chunks are written back in order
- a fresh FAISS blob is stored
- the document is marked `ready`

## Question-Answering Pipeline

Question-answering is orchestrated by `app/services/qa_service.py`.

### Conversation resolution

The service first resolves:

- which document or documents are in scope
- whether it is creating a new conversation or using an existing one
- whether all scoped documents are `ready`
- whether the stored embeddings are compatible with the current runtime embedder configuration

### Query rewriting

If the conversation already has history, the service rewrites the new user message into a standalone query using the OpenAI-compatible client. If rewriting fails, it falls back to the original user text.

### Query scope routing

`app/rag/query_scope.py` determines whether the question needs:

- `partial_chunks`
- `all_chunks`

It also chooses which selected documents matter to the question. The current router behavior is:

- a heuristic scope pass runs first
- an LLM pass can refine scope using document titles, filenames, summaries, keyphrases, and section titles
- heuristic guardrails can override inconsistent LLM scope decisions, especially when a clearly broad question is narrowed incorrectly or a clearly focused question is widened incorrectly
- if the router or its LLM call fails, the heuristic decision is used

### Evidence loading

If the scope is `all_chunks`, `app/services/qa_service.py` loads all chunks for the routed document set in chunk order and converts them into `SearchHit` objects without vector search.

If the scope is `partial_chunks`, the service uses the retrieval stack described below.

### Answer generation and grounding

The current answer path is:

1. build a primary answer prompt from retrieved evidence
2. generate a raw answer with the OpenAI-compatible client
3. verify citations and supported sentences through `app/rag/grounding.py`
4. if the raw answer is malformed but non-empty, optionally run an answer-repair prompt and verify again
5. if grounded output is still `no_answer`, fall back to the extractive answer builder
6. if no grounded answer survives, return the safe no-answer response

Important current behavior:

- the code no longer performs a separate post-grounding query-alignment pass
- the current fallback switch is based on `grounded_answer.status == "no_answer"`
- broad `all_chunks` questions use the same generation pipeline, but with a full-document prompt variant

### Conversation persistence

The service stores:

- the original user message
- the rewritten query used for retrieval
- the final assistant answer
- serialized source snippets for replay in `/conversations/{id}`

## Retrieval Modes and Decision Flow

The system supports two retrieval modes exposed in the API and `/demo`:

- `latency`
- `quality`

### Shared retrieval preparation

Before either retrieval mode runs, the service may derive alternate retrieval queries using:

- conservative document-aware query expansion
- HyDE-style expansion when first-pass recall appears weak

These steps live in `app/services/qa_service.py` and `app/rag/query_expansion.py`.

### Latency mode

Latency mode uses `app/rag/retrieval.py`:

- embed the query
- search each routed document's FAISS index
- build per-document hits
- fuse hits across the raw query plus alternate queries
- rerank using semantic score plus lightweight structure-aware heuristics

This is the default retrieval mode because it is cheaper and faster.

### Quality mode

Quality mode uses `app/rag/quality_retrieval.py`. It adds:

- LLM-generated query planning
- a larger candidate pool
- evidence judging over candidate chunks
- an optional refined second retrieval pass when the first pool looks weak

This mode only applies to `partial_chunks` questions. If the scope router chooses `all_chunks`, the service bypasses FAISS retrieval and feeds ordered chunk context directly into the answering pipeline.

## Deployment Architecture

### Local Docker stack

`docker-compose.yml` defines the local development stack:

- `api`
- `worker`
- `db`
- `redis`

The API and worker containers both receive `host.docker.internal` access so they can talk to a locally running OpenAI-compatible model server from inside Docker.

### Hugging Face Space

The Hugging Face deployment is documented in `deploy/huggingface-space/README.md`, and the runtime is wired by `deploy/huggingface-space/start-space.sh`.

The current Space design runs everything inside one Docker container:

- Postgres
- Redis
- Ollama
- Celery worker
- FastAPI app

Important current behavior:

- the startup script explicitly blanks `OPENAI_*` values so the Space runs in local LLM mode
- Ollama is started inside the container and exposed through `LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1`
- the Space enables tracing and uses a longer LLM timeout for operational debugging

This deployment is convenient for demos, but it is the most operationally fragile topology in the repo.

### Railway

The Railway deployment guidance is in `deploy/railway/README.md`. It expects separate services for:

- API
- worker
- managed PostgreSQL
- managed Redis

This is the cleaner hosted topology when a multi-service deployment is available.

## Configuration and Fallback Behavior

The runtime configuration lives in `app/core/config.py`.

### Chat / LLM path

The chat client in `app/services/llm_client.py` uses one OpenAI-compatible interface for both hosted and local calls.

Current behavior:

- if `OPENAI_API_KEY` is present, the app uses hosted mode first
- only in that hosted-key case is a local fallback client also constructed
- if the hosted request fails, the client can retry against `LOCAL_LLM_BASE_URL` and `LOCAL_LLM_MODEL`
- if `OPENAI_API_KEY` is absent, local mode becomes the primary path and no hosted-first retry path exists

The effective chat configuration is derived through:

- `effective_openai_base_url`
- `effective_openai_api_key`
- `effective_openai_model`

These values are computed from config rather than copied directly from raw env vars.

### Embedding path

Embedding behavior is split similarly:

- if `HF_TOKEN` is present, the app first tries Hugging Face inference embeddings using `effective_hf_embedding_model`
- if the HF embedding call fails, the app falls back to the local SentenceTransformer path using `embedding_model`
- if `HF_TOKEN` is absent, the local embedding model is used directly

The local embedding path also applies optional runtime settings such as:

- `embedding_trust_remote_code`
- `embedding_query_prompt_name`
- `embedding_compression_ratio`
- `embedding_tokenizer_padding_side`

### Compatibility guard

The current compatibility check in `app/services/document_service.py` compares `DocumentIndex.embedding_model` against `settings.embedding_model`.

That means the persisted compatibility guard currently tracks the local embedding model setting, even when Hugging Face inference embeddings are enabled. This is a code-accurate behavior and an important operational nuance when swapping embedder configuration.

## Observability and Troubleshooting

### Reading document processing state

Use `GET /documents/{document_id}/status` first. The most useful fields are:

- `status`
- `processing_stage`
- `progress_percent`
- `error_message`
- `task_id`

### LLM tracing

When `llm_trace_enabled` is enabled, `app/services/llm_client.py` emits:

- `[llm-trace]` for successful calls
- `[llm-trace-failure]` for failed calls

These logs include:

- trace label
- model
- endpoint
- fallback flag
- timeout
- prompt and response sizes
- truncated prompt/response bodies

### Chunk verification tracing

When `chunk_verification_trace_enabled` is enabled, `app/rag/chunk_verification.py` emits chunk-verification logs that include:

- chunk count
- boundary count
- batch count
- prompt size per batch
- parsed-decision counts
- merge counts so far

### Common failure patterns

- If ingestion stops during extraction, check parser warnings or empty extracted text.
- If ingestion stops during chunk verification, check chunk-verification trace logs and whether the verifier degraded to a skipped or partial status.
- If ingestion stops during embedding, check HF inference availability, local model loading, and embedder configuration drift.
- If retrieval quality looks wrong, check routed document ids, `all_chunks` versus `partial_chunks`, retrieval mode, and whether the final answer came from grounded generation or the extractive fallback.
- Long-tail timeouts can come from local model latency on large prompts rather than API/router failure. The trace logs and local model server logs are the fastest way to isolate that boundary.

## Known Limitations and Design Tradeoffs

- The system stores one FAISS index per document instead of one large global index. This keeps persistence simple and exact search reliable, but it does not optimize for very large shared corpora.
- FAISS currently uses exact `IndexFlatIP`. That favors retrieval quality over ANN speed and is a good fit for document-scoped indexes, but it is not the most scalable option for large corpora.
- The ingestion pipeline depends on extraction quality. Noisy PDFs can weaken semantic chunking before the verifier runs.
- Chunk verification improves semantic coherence, but it still depends on an available chat model and valid verifier JSON output.
- The Hugging Face Space is the most fragile deployment target because it combines multiple services into one container and relies on an in-container local model process.
- The local fallback architecture is strongest in Docker-based local development, where a real local model server can be supplied explicitly.
- Multi-document conversations are supported, but the schema still retains a primary `document_id` on `Conversation` for backward compatibility in addition to the join table.
- The app is designed for grounded document QA, not open-domain research. It intentionally prefers safe no-answer behavior over unsupported synthesis.
