# Project Architecture

## Project Purpose

Smart Document Q&A is a FastAPI-based retrieval-augmented question-answering system for uploaded PDF and DOCX documents. The product goal is simple for users and reviewers: upload one or more documents, wait for asynchronous indexing to finish, and ask grounded questions that return source-backed answers instead of free-form chat guesses.

The codebase is organized around two long-lived workflows:

- document ingestion, which converts uploaded files into searchable chunks plus a persisted FAISS index
- question answering, which chooses a document scope, retrieves evidence, generates an answer through an OpenAI-compatible LLM path, and verifies that the answer stays grounded in retrieved chunks

This document describes the current system as it exists in the repository today, including real hosted limitations where the runtime can degrade when external model providers are unavailable.

## High-Level System Overview

At runtime, the system is split into a synchronous API layer and an asynchronous ingestion layer.

- The FastAPI app in [app/main.py](/Users/amar/Documents/hirehub_task_amar/app/main.py) exposes REST endpoints, serves the `/demo` UI, and handles question-answering requests.
- Celery workers in [app/worker/tasks.py](/Users/amar/Documents/hirehub_task_amar/app/worker/tasks.py) process uploaded documents in the background so uploads can return immediately.
- PostgreSQL stores uploaded file bytes, document metadata, chunk rows, FAISS index bytes, conversations, and messages.
- Redis is used as the Celery broker.
- FAISS provides exact inner-product search over per-document embedding indexes.
- Embeddings and LLM calls use a hosted-first, local-fallback strategy where possible.

The main product surfaces are:

- `/documents` for upload and status tracking
- `/questions`, `/documents/{id}/questions`, and `/conversations/{id}/questions` for first-turn and follow-up Q&A
- `/conversations/{id}` for replaying a conversation
- `/demo` for the browser-based demo UI
- `/health` for operational checks

## Runtime Components and Responsibilities

### API service

The FastAPI application is created in [app/main.py](/Users/amar/Documents/hirehub_task_amar/app/main.py). It is responsible for:

- registering API routers from `app/api`
- serving `/demo` and static assets from `app/static`
- exposing `/docs` through FastAPI's OpenAPI support
- handling synchronous question-answering requests

Routers are grouped by responsibility:

- [app/api/health.py](/Users/amar/Documents/hirehub_task_amar/app/api/health.py): liveness plus current LLM mode/model
- [app/api/documents.py](/Users/amar/Documents/hirehub_task_amar/app/api/documents.py): upload, list, inspect, status, and delete documents
- [app/api/questions.py](/Users/amar/Documents/hirehub_task_amar/app/api/questions.py): first-turn and follow-up question endpoints
- [app/api/conversations.py](/Users/amar/Documents/hirehub_task_amar/app/api/conversations.py): replay a conversation and its messages

### Celery worker

The worker task entrypoint is [app/worker/tasks.py](/Users/amar/Documents/hirehub_task_amar/app/worker/tasks.py). It delegates to [app/services/document_processor.py](/Users/amar/Documents/hirehub_task_amar/app/services/document_processor.py), which runs the ingestion pipeline for one document at a time.

### PostgreSQL

Postgres is the durable source of truth for:

- uploaded file bytes
- document processing state
- verified chunks
- serialized FAISS indexes
- conversation state and assistant/user messages

This design allows the API and worker to stay stateless across deployments.

### Redis

Redis is used as the Celery broker in both local Docker and hosted deployments.

### Model providers

The code supports multiple model paths:

- hosted OpenAI-compatible chat completions for rewrite, routing, verification, and final answer generation
- hosted Hugging Face inference for embeddings when `HF_TOKEN` is configured
- local OpenAI-compatible LLM fallback for chat requests when hosted chat calls fail and a local server is available
- local SentenceTransformer embedding fallback when hosted embedding calls fail

## Codebase Module Map

### `app/api`

Defines the HTTP surface, request/response schemas, and dependency injection wrappers. Schemas are in [app/api/schemas.py](/Users/amar/Documents/hirehub_task_amar/app/api/schemas.py).

### `app/services`

Contains orchestration logic:

- [app/services/document_service.py](/Users/amar/Documents/hirehub_task_amar/app/services/document_service.py): upload validation, persistence, queueing, and document readiness checks
- [app/services/document_processor.py](/Users/amar/Documents/hirehub_task_amar/app/services/document_processor.py): background ingestion pipeline
- [app/services/qa_service.py](/Users/amar/Documents/hirehub_task_amar/app/services/qa_service.py): end-to-end Q&A orchestration
- [app/services/llm_client.py](/Users/amar/Documents/hirehub_task_amar/app/services/llm_client.py): hosted-first OpenAI-compatible client with local fallback support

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
- fast retrieval and high-quality retrieval
- grounding verification and extractive fallback answering
- prompts and shared RAG data types

### `app/repositories` and `app/models`

Implements persistence operations and SQLAlchemy entity definitions:

- [app/models/entities.py](/Users/amar/Documents/hirehub_task_amar/app/models/entities.py)
- [app/repositories/documents.py](/Users/amar/Documents/hirehub_task_amar/app/repositories/documents.py)
- [app/repositories/conversations.py](/Users/amar/Documents/hirehub_task_amar/app/repositories/conversations.py)

### `app/worker`

Defines the Celery app and task entrypoints used by the worker container or process.

## Data Model and Storage Strategy

The main persistent entities live in [app/models/entities.py](/Users/amar/Documents/hirehub_task_amar/app/models/entities.py).

### `Document`

Stores:

- upload metadata such as filename, content type, and size
- original file bytes in `file_bytes`
- processing state such as `status`, `processing_stage`, `progress_percent`, `error_message`, and timestamps
- derived document profile fields such as `title`, `summary_text`, `keyphrases`, `entities`, and `section_titles`

### `DocumentChunk`

Stores the verified searchable units for a document:

- `raw_text` for user-visible excerpts and evidence
- `contextual_text` for embedding and retrieval
- `section_title`, `heading_path`, and `page_number`
- `metadata_json` for semantic chunk metadata, including verification outcome and original source chunk indices
- `prev_chunk_id` and `next_chunk_id` to preserve adjacency after persistence

### `DocumentIndex`

Stores one FAISS index per document:

- serialized bytes in `faiss_index_bytes`
- `embedding_model`
- `dimension`
- ordered `chunk_ids`

The current index implementation in [app/rag/faiss_store.py](/Users/amar/Documents/hirehub_task_amar/app/rag/faiss_store.py) uses exact `IndexFlatIP`, not HNSW.

### `Conversation`, `ConversationDocument`, and `Message`

Conversation state is stored separately from document ingestion:

- `Conversation` retains a primary `document_id` anchor for compatibility
- `ConversationDocument` stores the ordered multi-document conversation scope
- `Message` stores user and assistant turns, plus `rewritten_query` and serialized `sources`

This allows a single conversation to span multiple uploaded documents while still replaying the source evidence shown in the UI.

## Ingestion Pipeline

The ingestion pipeline is implemented in [app/services/document_processor.py](/Users/amar/Documents/hirehub_task_amar/app/services/document_processor.py). The intended stage order is:

1. `upload`
2. `queue`
3. `extract`
4. `chunk`
5. `verify_chunks`
6. `profile`
7. `embed`
8. `index`
9. `persist`

Operationally, the document state visible through `/documents/{id}/status` is driven by `processing_stage`, `status`, and `progress_percent`.

### Upload and queueing

`POST /documents` is handled by [app/api/documents.py](/Users/amar/Documents/hirehub_task_amar/app/api/documents.py), which calls the upload service. The upload service:

- validates file type and size
- stores the document row and file bytes in Postgres
- enqueues a Celery task
- returns `202 Accepted` with `document_id` and `task_id`

### Extraction

Extraction is performed by [app/rag/extraction.py](/Users/amar/Documents/hirehub_task_amar/app/rag/extraction.py). It converts the uploaded file into a parsed document with typed blocks such as headings, paragraphs, bullets, and table-like content where possible.

### Chunking

[app/rag/chunking.py](/Users/amar/Documents/hirehub_task_amar/app/rag/chunking.py) builds first-pass semantic chunks. It is structure-aware and tries to keep headings with their content, prefer paragraph boundaries, and avoid splitting coherent local sections when possible.

### Chunk verification

After deterministic chunking, [app/rag/chunk_verification.py](/Users/amar/Documents/hirehub_task_amar/app/rag/chunk_verification.py) performs LLM-based boundary verification.

Current behavior:

- verification is enabled by default through `chunk_verification_enabled`
- every adjacent chunk boundary is enumerated
- boundaries are sent in batches of up to `chunk_verification_max_windows`
- the verifier returns `merge` or `keep` decisions
- merged chunks are rebuilt and annotated with verification metadata

Verification metadata is stored inside `DocumentChunk.metadata_json`, including:

- `verification_status`
- `verification_action`
- `verified_from_chunk_indices`
- optional `verification_reasons`

If the verifier cannot run, ingestion continues with deterministic chunks and a skipped verification status instead of failing the document.

### Document profiling

[app/rag/document_profile.py](/Users/amar/Documents/hirehub_task_amar/app/rag/document_profile.py) derives lightweight document metadata from the parsed document and verified chunks:

- `summary_text`
- `keyphrases`
- `entities`
- `section_titles`

This profile is later reused for query expansion and query scope routing.

### Embedding and indexing

Embeddings are produced from each chunk's `contextual_text` by [app/rag/embeddings.py](/Users/amar/Documents/hirehub_task_amar/app/rag/embeddings.py). The result is indexed by [app/rag/faiss_store.py](/Users/amar/Documents/hirehub_task_amar/app/rag/faiss_store.py) and persisted through [app/repositories/documents.py](/Users/amar/Documents/hirehub_task_amar/app/repositories/documents.py).

Persistence is replace-based per document:

- existing chunks for the document are deleted
- the verified chunks are written back in order
- a fresh FAISS blob is stored
- the document is marked `ready`

## Question-Answering Pipeline

Question-answering is orchestrated by [app/services/qa_service.py](/Users/amar/Documents/hirehub_task_amar/app/services/qa_service.py).

### Conversation resolution

The service first resolves:

- which document or documents are in scope
- whether it is creating a new conversation or using an existing one
- whether all scoped documents are `ready`
- whether the stored embeddings are compatible with the current runtime embedder

### Query rewriting

If the conversation already has history, the service rewrites the new user message into a standalone query using the shared OpenAI-compatible client. If rewriting fails, it safely falls back to the original user text.

### Query scope routing

[app/rag/query_scope.py](/Users/amar/Documents/hirehub_task_amar/app/rag/query_scope.py) determines whether the question needs:

- `partial_chunks`
- `all_chunks`

It also chooses which selected documents matter to the question. The router combines:

- a heuristic pass for obvious summary or compare requests
- an LLM pass that can reference document titles, filenames, summaries, keyphrases, and section titles

If the router or its LLM call fails, the heuristic decision is used instead.

### Evidence loading

If the scope is `all_chunks`, [app/services/qa_service.py](/Users/amar/Documents/hirehub_task_amar/app/services/qa_service.py) loads all chunks for the routed document set in chunk order and converts them into `SearchHit` objects without vector search.

If the scope is `partial_chunks`, the service uses the retrieval stack described below.

### Answer generation and grounding

The final answer is generated by the OpenAI-compatible client using a prompt built from retrieved evidence. The raw answer is then passed through [app/rag/grounding.py](/Users/amar/Documents/hirehub_task_amar/app/rag/grounding.py), which:

- parses citations to chunk ids
- rejects uncited or unsupported sentences
- aligns accepted answers to the user query shape
- builds an extractive fallback answer when the model output is weak or malformed

If no grounded answer survives verification, the service returns a safe no-answer response instead of an unsupported claim.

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

These steps live in [app/services/qa_service.py](/Users/amar/Documents/hirehub_task_amar/app/services/qa_service.py) and `app/rag/query_expansion.py`.

### Latency mode

Latency mode uses [app/rag/retrieval.py](/Users/amar/Documents/hirehub_task_amar/app/rag/retrieval.py):

- embed the query
- search each routed document's FAISS index
- build per-document hits
- fuse hits across the raw query plus alternate queries
- rerank using semantic score plus lightweight structure-aware heuristics

This is the default mode because it is cheaper and faster.

### Quality mode

Quality mode uses [app/rag/quality_retrieval.py](/Users/amar/Documents/hirehub_task_amar/app/rag/quality_retrieval.py). It adds:

- an LLM-generated multi-query retrieval plan
- a larger candidate pool
- evidence judging over candidate chunks
- an optional second retrieval pass when the first pool looks weak

This mode is slower and more expensive, but typically improves recall on harder questions.

### Scope-aware override

The retrieval mode only applies to `partial_chunks` questions. If the query scope router chooses `all_chunks`, the service bypasses FAISS retrieval and feeds ordered chunk context directly into the answering pipeline.

## Deployment Architecture

### Local Docker stack

[docker-compose.yml](/Users/amar/Documents/hirehub_task_amar/docker-compose.yml) defines the local development stack:

- `api`
- `worker`
- `db`
- `redis`

The API and worker containers both receive `host.docker.internal` access so they can talk to a locally running OpenAI-compatible LLM server from inside Docker.

### Hugging Face Space

The Hugging Face deployment is documented in [deploy/huggingface-space/README.md](/Users/amar/Documents/hirehub_task_amar/deploy/huggingface-space/README.md). The current Space design runs everything inside one Docker container:

- Postgres
- Redis
- Celery worker
- FastAPI app

This is convenient for a demo deployment, but it is more operationally fragile than the split local or Railway topology.

### Railway

The Railway deployment guidance is in [deploy/railway/README.md](/Users/amar/Documents/hirehub_task_amar/deploy/railway/README.md). It expects separate services for:

- API
- worker
- managed PostgreSQL
- managed Redis

This is the cleaner hosted topology when a multi-service deployment is available.

## Configuration and Fallback Behavior

The runtime configuration lives in [app/core/config.py](/Users/amar/Documents/hirehub_task_amar/app/core/config.py).

### Chat / LLM path

The chat client in [app/services/llm_client.py](/Users/amar/Documents/hirehub_task_amar/app/services/llm_client.py) uses one OpenAI-compatible interface for both hosted and local calls.

Current behavior:

- if `OPENAI_API_KEY` is present, the app uses hosted mode first
- if hosted mode fails and a local fallback is configured, the client retries against the local endpoint
- if no hosted key is present, local mode becomes the primary path

Important operational detail:

- the local fallback is only real if an OpenAI-compatible local model server is actually running at `LOCAL_LLM_BASE_URL`
- in local Docker this can work well
- in hosted environments like Hugging Face Space, configuration alone does not create a local model server process

### Embedding path

Embedding behavior is split similarly:

- if `HF_TOKEN` is present, the app first tries Hugging Face inference embeddings using `HF_EMBEDDING_MODEL`
- if the HF embedding call fails, the app falls back to the local `EMBEDDING_MODEL`
- if `HF_TOKEN` is absent, the local embedding model is used directly

The current persisted index model name is stored per document in `DocumentIndex.embedding_model`, and question-answering requests validate compatibility before searching an existing index.

### Why compatibility checks matter

If a document was indexed with one embedding model and the runtime query embedder changes to a different embedding space or dimension, FAISS search becomes invalid. The service therefore requires re-upload or reprocessing after an embedder change.

## Failure Modes and Troubleshooting

### Reading document processing state

Use `GET /documents/{document_id}/status` first. The most useful fields are:

- `status`
- `processing_stage`
- `progress_percent`
- `error_message`
- `task_id`

Typical stage meanings:

- `queued`: upload is stored but not yet being processed
- `extracting`: the worker is reading file bytes and parsing the document
- `chunking`: deterministic first-pass chunking is running
- `verifying_chunks`: LLM boundary verification is running
- `embedding`: chunk embeddings are being produced
- `indexing`: FAISS serialization and persistence are running
- `ready`: ingestion completed successfully
- `failed`: the worker raised an unrecovered exception

### If ingestion stops during extraction

Look for:

- corrupted PDFs or DOCX files
- parser warnings from the underlying PDF reader
- empty extracted text causing `No readable text found`

### If ingestion stops during chunk verification

Inspect `verification_status` in `DocumentChunk.metadata_json` after persistence, or check worker logs if the document never reaches `ready`.

Common causes:

- hosted chat credits exhausted
- local fallback model server unavailable
- malformed verifier JSON output

When verification cannot run, the current design degrades to deterministic chunks instead of failing the document.

### If ingestion stops during embedding

Common causes:

- Hugging Face inference credits or provider failures
- local embedding model download/runtime problems
- switching embedding models without rebuilding stored indexes

### If retrieval quality looks wrong

Check:

- which documents were routed by the query scope step
- whether the request used `latency` or `quality`
- whether the query was treated as `all_chunks` or `partial_chunks`
- whether the document was indexed with the current embedder
- whether the answer came from grounded model output or the extractive fallback path

### If hosted-vs-local behavior looks inconsistent

The most important distinction is whether the fallback component is merely configured or actually running.

Examples:

- a configured local LLM fallback does not help on a hosted platform unless that platform also runs a reachable local OpenAI-compatible server
- a configured local embedding fallback only works if the local model can actually be loaded within the memory constraints of that runtime

## Known Limitations and Design Tradeoffs

- The system stores one FAISS index per document instead of one large global index. This keeps persistence simple and exact search reliable, but it does not optimize for very large shared corpora.
- FAISS currently uses exact `IndexFlatIP`. That favors retrieval quality over ANN speed and is a good fit for document-scoped indexes, but it is not the most scalable option for large corpora.
- The ingestion pipeline depends on document extraction quality. Noisy PDFs can weaken semantic chunking before the LLM verifier even runs.
- Chunk verification improves semantic coherence, but it still depends on an available chat model and valid verifier JSON output.
- The hosted Hugging Face Space is the most fragile deployment target because it combines multiple services into one container and can degrade when provider credits are exhausted.
- The local fallback architecture is strongest in Docker-based local development, where a real local model server can be supplied explicitly.
- Multi-document conversations are supported, but the conversation schema still retains a primary `document_id` for backward compatibility in addition to the join table.
- The app is designed for grounded document QA, not open-domain research. It intentionally prefers safe no-answer behavior over unsupported synthesis.
