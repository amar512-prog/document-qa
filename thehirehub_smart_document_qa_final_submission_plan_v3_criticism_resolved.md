# Smart Document Q&A System — Final Submission Plan for TheHireHub.ai

## 0. Final Positioning

This plan is intentionally aligned with the exact assignment email.

The project is a **Smart Document Q&A System** for recruitment workflows. It includes:

- A required **FastAPI backend API**.
- A small polished **B2B SaaS-style `/demo` UI** because the email explicitly evaluates product interface thinking, usability, component thinking, and UI judgment.
- **PostgreSQL + SQLAlchemy + Alembic**.
- **Celery + Redis** for asynchronous document processing.
- **FAISS** for vector search.
- **Sentence Transformers** for embeddings.
- **OpenAI API as the default/strict LLM path**.
- Optional **Ollama OpenAI-compatible fallback** only when no OpenAI API key is configured, mainly for free local/demo use.
- Provider diagnostics/bootstrap endpoints for both the LLM and embedder.
- Local model download and caching when API keys are unavailable.
- Three synthetic recruitment-focused sample documents.
- `docker-compose.yml` that starts the full local stack with one command.
- README with setup, API examples, design decisions, demo links, limitations, and failure cases.

The safest interpretation of the assignment is:

```text
Strict assignment mode:
OpenAI SDK/API -> real OpenAI API

Cost-controlled local/free mode:
OpenAI SDK/API -> Ollama OpenAI-compatible endpoint -> local Gemma model
```

Do **not** present the project as “replacing OpenAI with Ollama.” Present it as:

```text
The application uses the OpenAI SDK/API interface as required. The real OpenAI API is the strict/default provider. A local OpenAI-compatible Ollama fallback is available when no OpenAI API key is configured.
```

---

## 1. Requirement-by-Requirement Verification

| Email Requirement | Final Implementation | Status |
|---|---|---:|
| Build an API | FastAPI REST API | ✅ |
| Upload PDFs/DOCX | `POST /documents` with multipart upload | ✅ |
| Process documents for search | Celery task extracts, chunks, embeds, builds FAISS | ✅ |
| Answer questions using document content | Retrieval-augmented answer using retrieved source chunks | ✅ |
| Use retrieved context and an LLM | OpenAI API default, Ollama fallback through OpenAI-compatible API | ✅ |
| Handle follow-up questions | Conversation table + messages + history-aware question rewriting | ✅ |
| FastAPI | Main API framework | ✅ |
| SQLAlchemy + Alembic + MySQL/PostgreSQL | PostgreSQL + SQLAlchemy + Alembic | ✅ |
| Celery + Redis | Redis broker/result backend | ✅ |
| FAISS | Per-document FAISS index | ✅ |
| Sentence Transformers | Local F2LLM/Sentence Transformers embedder | ✅ |
| LLM: OpenAI API | Real OpenAI API in strict/default mode | ✅ |
| `docker-compose.yml` | Starts API, worker, DB, Redis, optional Ollama, bootstrap jobs | ✅ |
| `.env.example` | Includes all required variables and provider modes | ✅ |
| 3 sample documents | Synthetic recruitment documents | ✅ |
| Deployment link | `/demo`, `/docs`, `/health` | ✅ |
| Retrieval quality | Section-aware chunking + normalized FAISS retrieval + sources | ✅ |
| Hallucination control | Strict prompt + no-answer threshold + citations | ✅ |
| Async design | Upload returns immediately, status/progress endpoint | ✅ |
| Failure handling | OpenAI down, Redis down, corrupt doc, no answer, model missing | ✅ |
| API design | Clear typed endpoints, Swagger docs | ✅ |
| Code structure | Modular app layout | ✅ |
| Docker one-command run | `docker-compose up --build` | ✅ |
| README explains decisions | Design Decisions section required | ✅ |
| Clean commit history | Meaningful incremental commits | Process |
| Reply with repo link | GitHub repo + live demo links | Submission |

---

## 2. Critical Adversarial Fixes Applied

This section directly addresses the earlier criticism.

| Criticism | Fix Added |
|---|---|
| “OpenAI API” may not be satisfied by Ollama-compatible endpoint | Real OpenAI is the strict/default LLM path. Ollama is fallback only when no key exists. |
| “What happens when OpenAI is down?” cannot be tested if only Ollama is used | Explicit OpenAI provider failure handling, fallback rules, and `/providers/llm/status`. |
| Hugging Face + Ollama may be slow/unreliable | Hosted demo recommendation now prefers real OpenAI for reliability; Ollama is optional free/local fallback. |
| Plan was over-complex | Core required path is separated from optional enhancements. |
| `docker-compose up` might require manual model pull | Compose includes automatic bootstrap when local fallback is enabled. |
| Swagger-only UI is weak | `/demo` SaaS UI is required in this plan. |
| Static UI may look underbuilt | UI minimum bar now includes document library, status badges, chat panel, source drawer, empty/error states. |
| Sample docs may be decorative | Three substantial synthetic recruitment docs with direct, comparison, follow-up, and no-answer test cases. |
| Multi-document ambiguity | Single-document conversations are required; collection support is optional and documented as future work. |
| Follow-up questions may fail | Add history-aware question rewriting before retrieval. |
| Failure handling must be demonstrable | README must include test cases and UI/API visible failure states. |
| README could become a tech dump | Design Decisions section includes explicit “why” explanations. |

---

## 3. Recommended Deployment Strategy

### 3.1 Best final submission path

For maximum reliability during review:

```text
Hosted demo:
FastAPI + Celery + Redis + PostgreSQL + FAISS + Sentence Transformers + real OpenAI API
```

Use the real OpenAI API for the live deployed demo with strict rate/file limits:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key
OPENAI_MODEL=gpt-4.1-mini
ALLOW_LOCAL_LLM_FALLBACK=false
DEMO_DAILY_QUESTION_LIMIT=25
MAX_UPLOAD_MB=5
TOP_K=4
MAX_CONTEXT_CHARS=4000
```

Why: the evaluator must be able to test the live link immediately. Real OpenAI is more reliable than downloading/loading a multi-GB local model on a free Space.

### 3.2 Free/local fallback path

For local zero-cost operation or a fully free hosted attempt:

```text
OpenAI SDK -> Ollama OpenAI-compatible endpoint -> local Gemma model
```

Use:

```env
LLM_PROVIDER=auto
OPENAI_API_KEY=
ALLOW_LOCAL_LLM_FALLBACK=true
OLLAMA_OPENAI_BASE_URL=http://ollama:11434/v1
OLLAMA_MODEL=gemma4:e2b
```

This mode is useful, but should be described as a **fallback**, not as the primary interpretation of the assignment.

### 3.3 README wording

Use this wording:

```md
The assignment specifies OpenAI API for the LLM layer. The production/default configuration uses the real OpenAI API through the OpenAI SDK.

For local zero-cost development, the same OpenAI-compatible interface can point to Ollama, which runs a local model. This fallback is enabled only when no OpenAI API key is configured and `ALLOW_LOCAL_LLM_FALLBACK=true`.
```

---

## 4. Final Architecture

```text
Browser
  ├── /demo recruitment-focused SaaS UI
  └── /docs FastAPI Swagger UI

FastAPI
  ├── Documents API
  ├── Conversations API
  ├── Questions API
  ├── Provider Diagnostics API
  ├── Health API
  └── Static /demo frontend

Celery Worker
  ├── PDF/DOCX extraction
  ├── section-aware chunking
  ├── Sentence Transformers embeddings
  ├── FAISS index build
  └── DB persistence

PostgreSQL
  ├── documents
  ├── document_chunks
  ├── document_indexes
  ├── conversations
  ├── messages
  └── provider_events

Redis
  └── Celery broker/result backend

LLM Provider Layer
  ├── OpenAI provider: real OpenAI API
  └── Ollama provider: OpenAI-compatible local fallback

Embedding Provider Layer
  └── Sentence Transformers local embedder with first-run cache

FAISS
  ├── IndexFlatIP for assignment-scale exact search
  └── serialized index stored in PostgreSQL
```

---

## 5. Provider Design: LLM + Embedder API Endpoints, Auto-Fallback, Download, Cache

### 5.1 Provider selection rules

#### LLM provider

```text
LLM_PROVIDER=openai
  Always use real OpenAI API.
  If OpenAI fails, return 503 unless fallback is explicitly enabled.

LLM_PROVIDER=ollama
  Always use local Ollama through OpenAI-compatible endpoint.

LLM_PROVIDER=auto
  If a real OPENAI_API_KEY exists, use real OpenAI.
  Else, if ALLOW_LOCAL_LLM_FALLBACK=true, use Ollama.
  Else, fail fast with clear configuration error.
```

A key is considered real only if it is not blank, not a placeholder, and not `ollama`.

#### Embedding provider

The assignment requires **Sentence Transformers**, so local Sentence Transformers is the primary embedding path.

```text
EMBEDDING_PROVIDER=sentence_transformers
  Use local Sentence Transformers.

EMBEDDING_PROVIDER=auto
  Use local Sentence Transformers unless an explicitly configured compatible embedding API is provided.
```

Do not make an external embedding API the main path, because the task explicitly lists Sentence Transformers.

---

### 5.2 Provider API endpoints

These endpoints improve debuggability and make failures visible to reviewers. They must never expose API keys.

```text
GET    /providers
GET    /providers/llm/status
POST   /providers/llm/bootstrap
POST   /providers/llm/test
GET    /providers/embeddings/status
POST   /providers/embeddings/bootstrap
POST   /providers/embeddings/test
GET    /providers/cache
GET    /providers/events
```

#### `GET /providers`

Example:

```json
{
  "llm": {
    "selected_provider": "openai",
    "model": "gpt-4.1-mini",
    "status": "ready",
    "reason": "OPENAI_API_KEY is configured",
    "fallback_available": true
  },
  "embeddings": {
    "selected_provider": "sentence_transformers",
    "model": "codefuse-ai/F2LLM-v2-80M",
    "status": "ready",
    "device": "cpu",
    "dimension": 384,
    "cache_status": "hit"
  }
}
```

#### `POST /providers/llm/bootstrap`

Behavior:

- In OpenAI mode: validates connection with a tiny request or model listing/health check where practical.
- In Ollama mode: starts/uses Ollama and pulls the local model if missing.
- Does not expose secrets.

Example:

```json
{
  "provider": "ollama",
  "model": "gemma4:e2b",
  "status": "ready",
  "action": "model_available_or_downloaded",
  "cache_status": "hit"
}
```

#### `POST /providers/llm/test`

Sends a tiny test prompt through the selected provider.

Example:

```json
{
  "provider": "openai",
  "model": "gpt-4.1-mini",
  "status": "ok",
  "sample": "ready"
}
```

#### `POST /providers/embeddings/bootstrap`

Behavior:

- Loads the Sentence Transformers model.
- First run downloads it into cache.
- Later runs reuse cache.
- Returns detected vector dimension.

Example:

```json
{
  "provider": "sentence_transformers",
  "model": "codefuse-ai/F2LLM-v2-80M",
  "status": "ready",
  "dimension": 384,
  "cache_status": "hit"
}
```

#### `GET /providers/cache`

Example:

```json
{
  "model_cache_dir": "/models",
  "ollama_models": "/models/ollama",
  "hf_home": "/models/huggingface",
  "sentence_transformers_home": "/models/sentence-transformers",
  "torch_home": "/models/torch",
  "faiss_index_cache_items": 8
}
```

---

### 5.3 First-run download behavior

```text
OpenAI key found:
  Do not download local LLM.
  Use OpenAI API.

No OpenAI key and local fallback allowed:
  Start/use Ollama.
  Pull local model if missing.
  Cache it under OLLAMA_MODELS.

Sentence Transformers embedder:
  Load model once.
  First run downloads model into Hugging Face/Sentence Transformers cache.
  Later runs reuse cache when persistent volume exists.
```

Supported bootstrap modes:

```text
BOOTSTRAP_MODE=startup
  Best for docker-compose. Prepare needed providers before accepting traffic.

BOOTSTRAP_MODE=lazy
  Start fast. First request may return 503 model_preparing while bootstrap runs.

BOOTSTRAP_MODE=manual
  Do not auto-download. Reviewer can call provider bootstrap endpoints.
```

Recommended:

```text
Local docker-compose: startup
Hosted OpenAI demo: startup, but no local LLM download because OpenAI key exists
Hugging Face free Ollama demo: lazy or startup, with README warning about cold start
```

---

### 5.4 Cache configuration

```env
MODEL_CACHE_DIR=/models
HF_HOME=/models/huggingface
SENTENCE_TRANSFORMERS_HOME=/models/sentence-transformers
TORCH_HOME=/models/torch
OLLAMA_MODELS=/models/ollama
```

Docker Compose must mount:

```yaml
volumes:
  - model_cache:/models
```

Cache expectations:

```text
Local Docker:
  Named volume persists across compose restarts.

Free Hugging Face Spaces:
  Cache may be lost on rebuild/restart because free disk is non-persistent.

Production:
  Use persistent disk/object storage or real OpenAI API to avoid local LLM download latency.
```

---

## 6. Updated `.env.example`

```env
# ======================
# App
# ======================
APP_ENV=local
APP_NAME=Smart Document QA
DEMO_MODE=true
DEMO_DAILY_QUESTION_LIMIT=25
BOOTSTRAP_MODE=startup

# ======================
# Database
# ======================
DATABASE_URL=postgresql+psycopg://docqa:docqa@db:5432/docqa

# ======================
# Redis / Celery
# ======================
REDIS_URL=redis://redis:6379/0
CELERY_CONCURRENCY=1

# ======================
# LLM Provider
# ======================
# Supported: openai, ollama, auto
# For strict assignment mode, use openai.
LLM_PROVIDER=auto
ALLOW_LOCAL_LLM_FALLBACK=true

# Real OpenAI mode
OPENAI_API_KEY=
OPENAI_BASE_URL=
OPENAI_MODEL=gpt-4.1-mini
OPENAI_TIMEOUT_SECONDS=60

# Ollama OpenAI-compatible fallback
OLLAMA_BASE_URL=http://ollama:11434
OLLAMA_OPENAI_BASE_URL=http://ollama:11434/v1
OLLAMA_MODEL=gemma4:e2b
OLLAMA_KEEP_ALIVE=30m
OLLAMA_NUM_CTX=4096
OLLAMA_NUM_PREDICT=512

# ======================
# Embeddings
# ======================
# Supported: sentence_transformers, auto
EMBEDDING_PROVIDER=sentence_transformers
ALLOW_LOCAL_EMBEDDING_FALLBACK=true
EMBEDDING_MODEL=codefuse-ai/F2LLM-v2-80M
EMBEDDING_DEVICE=cpu
EMBEDDING_BATCH_SIZE=32

# Optional compatible embedding API, not required for assignment path
EMBEDDING_API_URL=
EMBEDDING_API_KEY=

# ======================
# Model Cache
# ======================
MODEL_CACHE_DIR=/models
HF_HOME=/models/huggingface
SENTENCE_TRANSFORMERS_HOME=/models/sentence-transformers
TORCH_HOME=/models/torch
OLLAMA_MODELS=/models/ollama

# ======================
# RAG
# ======================
CHUNK_SIZE=800
CHUNK_OVERLAP=120
TOP_K=4
MAX_CONTEXT_CHARS=5000
MIN_RETRIEVAL_SCORE=0.35

# ======================
# Upload
# ======================
MAX_UPLOAD_MB=15
ALLOWED_EXTENSIONS=.pdf,.docx
```

Strict OpenAI mode:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-real-key
OPENAI_MODEL=gpt-4.1-mini
ALLOW_LOCAL_LLM_FALLBACK=false
```

Local free fallback mode:

```env
LLM_PROVIDER=auto
OPENAI_API_KEY=
ALLOW_LOCAL_LLM_FALLBACK=true
OLLAMA_OPENAI_BASE_URL=http://ollama:11434/v1
OLLAMA_MODEL=gemma4:e2b
```

---

## 7. API Design

### Core endpoints

```text
GET    /
GET    /demo
GET    /docs
GET    /health

POST   /documents
GET    /documents
GET    /documents/{document_id}
GET    /documents/{document_id}/status
DELETE /documents/{document_id}

POST   /documents/{document_id}/questions
POST   /conversations
GET    /conversations/{conversation_id}
POST   /conversations/{conversation_id}/questions
```

### Provider endpoints

```text
GET    /providers
GET    /providers/llm/status
POST   /providers/llm/bootstrap
POST   /providers/llm/test
GET    /providers/embeddings/status
POST   /providers/embeddings/bootstrap
POST   /providers/embeddings/test
GET    /providers/cache
GET    /providers/events
```

### Optional endpoints

```text
POST   /documents/{document_id}/questions/stream
POST   /conversations/{conversation_id}/questions/stream
```

Streaming improves perceived UI performance, but it is optional.

---

## 8. Follow-Up Question Handling

The email explicitly requires follow-up questions. Do not only store chat history; retrieval must understand references like “that,” “him,” “her,” “the first candidate,” or “does it apply to both parties?”

Use this flow:

```text
User follow-up question
  ↓
Load recent conversation history
  ↓
Rewrite follow-up into standalone retrieval query
  ↓
Retrieve chunks from FAISS
  ↓
Answer using retrieved chunks + conversation context
  ↓
Store message and sources
```

Example:

```text
Previous answer: The termination notice period is 30 days.
Follow-up: Does that apply to both parties?
Standalone query: Does the 30-day termination notice period apply to both parties?
```

Implementation options:

```text
Best: Use the selected LLM to rewrite the follow-up question.
Fallback: Use the last user question + last answer as retrieval context if rewrite fails.
```

Do not answer follow-ups from memory alone. Always retrieve again.

---

## 9. Retrieval and Hallucination Control

### Chunking

Use hybrid section-aware chunking:

```text
1. Detect document sections/headings.
2. Keep candidate profiles, JD sections, interview rules, and scorecard sections together where possible.
3. Split long sections by paragraph boundaries.
4. Apply max chunk length and overlap.
5. Preserve page/section metadata.
```

Recommended values:

```env
CHUNK_SIZE=800
CHUNK_OVERLAP=120
TOP_K=4
MAX_CONTEXT_CHARS=5000
```

### FAISS

Use normalized embeddings and exact search:

```text
IndexFlatIP + normalized vectors
```

For assignment-scale datasets, this is reliable and easy to reason about.

### No-answer rule

Before calling the LLM:

```python
if not results or results[0].score < MIN_RETRIEVAL_SCORE:
    return {
        "answer": "I could not find this information in the uploaded document.",
        "sources": [],
        "confidence": "low",
    }
```

### Prompt

```text
You are a document question-answering assistant for recruitment teams.

Rules:
1. Answer only using the provided document context.
2. If the answer is not present, say: "I could not find this information in the uploaded document."
3. Do not use outside knowledge.
4. Cite the relevant source chunks.
5. If information conflicts, mention the conflict.
6. Be concise, factual, and useful for a B2B recruiting workflow.
```

---

## 10. Document Extraction

Supported files:

```text
PDF
DOCX
```

Extraction strategy:

```text
PDF primary: pypdf
PDF fallback: unstructured
DOCX primary: python-docx
DOCX fallback: unstructured
OCR: optional, not required for first submission
```

Failure behavior:

| Case | Response |
|---|---|
| Unsupported file | `415 Unsupported file type` |
| Too large | `413 File too large` |
| Corrupt document | document status `failed` with error message |
| Password-protected PDF | document status `failed` |
| Scanned/image-only PDF | `failed` or optional OCR fallback |
| Empty extracted text | `422 No readable text found` |

---

## 11. Database Schema

Use PostgreSQL.

```sql
CREATE TABLE documents (
    id UUID PRIMARY KEY,
    filename TEXT NOT NULL,
    content_type TEXT NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT,
    chunk_count INT DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE document_chunks (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    page_number INT,
    section_title TEXT,
    token_count INT,
    metadata JSONB DEFAULT '{}'::jsonb
);

CREATE TABLE document_indexes (
    document_id UUID PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    faiss_index_bytes BYTEA NOT NULL,
    embedding_model TEXT NOT NULL,
    dimension INT NOT NULL,
    chunk_ids JSONB NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE conversations (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    title TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE messages (
    id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    rewritten_query TEXT,
    sources JSONB DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE provider_events (
    id UUID PRIMARY KEY,
    provider_type TEXT NOT NULL,
    provider_name TEXT NOT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT now()
);
```

---

## 12. Repository Structure

```text
smart-document-qa/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── api/
│   │   ├── documents.py
│   │   ├── conversations.py
│   │   ├── questions.py
│   │   ├── providers.py
│   │   └── health.py
│   ├── db/
│   │   ├── session.py
│   │   ├── models.py
│   │   └── repositories.py
│   ├── providers/
│   │   ├── manager.py
│   │   ├── llm.py
│   │   ├── embeddings.py
│   │   ├── bootstrap.py
│   │   └── cache.py
│   ├── rag/
│   │   ├── schema.py
│   │   ├── loaders.py
│   │   ├── chunking.py
│   │   ├── faiss_store.py
│   │   ├── retrieval.py
│   │   ├── followups.py
│   │   └── prompts.py
│   ├── worker/
│   │   ├── celery_app.py
│   │   └── tasks.py
│   └── static/
│       ├── demo.html
│       ├── demo.css
│       └── demo.js
├── alembic/
├── sample_docs/
│   ├── complete_backend_hiring_packet.pdf
│   ├── candidate_profiles_packet.pdf
│   └── interview_policy_and_scorecard.docx
├── scripts/
│   ├── start-api.sh
│   ├── start-worker.sh
│   ├── start-space.sh
│   └── wait-for-ollama.sh
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## 13. Docker Compose Requirements

`docker-compose up --build` must work without manual steps.

Core services:

```text
api
worker
db
redis
```

Optional local fallback services:

```text
ollama
ollama-init
```

Important behavior:

```text
If OPENAI_API_KEY is configured:
  docker-compose should not block on downloading Ollama.

If OPENAI_API_KEY is missing and local fallback is enabled:
  docker-compose should pull the local model automatically.
```

### Recommended `docker-compose.yml`

```yaml
services:
  api:
    build: .
    command: ./scripts/start-api.sh
    ports:
      - "8000:8000"
    env_file:
      - .env
    depends_on:
      db:
        condition: service_started
      redis:
        condition: service_started
    environment:
      HF_HOME: /models/huggingface
      SENTENCE_TRANSFORMERS_HOME: /models/sentence-transformers
      TORCH_HOME: /models/torch
      OLLAMA_MODELS: /models/ollama
    volumes:
      - ./sample_docs:/app/sample_docs
      - model_cache:/models

  worker:
    build: .
    command: ./scripts/start-worker.sh
    env_file:
      - .env
    depends_on:
      db:
        condition: service_started
      redis:
        condition: service_started
    environment:
      HF_HOME: /models/huggingface
      SENTENCE_TRANSFORMERS_HOME: /models/sentence-transformers
      TORCH_HOME: /models/torch
      OLLAMA_MODELS: /models/ollama
    volumes:
      - model_cache:/models

  ollama:
    image: ollama/ollama:latest
    profiles: ["local-llm"]
    ports:
      - "11434:11434"
    environment:
      OLLAMA_MODELS: /models/ollama
    volumes:
      - model_cache:/models

  ollama-init:
    image: ollama/ollama:latest
    profiles: ["local-llm"]
    env_file:
      - .env
    environment:
      OLLAMA_HOST: http://ollama:11434
      OLLAMA_MODEL: ${OLLAMA_MODEL:-gemma4:e2b}
      OLLAMA_MODELS: /models/ollama
    depends_on:
      - ollama
    volumes:
      - model_cache:/models
    entrypoint: /bin/sh
    command: >
      -c 'sleep 10;
          if [ -z "$$OPENAI_API_KEY" ] && [ "$${ALLOW_LOCAL_LLM_FALLBACK:-true}" = "true" ]; then
            echo "No OpenAI API key found. Pulling local model: $${OLLAMA_MODEL}";
            ollama pull "$${OLLAMA_MODEL}";
          else
            echo "OpenAI key found or local fallback disabled. Skipping Ollama pull.";
          fi;
          ollama list'

  db:
    image: postgres:16
    environment:
      POSTGRES_DB: docqa
      POSTGRES_USER: docqa
      POSTGRES_PASSWORD: docqa
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data

  redis:
    image: redis:7
    ports:
      - "6379:6379"

volumes:
  postgres_data:
  model_cache:
```

Local OpenAI mode:

```bash
cp .env.example .env
# add OPENAI_API_KEY
docker-compose up --build
```

Local Ollama fallback mode:

```bash
cp .env.example .env
# leave OPENAI_API_KEY empty
docker-compose --profile local-llm up --build
```

This resolves the conflict between “one command works” and “do not force reviewers to download a giant local model if they use OpenAI.”

---

## 14. Demo UI Requirements

Because the email explicitly evaluates B2B SaaS experience, `/demo` should not be an afterthought.

Minimum UI:

```text
1. Document Library
   - Upload PDF/DOCX
   - Document list
   - Status badges: queued, processing, ready, failed
   - Upload time and chunk count
   - Ask Questions action

2. Document Q&A
   - Chat-style interface
   - Follow-up questions
   - Answer with source citations
   - Source evidence panel/drawer
   - Provider status badge: OpenAI or local fallback

3. Empty and Error States
   - No documents uploaded
   - Document still processing
   - Document failed with clear reason
   - No answer found
   - LLM unavailable
   - Embedding provider unavailable
```

Recommended UI copy:

```text
Recruitment Document Q&A
Upload hiring documents and ask grounded questions with source evidence.
```

Example prompts shown in UI:

```text
What are the must-have skills for this role?
Which candidate best matches the backend engineer role?
Who has Celery and Redis experience?
What happens if a candidate scores below 3 in system design?
What information is missing from this document?
```

---

## 15. Sample Documents

Use only synthetic recruitment data.

```text
sample_docs/
├── complete_backend_hiring_packet.pdf
├── candidate_profiles_packet.pdf
└── interview_policy_and_scorecard.docx
```

### `complete_backend_hiring_packet.pdf`

Include:

```text
Role: Senior Backend Engineer — Recruitment Automation Platform
Company: Northstar Analytics Pvt. Ltd.
Location: Bengaluru / Remote India
Experience: 4–7 years
Must-have skills: Python, FastAPI, PostgreSQL, Redis, Docker, REST APIs, Celery/background jobs
Good-to-have: LLM/RAG, FAISS, Kubernetes, AWS, Observability
Interview process: recruiter screen, coding, system design, hiring manager
Evaluation weights: backend depth 30%, system design 25%, production ownership 20%, communication 15%, culture fit 10%
```

### `candidate_profiles_packet.pdf`

Include 4–5 synthetic candidate profiles with enough detail for comparison.

Important cases:

```text
One candidate strong in backend + Celery/Redis.
One candidate strong in RAG/FAISS/LLM.
One candidate strong in DevOps but weak in Python API work.
One candidate below experience requirement.
```

### `interview_policy_and_scorecard.docx`

Include:

```text
Scoring scale
Decision rules
Bias-reduction rules
Feedback SLA
Panel review triggers
Written evidence requirement
```

Demo test coverage:

```text
Direct lookup: What are the must-have skills?
Comparison: Which candidate best matches the role?
Follow-up: Does Priya have Celery experience?
No-answer: What is the offered salary?
Policy: What happens if system design score is below 3?
```

---

## 16. Failure Handling Must Be Demonstrable

README should include these explicit test cases.

| Test | Expected Result |
|---|---|
| Upload `.txt` | `415 Unsupported file type` |
| Upload too-large file | `413 File too large` |
| Upload corrupt PDF | document status `failed` with error message |
| Ask before ready | `409 Document is still processing` |
| Ask unrelated question | safe no-answer response |
| Disable OpenAI key in OpenAI mode | `503 LLM provider unavailable` or config error |
| Redis unavailable | `503 Queue unavailable` |
| Embedding model download fails | document status `failed`, provider status not ready |

Failure responses should be visible in both:

```text
API JSON response
/demo UI error state
```

---

## 17. README Requirements

README must include:

```text
1. Project overview
2. Live demo links
3. Features
4. Tech stack
5. Architecture diagram
6. Local setup with OpenAI mode
7. Local setup with Ollama fallback mode
8. Environment variables
9. Docker Compose instructions
10. API endpoint list
11. Sample curl commands
12. Demo UI instructions
13. Sample documents and suggested questions
14. Design Decisions
15. Failure handling
16. Performance choices
17. Limitations and future improvements
```

### Required Design Decisions section

```md
## Design Decisions

### Why include a SaaS-style demo UI?
The assignment evaluates product interface thinking and B2B SaaS usability. The `/demo` UI models a recruitment workflow: upload hiring documents, track processing, ask grounded questions, and inspect source evidence.

### Why use real OpenAI as the strict/default LLM path?
The task explicitly specifies OpenAI API. The application uses the OpenAI SDK and can run with the real OpenAI API by setting `OPENAI_API_KEY`.

### Why support Ollama fallback?
For local zero-cost development, the same OpenAI-compatible interface can point to Ollama. This keeps the core LLM abstraction portable without changing application code.

### Why Celery + Redis?
Large document uploads should not block the API. Celery processes extraction, chunking, embedding, and indexing asynchronously while users check progress through a status endpoint.

### Why FAISS IndexFlatIP?
For assignment-scale document sets, exact normalized vector search is reliable, simple, and fast enough without tuning approximate indexes.

### Why source citations?
Recruitment decisions need evidence. Returning source chunks helps users verify answers and reduces hallucination risk.

### Why synthetic recruitment documents?
Recruitment data is sensitive. Synthetic JDs, candidate profiles, and scorecards demonstrate the product workflow without exposing real candidate data.
```

---

## 18. Implementation Priority

If time is limited, implement in this order:

```text
1. FastAPI project structure
2. PostgreSQL models + Alembic migrations
3. Upload/status endpoints
4. Celery + Redis worker
5. PDF/DOCX extraction
6. Section-aware chunking
7. Sentence Transformers embeddings
8. FAISS index build/search
9. OpenAI API provider
10. Question endpoint with source citations
11. Conversation follow-up + query rewriting
12. Failure handling
13. /demo UI
14. Docker Compose
15. Provider diagnostics/bootstrap endpoints
16. Ollama fallback
17. Hugging Face/hosted deployment
18. README polish and tests
```

This order keeps the required assignment path safe before optional/free-mode complexity.

---

## 19. Final Local Test Checklist

```bash
cp .env.example .env
# Add OPENAI_API_KEY for strict assignment mode
docker-compose up --build
```

Check:

```text
http://localhost:8000/health
http://localhost:8000/docs
http://localhost:8000/demo
http://localhost:8000/providers
```

Upload:

```bash
curl -X POST "http://localhost:8000/documents" \
  -F "file=@sample_docs/complete_backend_hiring_packet.pdf"
```

Status:

```bash
curl "http://localhost:8000/documents/{document_id}/status"
```

Question:

```bash
curl -X POST "http://localhost:8000/documents/{document_id}/questions" \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the must-have skills for this role?"}'
```

Follow-up:

```bash
curl -X POST "http://localhost:8000/conversations/{conversation_id}/questions" \
  -H "Content-Type: application/json" \
  -d '{"question":"Which of those are mandatory?"}'
```

Checklist:

```text
[ ] docker-compose up starts required services
[ ] OpenAI strict mode works
[ ] Ollama fallback mode works when profile is enabled
[ ] /health works
[ ] /providers works
[ ] /docs works
[ ] /demo works
[ ] upload returns immediately
[ ] status transitions queued -> processing -> ready
[ ] corrupt document transitions to failed
[ ] question returns answer and sources
[ ] unrelated question returns no-answer
[ ] follow-up question is rewritten/retrieved properly
[ ] README explains design decisions
[ ] live link is included
[ ] repo is public
[ ] commit history is clean
```

---

## 20. Final Submission Email

```text
Hi,

Thank you for the assignment.

I have completed the Smart Document Q&A System.

GitHub Repo: https://github.com/<your-username>/smart-document-qa
Live Demo UI: https://<your-demo-domain>/demo
Swagger API Docs: https://<your-demo-domain>/docs
Health Check: https://<your-demo-domain>/health

The README includes setup instructions, sample API calls, design decisions, failure-handling notes, and deployment details.

Regards,
Aman Agnihotri
```

---

## 21. Final Verdict

This updated plan now addresses all major adversarial criticisms.

The most important corrections are:

```text
1. Real OpenAI API is the strict/default LLM path.
2. Ollama is clearly positioned as optional fallback, not a replacement.
3. Hosted demo should prefer real OpenAI for reliability.
4. `/demo` UI is required to satisfy B2B SaaS judgment.
5. Follow-up questions use history-aware query rewriting.
6. Failure handling is demonstrable via API and UI.
7. Docker Compose avoids forcing large local model downloads unless fallback mode is enabled.
8. Provider endpoints make LLM/embedder state transparent.
9. First-run local downloads use cache and named volumes.
10. README explains why choices were made, not only what was built.
```

This is now a safer and more evaluator-friendly plan for the actual email task.
