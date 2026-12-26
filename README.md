# ContextCompiler

ContextCompiler is an automated context compilation and summarization layer for AI agents. Given a task or query and a corpus of documents or conversation history, it compiles a minimal, provenance-bound prompt context designed to cut prompt length and true end-to-end token cost while keeping downstream answer quality close to full-context execution.

> **Project status:** Phases 0 and 1 are implemented and verified (strict Pydantic v2 domain schemas, versioned pricing catalog, offline-default `Settings`, `TokenCounter`, multi-format ingestion loaders, `TokenAwareChunker`, deterministic `HashEmbeddingProvider` + guarded OpenAI/Ollama HTTP adapters, fail-closed `FAISSVectorStore`, pure-Python `BM25Index`, and `HybridRetriever` RRF). Phase 2 (Mode 1 retrieval-augmented summarization and Mode 2 minimal fact extraction) is next. No benchmark results have been recorded yet.

[Architecture overview](ARCHITECTURE.md) · [Benchmark report](BENCHMARK.md) · [CI workflow](.github/workflows/ci.yml) · [Environment template](.env.example)

## Implemented Capabilities (Phases 0–1)

- **Strict Domain Schemas (`context_compiler.domain`):** Pydantic v2 (`extra="forbid"`) contracts for `Document`, `Chunk` (with deterministic content-addressed `chunk_id`s), `CorpusManifest` (fail-closed embedding/chunker compatibility checks), `ProvenanceItem`, `ProvenanceManifest` (orphan citation tracking), `TokenLedger` (exact end-to-end token sum and prompt compression ratio), `GateDecision`, `CompileRequest`, `CompiledContext`, and `AgentRunReceipt`.
- **Offline-First Configuration & Pricing (`context_compiler.config`):** `Settings` with `SecretStr` masking, fail-closed billable (`ALLOW_BILLABLE_LLM=false`) and local-server (`ALLOW_LOCAL_LLM=false`) guards, and a versioned local `PricingCatalog` (`2026-12-26.v1`).
- **Token Accounting (`context_compiler.tokenization`):** `TokenCounter` backed by `tiktoken` (`cl100k_base`) with an explicitly labeled deterministic offline fallback (`deterministic_regex_v1`) when BPE files are unavailable.
- **Ingestion & Structure-Aware Chunking (`context_compiler.ingestion`):** Loaders for plain text, Markdown (section heading tracking), JSONL/structured conversation histories (speaker/turn/timestamp metadata), cleaned HTML (`beautifulsoup4`), and PDFs (`pypdf`), paired with `TokenAwareChunker` emitting deterministic `document_id` and `chunk_id` values with exact `(char_start, char_end)` spans.
- **Embeddings & Fail-Closed Retrieval (`context_compiler.embeddings`, `context_compiler.retrieval`):** `EmbeddingProvider` protocol with offline `HashEmbeddingProvider` and guarded `httpx` adapters (`OpenAIEmbeddingProvider`, `OllamaEmbeddingProvider`), `FAISSVectorStore` (`IndexFlatIP` with L2 normalization, deterministic tie-breaking, idempotent re-ingestion, and manifest-checked disk persistence), pure-Python `BM25Index`, and `HybridRetriever` (Reciprocal Rank Fusion).
- **Reproducible Tooling & Hygiene:** Locked `uv` environment (`pyproject.toml` + `uv.lock`), loopback-only disposable PostgreSQL 16 wrapper (`compose.yaml`, `scripts/with_postgres.py`), offline GitHub Actions CI, and `.gitignore` boundary tests.

## Core Capabilities (Planned Phases 2–5)

- **Two Compilation Modes (Phase 2):**
  1. **Retrieval-Augmented Summarization (`retrieval_summary`):** Produces concise extractive or abstractive summaries over top-$K$ retrieved chunks with inline `[chunk_id]` citations.
  2. **Minimal Prompt Construction (`minimal_facts`):** Extracts only the atomic facts and verbatim quotes needed from documents or multi-turn conversation logs to answer the current query.
- **Mandatory Provenance & Grounding Verification (Phase 3):** Verifies that every compiled claim cites retrieved chunks (no fabricated IDs), checks verbatim quotes, and automatically falls back to lossless extractive highlights when grounding fails.
- **Cost-Benefit & Nuance-Safe Gate (Phase 3):** Bypasses compilation when inputs are below the minimum token floor, when estimated net savings (counting retriever + summarizer + agent tokens) fall below threshold, or when a task is flagged `nuance_sensitive` (such as legal or compliance review).
- **API, CLI & PostgreSQL Provenance Persistence (Phase 4) + Benchmark Harness (Phase 5):** Durable audit endpoints and head-to-head cost-vs-quality benchmarks across context lengths (`500` → `32k` tokens).

## Prerequisites

- Python 3.12 or 3.13
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Docker + Docker Compose (required in Phase 4+ for local PostgreSQL 16 integration tests)
- Optional: [Ollama](https://ollama.com/) for local open-weight summarization or API keys for hosted OpenAI/Anthropic runs

## Environment Setup

Copy the safe template to a gitignored local `.env`:

```sh
cp .env.example .env
```

All default settings use offline deterministic stub providers (`EMBEDDING_PROVIDER=hash`, `COMPILER_LLM_PROVIDER=scripted`, `AGENT_LLM_PROVIDER=scripted`, `ALLOW_BILLABLE_LLM=false`). Never commit `.env` or real API keys.

## Reproduce the Verification Checks

```sh
uv sync --locked
uv build --wheel
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked mypy
uv run --locked bandit -r src
uv run --locked pytest
```
