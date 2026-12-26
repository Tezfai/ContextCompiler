# Architecture Overview

ContextCompiler sits between raw reference data (documents and conversation logs) and an Agent LLM. Instead of forwarding full unfiltered context on every agent turn, it decides whether compilation is cost-effective and safe, retrieves relevant chunks, compiles a concise structured context with mandatory chunk provenance, verifies grounding, and logs true end-to-end token usage.

```mermaid
flowchart LR
    EXT[External Data:\nDocuments / Conversation Logs] --> ING[Chunker &\nEmbeddings]
    ING --> VS[(FAISS Vector Store\n+ Optional BM25)]

    Q[Agent Task / Query] --> GATE{Cost-Benefit &\nNuance Gate}
    GATE -->|Bypass:\nsmall or nuanced| PROMPT
    GATE -->|Compile| RET[Retriever\nTop-K Chunks]
    VS --> RET

    RET --> COMP[Compiler Engine:\nRetrieval Summary or\nMinimal Fact Extraction]
    COMP --> VER[Provenance &\nGrounding Verifier]
    VER -->|Fallback on low\ngrounding| EXT_FB[Extractive\nHighlights]
    VER -->|Verified| PROMPT[Prompt Builder:\nCompiled Context + Query]
    EXT_FB --> PROMPT

    PROMPT --> AGENT[Agent LLM]
    AGENT --> ANS[Answer + Logged\nProvenance Receipt]

    VER -->|Provenance Manifest &\nToken Ledger| DB[(PostgreSQL 16)]
    ANS --> DB
```

## Component Boundaries

| Component | Responsibility |
|---|---|
| **Ingestion & Chunker** | Normalizes text, Markdown, PDF, HTML, and conversation turns into token-measured chunks with deterministic content-addressed `chunk_id`s and exact character spans. |
| **Retriever** | Runs exact cosine similarity search over a local `faiss-cpu` index (`IndexFlatIP`), optionally fused with BM25 lexical scores via Reciprocal Rank Fusion (RRF). Refuses queries if embedding model or dimensions drift. |
| **Cost-Benefit & Nuance Gate** | Evaluates raw token count, `nuance_sensitive` task flags, agent context limits, model price ratio, and multi-turn reuse before invoking a compiler LLM. Routes unprofitable or loss-intolerant requests straight to `passthrough`. |
| **Compiler Engine** | Executes either **Retrieval-Augmented Summarization** (extractive or abstractive) or **Minimal Prompt Construction** (query-conditioned atomic facts with verbatim quotes), emitting strict schema-validated output. |
| **Provenance & Grounding Verifier** | Rejects orphan/fabricated `chunk_id` citations, validates verbatim quotes, checks numeric/entity grounding, and falls back to lossless `extractive_only` snippets when verification drops below threshold. |
| **Agent Integration & Ledger** | Supplies only the compiled context and query to the Agent LLM while persisting the complete provenance trail (`answer -> compiled claims -> chunk IDs -> character spans`) and end-to-end `TokenLedger`. |

## Honest Guarantees & Trade-Offs

- **Abstractive hallucination risk:** Abstractive compression can alter nuance or introduce unsupported statements. ContextCompiler mitigates this with mandatory `chunk_id` citations, quote/numeric grounding checks, and extractive fallback, but automated checks do not prove full semantic equivalence.
- **Retrieval recall ceiling:** If the retriever misses a critical chunk outside top-$K$, the compiler cannot recover it. Benchmarks separate `retrieval_recall@K` from summarization loss.
- **Compilation overhead:** Retrieval and summarization consume tokens and latency. Compilation is net-positive only above the break-even threshold (depending on document length, compiler-vs-agent model pricing, and multi-turn reuse), which is why the Cost-Benefit Gate defaults to bypassing short inputs.
- **Nuance-sensitive tasks:** Legal contracts, compliance rules, and exact code diffs may require every clause verbatim; callers should mark these `nuance_sensitive=true` to bypass lossy compilation.

[Back to README](README.md) · [Benchmark report](BENCHMARK.md)
