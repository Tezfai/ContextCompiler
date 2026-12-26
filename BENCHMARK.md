# ContextCompiler — Benchmark Report

> **Status:** No benchmark runs have been executed yet. This file defines the measurement schema and evaluation methodology; results tables will be populated strictly from measured, reproducible runs on frozen `held_out` splits.

## Methodology Summary

ContextCompiler evaluates whether automated context compilation preserves downstream agent answer quality (**target: < 5% F1 drop**) while lowering **true end-to-end cost** (`embed_tokens + compiler_input_tokens + compiler_output_tokens + agent_input_tokens + agent_output_tokens`).

### Evaluated Strategies

| ID | Strategy | Description |
|---|---|---|
| `B0` | `full_context` | Full raw document or conversation history passed directly to the Agent LLM |
| `B1` | `truncated` | Naive truncation to match target compiled token budget |
| `B2a` | `top_1_retrieval` | Top-1 retrieved chunk passed verbatim (no summarization) |
| `B2b` | `top_k_retrieval` | Top-$K$ retrieved chunks passed verbatim (`extractive_only`) |
| `C1` | `retrieval_summary_extractive` | Mode 1: Top-$K$ retrieval + extractive summarization with `[chunk_id]` citations |
| `C2` | `retrieval_summary_abstractive` | Mode 1: Top-$K$ retrieval + abstractive summarization with `[chunk_id]` citations |
| `C3` | `minimal_facts` | Mode 2: Minimal prompt construction (atomic facts + verbatim quotes + provenance) |
| `C4` | `gated_compiler` | Cost-Benefit & Nuance Gate + compiler + provenance verification fallback |

### Reported Metrics

1. **Answer Quality:** Normalized Exact Match (EM), token-level F1, and relative F1 delta ($\Delta\text{F1}$) vs `B0`.
2. **True End-to-End Cost:**
   - Raw vs. compiled prompt tokens (prompt compression ratio)
   - True total tokens (1-turn and amortized 3-turn / 5-turn agent loops)
   - Estimated total USD using versioned local pricing tables (both same-model and small-summarizer + frontier-agent pairings)
   - Total LLM calls per query
3. **Provenance & Reliability:** Retrieval Recall@K, Valid Citation Rate (target `100%`), Supporting Chunk Recall, Quote Match Rate (`minimal_facts`), and Verifier Fallback Rate.
4. **Context-Length Sweep:** Cost-vs-quality curves evaluated across multiple context lengths (`500` → `32,000` tokens) to pinpoint the exact break-even crossover.

## Recorded Held-Out Results

*Pending Phase 5 implementation and frozen `held_out` benchmark execution.*

| Suite / Split | Strategy | Context Bucket | EM | F1 | $\Delta$ F1 vs B0 | Prompt Tokens | True Total Tokens | Est. USD | LLM Calls | Valid Citation % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Not yet run* | — | — | — | — | — | — | — | — | — | — |
