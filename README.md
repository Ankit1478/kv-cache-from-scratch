# KV cache from scratch

Simple-English study notes on how LLMs store memory (the KV cache) and how vLLM manages it, learned step by step from the vLLM source.

Read one step at a time. Each step builds on the one before. After each step, check that you can explain it in your own words, then move on.

## Study plan

### Level 1: Basics

1. [What a token is, and what a model does with it](level-1/01-tokens.md) ✅
2. [Inside one layer (attention + MLP)](level-1/02-inside-one-layer.md) ✅
3. [Attention: Q, K, V](level-1/03-attention-qkv.md) ✅
4. [Why the KV cache exists](level-1/04-why-kv-cache.md) ✅
5. [Number formats and bytes (float32, bf16, fp8, scales)](level-1/05-number-formats.md) ✅
6. [KV math for a normal model (Llama)](level-1/06-kv-math.md) ✅

### Level 2: How vLLM stores the KV cache

7. [Blocks (boxes) and block size](level-2/07-blocks.md) ✅
8. [Block table](level-2/08-block-table.md) ✅
9. [Block pool](level-2/09-block-pool.md) ✅
10. [Prefix caching (reusing boxes)](level-2/10-prefix-caching.md) ✅
11. [KV cache groups](level-2/11-kv-cache-groups.md) ✅

### Level 3: How different models store KV

12. [MHA, MQA, GQA (Llama, Qwen)](level-3/12-mha-mqa-gqa.md) ✅
13. [Sliding window (Gemma, gpt-oss)](level-3/13-sliding-window.md) ✅
14. [MLA (DeepSeek)](level-3/14-mla.md) ✅
15. [Sparse attention + indexer (DeepSeek-V3.2)](level-3/15-sparse-attention-indexer.md) ✅
16. [Mamba / linear attention: state instead of KV (Qwen3-Next, hybrids)](level-3/16-mamba-linear-attention.md) ✅

### Level 4: Scaling it up *(coming next)*

17. Tensor parallel: KV split across GPUs
18. fp8 KV cache
19. Speculative decoding + MTP
20. CPU offloading + HiSparse
21. Prefill/decode split across machines (P/D, NIXL)

## Table of contents

| Step | File |
| :--- | :--- |
| 1 | [level-1/01-tokens.md](level-1/01-tokens.md) |
| 2 | [level-1/02-inside-one-layer.md](level-1/02-inside-one-layer.md) |
| 3 | [level-1/03-attention-qkv.md](level-1/03-attention-qkv.md) |
| 4 | [level-1/04-why-kv-cache.md](level-1/04-why-kv-cache.md) |
| 5 | [level-1/05-number-formats.md](level-1/05-number-formats.md) |
| 6 | [level-1/06-kv-math.md](level-1/06-kv-math.md) |
| 7 | [level-2/07-blocks.md](level-2/07-blocks.md) |
| 8 | [level-2/08-block-table.md](level-2/08-block-table.md) |
| 9 | [level-2/09-block-pool.md](level-2/09-block-pool.md) |
| 10 | [level-2/10-prefix-caching.md](level-2/10-prefix-caching.md) |
| 11 | [level-2/11-kv-cache-groups.md](level-2/11-kv-cache-groups.md) |
| 12 | [level-3/12-mha-mqa-gqa.md](level-3/12-mha-mqa-gqa.md) |
| 13 | [level-3/13-sliding-window.md](level-3/13-sliding-window.md) |
| 14 | [level-3/14-mla.md](level-3/14-mla.md) |
| 15 | [level-3/15-sparse-attention-indexer.md](level-3/15-sparse-attention-indexer.md) |
| 16 | [level-3/16-mamba-linear-attention.md](level-3/16-mamba-linear-attention.md) |

File and line references (like `vllm/v1/core/block_pool.py:719`) point to the vLLM source code at the time these notes were written. They may move a little in newer versions.
