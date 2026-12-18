# Step 15: Sparse attention + indexer (DeepSeek-V3.2)

## The idea

- Normal attention reads ALL past tokens.
- Sparse attention reads only the top 2,048 tokens. The indexer picks them fresh for every new token.

```text
128,000 past tokens
        ↓
indexer scores all of them
        ↓
keep the top 2,048
        ↓
attention reads only those 2,048
```

## Why it is faster

- Attention reads 2,048 tokens instead of 128,000.
- Scoring is cheap: the indexer uses small fp8 vectors.

## Key fact: memory is NOT saved

All tokens are still stored, because any of them could be picked next time. Sparse attention saves compute, not memory.

## Two caches per layer

Each layer saves two things per token:

| Cache | Name in vLLM | Bytes per token |
| :--- | :--- | :--- |
| MLA cache | `...self_attn.attn` | 656 |
| Indexer cache | `...indexer.k_cache` (128 fp8 + 4-byte scale) | 132 |
| Total per layer | | 788 |
| × 61 layers | | 48,068 (about 47 KB) |

Per box (block size 64): MLA cache 64 × 656 = 41,984 bytes; indexer cache 64 × 132 = 8,448 bytes.

## How vLLM groups them (without HiSparse)

This is the real output of vLLM's grouping code for DeepSeek-V3.2:

```text
group 0: 122 caches  (61 MLA + 61 indexer)
         one block table, block size 64
         one group box = 61 × (41,984 + 8,448) = 3,076,352 bytes
```

- Both caches keep every token, so they behave the same and can be in one group.
- Box 7 means box 7 in all 122 caches.
- vLLM tells them apart by role: `SparseCacheRole.SPARSE` (the MLA cache) and `SparseCacheRole.INDEXER` (the indexer cache).

## Leader and follower (recap)

- A leader layer has its own indexer (`is_index_group_leader = True`).
- A follower layer reuses the leader's top 2,048 picks, and has no indexer cache.
- `index_topk_freq` sets how often a new leader starts. In DeepSeek-V3.2 it is 1, so every layer is a leader.

## Why HiSparse came next

All tokens are stored, but only 2,048 are read each step. So the idea is: keep the full MLA cache in CPU memory, and keep only the picked tokens on the GPU. That is HiSparse (Step 20).

**In short:** the indexer picks the top 2,048 tokens and attention reads only those, which saves compute but not memory. Each layer stores an MLA cache (656 bytes per token) and an indexer cache (132 bytes per token), all in one group.

## Why memory is not saved (library example)

A library has 100,000 books. On each visit you read only 10. But on the next visit you may want different books, so the library must keep all of them.

The model works the same way:

```text
token 5,000 picks:  3, 17, 4,990, ...
token 5,001 picks:  8, 2,100, 4,995, ...   (a different set)
```

The picks change every step, so any old token might be picked later. That is why every token must stay stored.

```text
compute saved    ✅
memory saved     ❌
```

---

[← Previous: MLA](14-mla.md) | [Home](../README.md) | [Next: Mamba / linear attention →](16-mamba-linear-attention.md)
