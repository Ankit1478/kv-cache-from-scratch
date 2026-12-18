# Step 14: MLA (Multi-head Latent Attention)

## The problem

DeepSeek-V3 has 128 heads. With normal MHA, each token in each layer would save:

```text
K: 128 heads × 192 numbers = 24,576 numbers
V: 128 heads × 128 numbers = 16,384 numbers
total                      = 40,960 numbers
```

That is far too much memory.

## The MLA idea

Instead of saving K and V for every head, MLA saves one small summary for each token:

```text
latent: 512 numbers   (a summary of K and V for ALL heads)
rope:    64 numbers   (position info)
total:  576 numbers   instead of 40,960  → about 71× smaller
```

- K and V for every head can be rebuilt from the latent when needed.
- Weight absorption: in practice, nothing is rebuilt. Q is changed so that it can read the latent directly.

## How MLA compares

Four ways to save KV:

| Type | What each token saves (per layer) |
| :--- | :--- |
| MHA | K and V for every head |
| GQA | K and V for a few shared heads |
| MQA | K and V for 1 shared head |
| MLA | 1 small compressed vector (576 numbers), shared by all heads |

## Bytes for DeepSeek-V3 (61 layers)

```text
bf16:        576 × 2 = 1,152 bytes per token per layer
             × 61 layers ≈ 69 KB per token

fp8_ds_mla:  512 (latent) + 16 (scales) + 128 (rope) = 656 bytes
             × 61 layers ≈ 39 KB per token
```

Compare: Llama-3-70B (GQA) needs 320 KB per token. DeepSeek-V3 is a much bigger model (671B), but it still uses much less KV memory per token:

- with fp8_ds_mla: 320 ÷ 39 ≈ 8× less
- with bf16: 320 ÷ 69 ≈ 4.6× less

## How vLLM stores it

- It is treated as 1 KV head of size 576 (`num_kv_heads = 1`, `head_size = 576`).
- There are no separate K and V: the one latent vector is both.

```text
MLA cache shape:  [num_boxes, block_size, 576]
GQA cache shape:  [2, num_boxes, 16, kv_heads, head_dim]
```

Example in the code: `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py:246` returns `(num_blocks, block_size, head_size)`.

```text
one box (block size 64, fp8_ds_mla) = 64 × 656 = 41,984 bytes
```

## Models that use MLA

DeepSeek-V2, DeepSeek-V3, DeepSeek-V3.2, DeepSeek-R1, Kimi-K2.

**In short:** MLA saves one small 576-number summary per token per layer, shared by all heads, instead of K and V for every head. Q reads the summary directly. vLLM stores it as one head of size 576.

## What is num_boxes?

`num_boxes` is how many boxes fit in a layer's KV cache memory. vLLM works it out once, at startup:

```text
num_boxes = free GPU memory for KV ÷ size of one box (all layers)

Llama-3-8B: 55 GB ÷ 2 MB ≈ 28,000 boxes
```

Reading the MLA shape `[num_boxes, block_size, 576]`:

```text
[num_boxes,  block_size,  576]
     │           │         └─ numbers per token (MLA)
     │           └─────────── tokens per box (64 for DeepSeek)
     └─────────────────────── how many boxes
```

Think of a shelf: the array is the shelf, and box 7 is row 7 of the array.

---

[← Previous: Sliding window](13-sliding-window.md) | [Home](../README.md) | [Next: Sparse attention + indexer →](15-sparse-attention-indexer.md)
