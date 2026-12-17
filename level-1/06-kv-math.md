# Step 6: KV math for a normal model

## The formula

For a normal model, the KV cache for one token is:

```text
bytes per token = 2 × layers × kv_heads × head_dim × bytes
```

- **2** = one K and one V.
- **layers** = how many layers the model has.
- **kv_heads** = how many K/V heads each layer saves.
- **head_dim** = how many numbers each head has.
- **bytes** = bytes per number (bf16 = 2, fp8 = 1).

## Example: Llama-3-8B in bf16

```text
2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB per token
```

## Other models (bf16)

Same formula, different sizes:

| Model | Layers | KV heads | Head dim | KV per token |
| :---- | :---- | :---- | :---- | :---- |
| Qwen2.5-7B | 28 | 4 | 128 | 56 KB |
| Llama-3-8B | 32 | 8 | 128 | 128 KB |
| Llama-3-70B | 80 | 8 | 128 | 320 KB |

## How many tokens fit on one GPU?

One H100 GPU has 80 GB. Llama-3-8B, bf16:

```text
80 GB × 0.9 (vLLM uses 90% by default) = 72 GB
72 GB − weights (about 16 GB) − work space (about 1 GB) ≈ 55 GB
55 GB ÷ 128 KB per token ≈ 450,000 tokens
```

So the whole GPU can hold about 450,000 tokens of KV cache, shared by all requests.

## How many requests is that?

It depends on how long each request is:

| Tokens per request | Requests that fit (about) |
| :---- | :---- |
| 4K (4,096) | 110 |
| 32K | 14 |
| 128K | 3 |

## What vLLM prints at startup

vLLM does this same math when it starts, and prints lines like these:

```text
GPU KV cache size: 450,000 tokens
Maximum concurrency for 8,192 tokens per request: 55x
```

"55x" means: about 55 requests of 8,192 tokens each can run at the same time (450,000 ÷ 8,192 ≈ 55).

**In short:** KV bytes per token = 2 × layers × kv_heads × head_dim × bytes. Divide the free GPU memory by it to get how many tokens (and requests) fit.

## Solving 55 GB ÷ 128 KB

```text
1 KB  = 1,024 bytes
1 GB  = 1,073,741,824 bytes

55 GB  = 55 × 1,073,741,824 = 59,055,800,320 bytes
128 KB = 128 × 1,024        = 131,072 bytes

59,055,800,320 ÷ 131,072 = 450,560 tokens

Shortcut: (55 ÷ 128) × 1,024 × 1,024 = 55 × 8,192 = 450,560
```

So "about 450,000 tokens" is really 450,560 tokens.

---

[← Previous: Number formats and bytes](05-number-formats.md) | [Home](../README.md) | [Next: Blocks (boxes) and block size →](../level-2/07-blocks.md)
