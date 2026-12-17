# Step 4: Why the KV cache exists

## Where the KV cache lives

The KV cache lives in GPU memory. This memory is called VRAM (or HBM). vLLM reserves it once, when it starts, before any request arrives.

```text
GPU memory (example: one 80 GB GPU running Llama-3-8B)
┌────────────────────────────────────────┐
│ Model weights            about 16 GB   │
├────────────────────────────────────────┤
│ KV cache                 about 55 GB   │
│    layer 0 area                        │
│    layer 1 area                        │
│    ...                                 │
│    layer 31 area                       │
├────────────────────────────────────────┤
│ Temporary work space     the rest      │
└────────────────────────────────────────┘
```

The numbers are rounded. The KV cache gets one area for each layer.

### What happens during one step

- Layer 0 makes K and V for the new token and writes them into layer 0's area. Then it reads the past K and V from the same area to do attention.
- Layer 1 does the same in layer 1's area. And so on, up to layer 31.

### It stays across steps

After the step, K and V stay in GPU memory. In the next step, the new token reads them again. That is why it is called a cache: it is saved once and used many times.

### A small detail

During the attention math, the GPU copies small pieces of K and V into a tiny, very fast memory on the chip (called SRAM or shared memory), only for a moment. This is just a short working copy. The real KV cache stays in GPU memory.

**In short:** the KV cache is a big area of GPU memory, reserved at startup, with one part for each layer. It stays there between steps.

## Without a cache

To make each new token, attention needs K and V of all past tokens. Without a cache, the model would have to make them again, for every past token, at every step.

## Example

A 1,000-token prompt, then the model writes 100 new tokens:

```text
Without cache: each of the 100 steps redoes ~1,050 tokens
               100 × ~1,050 ≈ 105,000 token computations

With cache:    1,000 (the prompt, once) + 100 (one per new token)
               = 1,100 token computations

→ about 95× less work
```

## The cost: memory

```text
Llama-3-8B: 4,096 bytes per token, per layer
× 32 layers   = 128 KB per token
1,000 tokens  ≈ 128 MB
128K tokens   ≈ 16 GB   (for just one request!)
```

## The trade

The KV cache spends GPU memory to save compute. GPU memory is limited, so managing KV memory well is vLLM's main job. That is what the next steps are about.

**In short:** the KV cache saves K and V so the model never has to make them again. It saves a lot of work, but it costs a lot of GPU memory.

---

[← Previous: Attention (Q, K, V)](03-attention-qkv.md) | [Home](../README.md) | [Next: Number formats and bytes →](05-number-formats.md)
