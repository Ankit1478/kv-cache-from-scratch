# Step 12: MHA, MQA, GQA

Level 2 showed how vLLM stores the KV cache. Level 3 shows how different models decide what to store.

There are 3 ways to choose how many K/V heads a layer saves. This is the biggest knob for KV memory.

## Quick recap

- A layer has many Q heads (Llama-3-8B has 32). Each Q head looks back at past tokens in its own way.
- The question: does each Q head get its own K and V, or do some Q heads share?

## 1. MHA (multi-head attention): no sharing

Every Q head has its own K/V head.

```text
Q1  → KV1
Q2  → KV2
Q3  → KV3
....
Q32 → KV32      (32 K/V heads saved)
```

- Best quality, but the most memory.
- Example: Llama-2-7B.

## 2. MQA (multi-query attention): all share one

All Q heads share one single K/V head.

```text
Q1  ─┐
Q2  ─┤
...  ├─→ KV1     (only 1 K/V head saved)
Q71 ─┘
```

- The least memory, but quality drops a bit.
- Example: Falcon-7B (71 Q heads, 1 K/V head).

## 3. GQA (grouped-query attention): groups share

Q heads are split into groups. Each group shares one K/V head.

```text
Q1–Q4   → KV1
Q5–Q8   → KV2
....
Q29–Q32 → KV8     (8 K/V heads saved)

Llama-3-8B: 32 Q heads ÷ 8 K/V heads = 4 Q heads share each K/V head
```

- Almost the same quality as MHA, with much less memory.
- This is the default in most new models: Llama-3, Qwen2.5, Mistral.

## How much memory? (per token, bf16)

```text
bytes per token = 2 × layers × kv_heads × head_dim × 2 bytes
```

| Model | Type | Layers | KV heads | Head dim | KV per token |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Llama-2-7B | MHA | 32 | 32 | 128 | 512 KB |
| Llama-3-8B | GQA | 32 | 8 | 128 | 128 KB |
| Qwen2.5-7B | GQA | 28 | 4 | 128 | 56 KB |
| Falcon-7B | MQA | 32 | 1 | 64 | 8 KB |

Llama-3-8B uses 4× less KV memory than Llama-2-7B, only because it saves 8 K/V heads instead of 32.

## Why sharing works

Many Q heads end up looking for similar things. So they can read the same K and V without losing much quality.

## In vLLM

- The code is the same for all three. Only `num_kv_heads` changes.
- The cache shape is `[2, num_boxes, 16, num_kv_heads, head_dim]`.

```text
MHA (Llama-2-7B):  num_kv_heads = 32
GQA (Llama-3-8B):  num_kv_heads = 8
MQA (Falcon-7B):   num_kv_heads = 1
```

The attention kernel knows which Q heads read which K/V head (for example, in Llama-3-8B, Q heads 1–4 read K/V head 1).

**In short:** MHA gives every Q head its own K/V, MQA makes all Q heads share one, and GQA shares in small groups. Fewer K/V heads means less KV memory per token; GQA is the usual choice today.

## How does a Q head know its KV head?

- The groups are NOT chosen by similarity while the model runs.
- They are fixed by number when the model is designed.

```text
Llama-3-8B: 32 Q heads ÷ 8 KV heads = 4

KV head = Q head ÷ 4   (keep the whole number)

Q0  – Q3   → KV0
Q4  – Q7   → KV1
...
Q28 – Q31  → KV7
```

- Neighbor Q heads share. The rule is the same for every token and every request.
- Training then teaches Q0–Q3 to work well with their shared KV0. They become a good match because they are forced to share.
- When the model runs, the kernel just applies the rule. Example: Q5 reads KV 5 ÷ 4 = 1.

---

[← Previous: KV cache groups](../level-2/11-kv-cache-groups.md) | [Home](../README.md) | [Next: Sliding window →](13-sliding-window.md)
