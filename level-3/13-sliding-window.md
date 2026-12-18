# Step 13: Sliding window

## The idea

- A full layer looks at ALL past tokens.
- A sliding layer looks at only the last W tokens (W = the window size).

```text
Example: W = 4, the model is working on token 10:

token:    1  2  3  4  5  6  7  8  9  10
full:     ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓
sliding:  ·  ·  ·  ·  ·  ·  ✓  ✓  ✓  ✓
```

With every new token, the window moves forward by one. That is why it is called "sliding".

## Why use it?

- Memory stays small: a sliding layer only keeps W tokens, however long the text is.
- It is faster: each token looks at fewer past tokens.

## Doesn't it forget old tokens?

Not fully:

- Most models mix in some full layers, which still see everything.
- Layers are stacked: each layer passes information up to the next one, so old information can travel forward through the layers.

## Which models use it

Some real examples:

| Model | Layout | Window (W) |
| :--- | :--- | :--- |
| Mistral-7B v0.1 | all layers sliding | 4,096 |
| Gemma 2 | alternate: 1 sliding, 1 full | 4,096 |
| Gemma 3 | 5 sliding, then 1 full | 1,024 |
| gpt-oss | alternate: 1 sliding, 1 full | 128 |

## How vLLM stores it

- Sliding layers get their own group, with `SlidingWindowManager` (`vllm/v1/core/single_type_kv_cache_manager.py:1084`).
- Boxes that are completely outside the window are freed (`remove_skipped_blocks`, line 829).
- In the block table, those freed boxes are replaced by the null box (box 0).

```text
Example: gpt-oss, window 128, box of 16 tokens, the request is at token 1,000:
window = tokens 873–1,000

full table:     [7, 2, 9, 4, ...]                  63 real boxes
sliding table:  [0, 0, 0, ..., 0, 15, 3, 8, ...]   only ~9 real boxes
```

## How much memory it saves

```text
one sliding layer, per request ≈ W ÷ 16 + 1 boxes

gpt-oss  (W = 128):    128 ÷ 16 + 1 =   9 boxes
Gemma 3  (W = 1,024):  1,024 ÷ 16 + 1 = 65 boxes
full layer at 128K tokens: 128,000 ÷ 16 = 8,000 boxes
```

Prefix caching for a sliding layer only needs the boxes of the last W tokens.

**In short:** a sliding layer looks at only the last W tokens. vLLM puts sliding layers in their own group, frees boxes that fall out of the window, and puts the null box in their place, so memory stays small.

## Common questions

**1. Does every layer forget old boxes?** No. Only sliding layers forget old boxes. Full layers keep all of them.

```text
gpt-oss:  layer 0 (full)    → keeps all boxes
          layer 1 (sliding) → keeps only recent boxes
          layer 2 (full)    → keeps all boxes
          ...
```

**2. Does it keep the last 4 boxes?** No. It keeps the last W tokens, not a number of boxes. The W = 4 example above was 4 tokens.

```text
gpt-oss:  W = 128 tokens   → about 9 boxes
Gemma 3:  W = 1,024 tokens → about 65 boxes
```

**3. Are boxes the KV cache?** Yes. The KV cache is GPU memory cut into boxes. Each box holds K and V of 16 tokens for one layer. So "free a box" means "delete that part of the KV cache".

---

[← Previous: MHA, MQA, GQA](12-mha-mqa-gqa.md) | [Home](../README.md) | [Next: MLA →](14-mla.md)
