# Step 10: Prefix caching (reusing boxes)

## The problem

Many requests start with the same text: the same system prompt, or the same long document. Without prefix caching, the model makes the same K and V again for every request. That is wasted work.

## The idea

- When a box is full, vLLM gives it a fingerprint (a hash): a short code made from its tokens.
- When a new request comes, vLLM makes the fingerprints of its prompt boxes too.
- If a fingerprint matches a saved box, the request reuses that box and skips the compute for those tokens.

## How the fingerprint is made

```text
fingerprint = hash( parent box's fingerprint,
                    this box's 16 token ids,
                    extra keys )
```

This is `hash_block_tokens` (`vllm/v1/core/kv_cache_utils.py:746`).

- **Parent fingerprint:** the fingerprint of the box before it. So a box matches only if everything before it also matches. This matters because the same tokens after different text have different K and V.
- **Extra keys:** other things that change K and V, like images, the LoRA adapter, or a cache salt.

## Example (block size 4, to keep it small)

```text
Request A: "You are a helpful assistant . Tell me about cats"

  box: [You are a helpful]     → fingerprint H1 → stored in box 5
  box: [assistant . Tell me]   → fingerprint H2 → stored in box 8
  box: [about cats]            → not full, no fingerprint

Request B: "You are a helpful assistant . Tell me about dogs"

  H1 → match! reuse box 5
  H2 → match! reuse box 8
  compute only "about dogs"
```

When B reuses boxes 5 and 8, their ref_cnt goes up by one (`touch`).

## The rules

- Only full boxes get a fingerprint.
- Matching goes in order, box by box, and stops at the first box that does not match.
- At least the last token is always computed, so the model has something to predict from.

## Freed boxes keep their fingerprint

When a request finishes, its boxes go to the back of the free queue, but they keep their fingerprint and their K and V. A later request can still reuse them.

The fingerprint is erased (evicted) only when the box is taken from the front of the queue for new data. That is why freed boxes go to the back: they stay reusable for as long as possible.

## It is on by default

```text
enable_prefix_caching = True     (vllm/config/cache.py:291)
```

## The win

```text
A 2,000-token system prompt, used by 100 requests:
without prefix caching:  2,000 × 100 = 200,000 tokens computed
with prefix caching:     2,000 (once) + only the new part of each request
```

Less compute also means each request gets its first token faster.

**In short:** full boxes get a fingerprint that includes everything before them. A new request with the same start finds the matching boxes and reuses them, so it only computes the new part.

---

[← Previous: Block pool](09-block-pool.md) | [Home](../README.md) | [Next: KV cache groups →](11-kv-cache-groups.md)
