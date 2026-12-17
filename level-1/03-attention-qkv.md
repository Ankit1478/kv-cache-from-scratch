# Step 3: Attention (Q, K, V)

## A library example

Think of attention like searching in a library:

- **Q (query)** = what you type in the search box.
- **K (key)** = the title on each book.
- **V (value)** = what is inside each book.

You compare your search (Q) with every title (K). The books that match well give you more of their content (V).

## Example: "I love cats"

The model is working on "cats". It looks back at "I", "love", and "cats" itself.

```text
1) score = Q(cats) · K(each token)
     "I"    → 2.0
     "love" → 3.0
     "cats" → 1.0

2) softmax turns the scores into percentages
     "I"    → 24%
     "love" → 67%
     "cats" →  9%

3) result = 0.24 × V(I) + 0.67 × V(love) + 0.09 × V(cats)
```

"love" matters most for "cats", so it gives the most.

## Why only K and V are saved

Q is used only once: when this token is the one doing the looking. K and V are used again by every later token, when it looks back. So the model saves K and V, and throws Q away.

## Heads

A layer does not do this only once. Llama-3-8B has 32 heads. Each head does its own attention and looks for something different (for example, one head may follow grammar, another may follow names). Their results are joined at the end (Step 6 in Step 2b).

**In short:** attention compares this token's Q with every past K, turns the scores into percentages, and mixes the past V's. Only K and V are saved, because later tokens need them.

---

[← Previous: Inside one layer](02-inside-one-layer.md) | [Home](../README.md) | [Next: Why the KV cache exists →](04-why-kv-cache.md)
