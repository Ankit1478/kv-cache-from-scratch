# Step 2: Inside one layer

## A model is a stack of layers

A model is not one big block. It is a stack of many layers, one on top of the other. Each layer takes the numbers from the layer before, changes them a little, and passes them on.

```text
token id
   ↓
Embedding      (turns the token id into a vector: a list of numbers)
   ↓
Layer 1
   ↓
Layer 2
   ↓
  ...          (Llama-3-8B has 32 layers)
   ↓
Layer 32
   ↓
Output head    (gives a score to every possible next token, and we pick the best)
```

A vector is just a list of numbers that describes the token. The embedding turns each token id into one vector. The output head turns the last vector back into a guess for the next token.

## What is inside one layer?

Every layer has the same two main parts, in this order:

```text
input from the layer before
   ↓
1. Attention   (looks at OTHER tokens to get context)
   ↓
2. MLP         (thinks about THIS token alone)
   ↓
output to the next layer
```

## Part 1: Attention

Attention lets a token look back at the tokens before it, to understand what is going on.

Example: when the model works on "cats" in "I love cats", attention looks back at "I" and "love". Now it knows who loves the cats.

Attention is the only part that needs to remember past tokens. It keeps that memory in the KV cache. (We learn the KV cache in Step 4.)

## Part 2: MLP

The MLP works on one token by itself. It does not look at other tokens. So it needs no memory of the past, and it stores nothing.

## Two small helpers

- **Norm:** keeps the numbers in a steady range, so they do not grow too big or too small.
- **Residual:** adds the input back to the output, so earlier information is not lost.

**In short:** a layer = attention (needs the KV cache) + MLP (no cache).

# Step 2b: Everything inside one layer (Llama-3-8B)

Now we open one layer and look at every part inside it. We use a real model, Llama-3-8B, so every number here is real.

## Real sizes in Llama-3-8B

These are the real sizes. We use them in every step below.

| What | Size | What it means |
| :---- | :---- | :---- |
| Layers | 32 | the model is a stack of 32 layers |
| Hidden size | 4,096 | each token is a list of 4,096 numbers |
| Query heads | 32 | 32 "readers" that each look back at past tokens |
| KV heads | 8 | only 8 sets of K and V are saved, shared by the 32 query heads |
| Head size (head_dim) | 128 | each head works with 128 numbers |
| MLP inner size | 14,336 | the MLP makes the list bigger (14,336) while it thinks |

## The full layer, step by step

One token goes through these 10 steps in every layer. The two arrows on the right show the residual: the layer saves a copy of the numbers, and adds it back later.

```text
x  (one token = 4,096 numbers)
   │
   ├────────────────────────────┐  save a copy
   ↓                            │
1. RMSNorm                      │
   ↓                            │
2. Make Q, K, V                 │
   ↓                            │
3. RoPE (add position)          │
   ↓                            │
4. Save K, V in the KV cache    │
   ↓                            │
5. Attention                    │
   ↓                            │
6. Output projection            │
   ↓                            │
7. Residual  ←──────────────────┘  add the copy back
   │
   ├────────────────────────────┐  save a copy
   ↓                            │
8. RMSNorm                      │
   ↓                            │
9. MLP (SwiGLU)                 │
   ↓                            │
10. Residual  ←─────────────────┘  add the copy back
   ↓
to the next layer
```

## Each step explained

**Step 1. RMSNorm:** think of it as a volume knob. It makes the 4,096 numbers not too loud and not too quiet, so the next steps work well.

**Step 2. Make Q, K, V:** the layer multiplies the token's numbers by three learned tables (called weights). This makes three new lists:

- **Q (query)** = "what am I looking for?" → 32 heads × 128 = 4,096 numbers
- **K (key)** = "what do I contain?" → 8 heads × 128 = 1,024 numbers
- **V (value)** = "what do I give if I am picked?" → 8 heads × 128 = 1,024 numbers

K and V are smaller than Q because the 8 KV heads are shared by the 32 query heads. (We learn this in Step 12.)

**Step 3. RoPE:** it turns (rotates) Q and K a little, by an angle that depends on the token's position. So when two tokens are compared, the model also knows how far apart they are.

**Step 4. Save K, V:** K and V go into the KV cache. Later tokens can look back at this token without making its K and V again. This is the only thing a layer saves.

**Step 5. Attention:** the token looks back at every earlier token (and itself):

- score = Q · K: multiply the numbers pair by pair and add them up. A big score means "this past token matches what I am looking for".
- softmax: turns the scores into percentages that add up to 100%.
- answer = a mix of the V's, using those percentages.

Example: working on "cats" in "I love cats":

```text
"I"    → 30%
"love" → 60%
"cats" → 10%
answer = 0.30 × V(I) + 0.60 × V(love) + 0.10 × V(cats)
```

**Step 6. Output projection:** each of the 32 heads gives 128 numbers. They are joined together (32 × 128 = 4,096) and passed through one more weight table that mixes them. The result is 4,096 numbers again.

**Step 7. Residual:** `x = x + attention_output`. The layer adds back the copy it saved at the start, so the original information is not lost.

**Step 8. RMSNorm:** the volume knob again, before the MLP.

**Step 9. MLP (SwiGLU):** this part thinks about this token alone:

- gate: 4,096 → 14,336 numbers (then a soft on/off switch called SiLU)
- up: 4,096 → 14,336 numbers
- gate × up, number by number
- down: 14,336 → 4,096 numbers

Most of the model's knowledge (facts, grammar, skills) lives in the MLP weights. The MLP saves nothing.

**Step 10. Residual:** `x = x + mlp_output`. Then x goes to the next layer.

## What one layer saves per token

```text
K: 8 heads × 128 = 1,024 numbers
V: 8 heads × 128 = 1,024 numbers
total            = 2,048 numbers
in bf16 (2 bytes each): 2,048 × 2 = 4,096 bytes
```

So each token costs 4,096 bytes in each layer. With 32 layers, that is 4,096 × 32 = 131,072 bytes (128 KB) per token.

**In short:** a layer cleans the numbers, makes Q, K and V, saves K and V, looks back with attention, then thinks with the MLP. It saves only K and V: 4,096 bytes per token in Llama-3-8B.

## One layer as a picture

This is the whole layer in one picture. Read it from top to bottom.

```text
x  (this token: 4,096 numbers)
│
├──────────────────► copy A (kept for later)
↓
RMSNorm
↓
├────────────────┬────────────────┐
↓                ↓                ↓
Q = x · Wq       K = x · Wk       V = x · Wv
(32×128 = 4,096) (8×128 = 1,024)  (8×128 = 1,024)
↓                ↓                │
RoPE             RoPE             │
│                ↓                ↓
│        ┌──────────────────────────────┐
│        │ KV cache (GPU memory)        │
│        │  write: this token's K, V    │
│        │  read:  K, V of past tokens  │
│        └──────────────┬───────────────┘
↓                       ↓
Attention (32 heads): score = Q · K → softmax → mix of V's
↓
Output projection (32 × 128 → 4,096)
↓
(+) ◄────────────── copy A        (residual 1)
│
├──────────────────► copy B (kept for later)
↓
RMSNorm
↓
MLP (SwiGLU): gate and up 4,096 → 14,336, gate × up, down → 4,096
↓
(+) ◄────────────── copy B        (residual 2)
↓
to the next layer
```

How to read it:

- Go from top to bottom. This is one token passing through one layer.
- The box in the middle is the only place where the layer touches saved memory. It writes this token's K and V, and reads the K and V of past tokens.
- "copy A" and "copy B" are the residual. The layer keeps a copy of the numbers and adds it back at (+), so nothing is lost.

---

[← Previous: Tokens](01-tokens.md) | [Home](../README.md) | [Next: Attention (Q, K, V) →](03-attention-qkv.md)
