# Step 8: Block table

## What it is

A block table is a list of box numbers for one request, in order. It tells where each part of the request's KV is.

Example: request A has 40 tokens, block size 16.

```text
block table of A = [7, 2, 9]

entry 0 → box 7 → tokens  0–15
entry 1 → box 2 → tokens 16–31
entry 2 → box 9 → tokens 32–39  (8 slots still empty)
```

## Reading a token

```text
entry = i ÷ 16        (whole number)
slot  = i % 16        (the remainder)
box   = block_table[entry]

Examples:
token 25 → 25 ÷ 16 = 1 rem 9 → block_table[1] = box 2, slot 9
token 35 → 35 ÷ 16 = 2 rem 3 → block_table[2] = box 9, slot 3
```

## Writing a new token (slot mapping)

To write, vLLM turns the box and position into one number, called the slot:

```text
slot = box × 16 + position

token 40 → entry 2 (box 9), position 8
        → slot = 9 × 16 + 8 = 152
```

The GPU code (kernel) then writes this token's K and V into slot 152 of each layer's array.

## Many requests: one table on the GPU

All running requests share one 2D table on the GPU. Each request is one row.

```text
row A: [7, 2, 9, -, -]
row B: [4, 1, -, -, -]
row C: [0, 3, 5, 8, -]
```

- Shape: `[max requests, max boxes per request]`.
- Each entry is an int32 number (`vllm/v1/worker/gpu/block_table.py:85`).

## Who fills it?

```text
scheduler (CPU)  decides which boxes each request gets
      │  sends the new box numbers
      ↓
worker (GPU)     updates the block table before each step
```

- One block table is shared by all layers (the same box number in every layer).
- Each KV cache group has its own block table (we learn groups in Step 11).

**In short:** the block table is the list of box numbers for each request. Token i lives in box `block_table[i ÷ 16]`, at slot `i % 16`. The scheduler decides the boxes, and the GPU keeps one row per request.

## Is the block table on the CPU or the GPU? Both.

- **CPU copy:** kept by the scheduler (the boss). It decides which boxes each request gets. This is the master copy.
- **GPU copy:** kept by the worker (the doer). The attention kernel can only read GPU memory fast, so it needs a copy on the GPU.

```text
every step:
  scheduler (CPU)  sends only the NEW box numbers
        ↓
  worker (GPU)     writes them into the request's row
        ↓
  attention kernel reads the GPU table
```

---

[← Previous: Blocks (boxes) and block size](07-blocks.md) | [Home](../README.md) | [Next: Block pool →](09-block-pool.md)
