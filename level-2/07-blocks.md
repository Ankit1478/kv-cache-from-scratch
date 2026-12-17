# Level 2: How vLLM stores the KV cache

Level 1 showed what the KV cache is. Level 2 shows how vLLM puts it into GPU memory.

# Step 7: Blocks (boxes) and block size

## The old way: one long strip per request

Before vLLM, each request got one long strip of memory, big enough for the longest answer it might ever write (for example 2,048 tokens). The memory was reserved at the start, even if the request used only a little.

```text
Request A: [■■■■□□□□□□□□□□□□□□□□□□□□□□□□□□□□]  uses 200, reserved 2,048
Request B: [■■□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□]  uses 100, reserved 2,048

■ = used    □ = reserved but empty
```

Most of the strip stayed empty. 60–80% of the memory was wasted.

## The vLLM idea: small boxes (PagedAttention)

vLLM copies an old idea from how computers manage RAM (called "pages"). It cuts the KV memory into many small boxes of the same size. A request gets a new box only when it needs one.

```text
box:  0     1     2     3     4     5     6     7     8     9
     [  ]  [B ]  [A ]  [  ]  [B ]  [  ]  [  ]  [A ]  [  ]  [A ]

Request A → boxes 7, 2, 9
Request B → boxes 4, 1
```

- The boxes do not need to be next to each other.
- Only the last box of a request can be partly empty.
- Empty boxes can go to any request.

This idea is called PagedAttention.

## Block size

Block size = how many tokens fit in one box.

- The usual default on NVIDIA GPUs is 16 tokens.
- DeepSeek's FlashMLA sparse attention needs 64 tokens.

## Bytes in one box

```text
Llama-3-8B, bf16, one layer, block size 16:
4,096 bytes per token × 16 tokens = 65,536 bytes = 64 KB
```

## How many boxes does a request need?

```text
boxes = tokens ÷ 16, rounded up

300 tokens ÷ 16 = 18.75 → 19 boxes
19 boxes × 16 = 304 slots → 4 slots empty
```

## How much is wasted?

The same 300-token request:

| | Old way (one long strip) | vLLM (boxes of 16) |
| :---- | :---- | :---- |
| Slots reserved | 2,048 | 304 (19 boxes) |
| Slots used | 300 | 300 |
| Wasted | 1,748 (85%) | 4 (about 1%) |

## Why it matters

Less waste means more requests fit in the same GPU memory at the same time. That is the main reason vLLM is fast.

**In short:** vLLM cuts KV memory into small, equal boxes (blocks) and gives a request a new box only when it needs one. Only the last box can be partly empty, so almost nothing is wasted.

# Step 7b: Normal attention vs PagedAttention

Here we compare the old way (normal attention with one long strip) and the vLLM way (PagedAttention with boxes), step by step.

## 1. Normal attention, step by step (tiny example)

A tiny model: 1 layer, 1 head. Prompt "I love cats". The request may have at most 8 tokens, so it gets 8 slots.

**Step 1. Reserve:** at the start, the request gets one K strip and one V strip, each with 8 slots.

```text
slot:      0      1      2      3      4      5      6      7
K strip: [    ] [    ] [    ] [    ] [    ] [    ] [    ] [    ]
V strip: [    ] [    ] [    ] [    ] [    ] [    ] [    ] [    ]
```

**Step 2. Prefill "I love cats":** the model makes K and V for the 3 tokens and writes them in slots 0, 1, 2. Then it predicts "are".

```text
K strip: [ I  ] [love] [cats] [    ] [    ] [    ] [    ] [    ]
```

**Step 3. Decode "are":** the model writes K and V of "are" in slot 3, reads slots 0–3 for attention, and predicts "cute".

```text
K strip: [ I  ] [love] [cats] [are ] [    ] [    ] [    ] [    ]
```

**Step 4. Finish:** the answer ends at 5 tokens. Slots 5, 6, 7 were never used, but they were locked the whole time.

```text
K strip: [ I  ] [love] [cats] [are ] [cute] [ ✗  ] [ ✗  ] [ ✗  ]
                                            never used, but locked
```

How to find token i: strip start + i. This is easy only because the strip is one continuous piece.

## 2. The same thing with 32 layers (Llama-3-8B)

Now a real model: Llama-3-8B, 32 layers, max length 2,048 tokens.

- Each layer gets its own strip for each request. It is not one strip for all layers.
- One slot (K and V of one token, one layer) = 4,096 bytes.
- One layer's strip = 2,048 × 4,096 = 8 MB.
- 32 layers = 32 × 8 MB = 256 MB, for one request.
- Every layer writes the new token at the same position in its own strip.

```text
layer 0 : [I][love][cats][are][cute][ ][ ][ ] ... [ ]   2,048 slots
layer 1 : [I][love][cats][are][cute][ ][ ][ ] ... [ ]   2,048 slots
  ...
layer 31: [I][love][cats][are][cute][ ][ ][ ] ... [ ]   2,048 slots
```

If the answer finishes at 5 tokens, it used only 5 × 4,096 × 32 = 640 KB of its 256 MB. That is 99.7% wasted.

## 3. Where exactly is the waste?

After prefill of "I love cats":

```text
each layer:  slots 0–2 used,  slots 3–2,047 empty but locked
32 layers:   96 slots used,   65,440 slots empty but locked
```

The computing is not wasted. The waste is the empty slots that are reserved and locked, so no other request can use them.

Restaurant example: you book 20 seats, but only 2 people come. 18 seats stay empty, and no one else can sit there.

## 4. Why reserve the maximum, even for "Hi"?

- The model does not know how long the answer will be.
- The strip must be one continuous piece, so it cannot grow later. So it must be made big enough for the longest answer from the start.

## 5. Why continuous strips are bad: 3 problems

**Problem 1. Reserve the maximum:** most of the strip is wasted (see above).

**Problem 2. Gaps (fragmentation):** free memory gets cut into small gaps between strips.

```text
free gaps: [ 500 free ] used [ 800 free ] used [ 700 free ]
total free = 2,000 slots,  but a new request needs 2,048 in ONE piece
→ it cannot start, even though memory is almost enough
```

**Problem 3. No sharing:** if 100 requests start with the same 500-token system prompt, the same K and V are stored 100 times.

Boxes fix all 3 problems:

| Problem | Continuous strips | Boxes (PagedAttention) |
| :---- | :---- | :---- |
| 1. Reserve the maximum | lock 2,048 slots from the start | take one box only when needed |
| 2. Gaps (fragmentation) | need one big continuous piece | any free box works, anywhere |
| 3. No sharing | same prompt stored 100 times | requests can point to the same boxes |

## 6. How PagedAttention solves it

Same request, "I love cats", but now with boxes of 16 slots.

```text
start:      block table = [ ]                (empty, nothing locked)
prefill:    take box 7 → block table = [7]
            box 7: [I][love][cats][ ][ ]...[ ]   3 used, 13 empty
decode:     "are", "cute", ... keep filling box 7
17th token: box 7 is full → take box 2 → block table = [7, 2]
finish:     boxes 7 and 2 go back to the free list right away
```

Compare at 5 tokens:

| At 5 tokens | Normal | PagedAttention |
| :---- | :---- | :---- |
| Slots locked per layer | 2,048 | 16 |
| Slots wasted per layer | 2,043 | 11 |
| Locked for all 32 layers | 256 MB | 2 MB |

Hotel example: the normal way locks 100 rooms when you arrive. PagedAttention gives you one room at a time, only when you need the next one.

So: box 1 is full → take box 2 → box 2 is full → take box 3. The only waste is in the last box, at most 15 empty slots.

## Same math, plus a lookup table

The attention math is the same in both ways. PagedAttention = normal attention + a lookup table (the block table).

```text
Example: where is token 25? (block table = [7, 2])
25 ÷ 16 = 1, remainder 9
→ block_table[1] = box 2,  slot 9
```

## 7. How vLLM cuts the GPU memory into boxes

```text
1. measure free GPU memory          → about 55 GB
2. one box for all 32 layers         → 64 KB × 32 = 2 MB
3. number of boxes                   → 55 GB ÷ 2 MB ≈ 28,000 boxes
```

vLLM makes one big array (tensor) for each layer, with this shape:

```text
[2, 28,000, 16, 8, 128]
 │    │     │   │   └─ head_dim (numbers per head)
 │    │     │   └───── KV heads
 │    │     └───────── tokens per box
 │    └─────────────── number of boxes
 └──────────────────── K or V
```

- A box is just an index into this array: box N starts at N × 64 KB.
- The same box number is used in every layer, so one block table works for all 32 layers.
- One layer's array ≈ 1.7 GB; × 32 layers ≈ 55 GB.
- Newer vLLM may make one big raw chunk of memory and give each layer a "view" into it. The idea is the same.
- vLLM keeps a free list: the numbers of all boxes not in use.

## 8. What is inside one box?

One box = K and V of 16 tokens, for one layer. Each token has 8 heads × 128 numbers.

```text
box 7 (layer 0):
  slot 0 = "I"      K: 8 × 128 numbers,  V: 8 × 128 numbers
  slot 1 = " love"  K: 8 × 128 numbers,  V: 8 × 128 numbers
  slot 2 = " cats"  ...
  ...
  slot 15

16 × 8 × 128 × 2 (K and V) = 32,768 numbers × 2 bytes = 64 KB
```

Box 7 in layer 1 holds the same tokens, but with different numbers (each layer makes its own K and V).

## 9. What if a box is full?

**Case 1. One box is full:** take a new box from the free list. Easy.

**Case 2. All boxes are used** (GPU memory is full):

- The scheduler stops starting new requests.
- It preempts (pauses) the newest running request and frees its boxes.
- Later, that request comes back and its K and V are computed again. Prefix caching may help it skip some of this work.
- Another option: move KV to CPU memory (offload) instead of throwing it away.

**In short:** normal attention locks one long strip per layer for the longest possible answer, so most of it is wasted. PagedAttention gives small boxes one at a time and finds tokens with a block table, so only the last box can be partly empty.

## How vLLM picks a free box (not random)

All free boxes wait in a line called the free queue.

```text
free queue: [0, 1, 2, 3, 4, 5, ...]
```

- A request takes boxes from the front of the line (`free_block_queue.popleft_n`, `vllm/v1/core/block_pool.py:719`).

```text
request A needs 1 box  → gets box 0
request B needs 2 boxes → gets boxes 1, 2
free queue: [3, 4, 5, ...]
```

- When a request finishes, its boxes go to the back of the line (`append_n`, line 776).

```text
A finishes → free queue: [3, 4, 5, ..., 0]
```

- Over time the box numbers look scattered (like 7, 2, 9). That is only because requests finish at different times, not because vLLM picks randomly.
- Freed boxes go to the back because they still hold old K and V. A new request with the same prompt can reuse them (prefix caching, Step 10).
- So the box that was freed the longest time ago is reused first. This is called LRU: least recently used.

---

[← Previous: KV math for a normal model](../level-1/06-kv-math.md) | [Home](../README.md) | [Next: Block table →](08-block-table.md)
