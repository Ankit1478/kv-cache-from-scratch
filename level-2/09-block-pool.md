# Step 9: Block pool

## What it is

The block pool is the manager of all boxes. It lives on the CPU, inside the scheduler (`BlockPool`, `vllm/v1/core/block_pool.py`).

It holds no K or V numbers. It only keeps a small note about each box.

## The note for each box

Each box has one note, called `KVCacheBlock` (`vllm/v1/core/kv_cache_utils.py:159`):

- **block_id:** the box number.
- **ref_cnt:** how many requests are using this box right now.
- **block_hash:** a fingerprint of the tokens in the box, so the box can be reused by a request with the same prompt.
- **prev / next links:** used to keep the box in the free queue line.

## What ref_cnt means

A box goes back to the free queue only when ref_cnt becomes 0.

| ref_cnt | What it means |
| :---- | :---- |
| 0 | free: no request uses it; it waits in the free queue |
| 1 | one request is using it |
| 2 | two requests share it (for example, the same prompt) |

## The block pool's jobs

These are the main jobs (all in `vllm/v1/core/block_pool.py`):

| Job (function) | What it does |
| :---- | :---- |
| `get_new_blocks` | takes boxes from the front of the free queue; sets ref_cnt = 1 |
| `free_blocks` | ref_cnt − 1; if it becomes 0, the box goes to the back of the free queue |
| `touch` | ref_cnt + 1; used when a request reuses a box |
| `cache_full_blocks` | saves the fingerprint (block_hash) of a full box |
| `get_cached_block` | looks up a fingerprint to find a box that can be reused |
| `get_num_free_blocks` | tells the scheduler how many free boxes are left (is there room?) |

## Example

```text
free queue: [1, 2, 3, 4]

A starts          → gets boxes 1, 2          box 1: ref 1   box 2: ref 1
B, same prompt    → reuses box 1 (touch)     box 1: ref 2
                    gets new box 3           box 3: ref 1

A finishes        → box 1: ref 2 → 1  (B still uses it, stays)
                    box 2: ref 1 → 0  (goes to the back of the free queue)

free queue: [4, 2]
```

## The null box

Box 0 is special. At startup, vLLM takes it out and keeps it as a "nothing here" placeholder (`vllm/v1/core/block_pool.py:170`). It is used, for example, by sliding-window layers in place of boxes they have dropped. It never holds real data.

**In short:** the block pool is the CPU manager of all boxes. It keeps a note per box (id, ref_cnt, fingerprint), hands out boxes from the front of the free queue, and takes them back when ref_cnt reaches 0.

---

[← Previous: Block table](08-block-table.md) | [Home](../README.md) | [Next: Prefix caching →](10-prefix-caching.md)
