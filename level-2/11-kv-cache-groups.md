# Step 11: KV cache groups

## The basic idea

- A group is a set of layers that share one block table.
- Box 7 in the block table means box 7 in every layer of the group.
- vLLM "regards these layers as one layer" (`KVCacheGroup`, `vllm/v1/kv_cache_interface.py:801`).

## One group: all layers behave the same

Llama-3-8B has 32 layers, and all of them are full attention (they look at all past tokens). So all 32 layers are in one group, with one block table.

```text
group 0: layers 0, 1, 2, ..., 31   → one block table
```

## Several groups: layers use memory differently

Some models mix different kinds of layers. Each kind uses memory in its own way, so each kind gets its own group and its own manager. All managers are in `vllm/v1/core/single_type_kv_cache_manager.py`:

| Manager | What the layer keeps | Example models |
| :--- | :--- | :--- |
| FullAttentionManager | all tokens | Llama, Qwen |
| SlidingWindowManager | only the last N tokens | gpt-oss, Gemma 3 |
| ChunkedLocalAttentionManager | only the tokens in its own chunk | Llama 4 |
| MambaManager | a fixed-size state, no growing KV | Qwen3-Next, Jamba |
| CrossAttentionManager | reads the encoder's output | Whisper |
| HiSparse managers (Host, Device, Hot) | host, device and hot copies of the KV | DeepSeek-V3.2 + HiSparse |

## Example: gpt-oss-20b

```text
group 0 (full):     layers 0, 2, 4, ..., 22
group 1 (sliding):  layers 1, 3, 5, ..., 23

Request A has one block table per group:
group 0: [7, 2, 9, 4, ...]   all boxes kept (full attention needs all tokens)
group 1: [0, 0, 0, 4, ...]   old boxes replaced by the null box (box 0)
```

The sliding layers only need the last 128 tokens, so their old boxes are given back and replaced by the null box.

## One shared pool, one box size

All groups take boxes from ONE block pool. So every box must be the same size in bytes.

If one kind of layer needs fewer bytes per token, vLLM makes its box hold more tokens, until the bytes match (`unify_kv_cache_spec_page_size`, `vllm/v1/core/kv_cache_planning.py:216`). Layers like Mamba, whose size does not grow with tokens, are padded instead.

```text
layer kind X: 4 KB per token × 16 tokens = 64 KB box
layer kind Y: 2 KB per token × 32 tokens = 64 KB box   (more tokens, same bytes)
```

## The coordinator keeps groups in step

The coordinator makes all groups agree (`vllm/v1/core/kv_cache_coordinator.py`):

- **UnitaryKVCacheCoordinator:** for models with 1 group.
- **HybridKVCacheCoordinator:** for models with many groups.

Example: a prefix-cache hit counts only if the reused tokens are valid in ALL groups.

## The whole picture

```text
Scheduler
   │
   ↓
KV cache manager
   │
   ↓
Coordinator  (keeps all groups in step)
   │
   ├──────────────────┬──────────────────┐
   ↓                  ↓                  ↓
group 0 manager    group 1 manager    group 2 manager
(full)             (sliding)          (...)
   │                  │                  │
   └──────────────────┴──────────────────┘
                      ↓
           ONE shared Block Pool
        (all boxes, same size in bytes)
```

**In short:** a group is a set of layers that share one block table. Layers that use memory differently get their own group and manager, but all groups share one block pool with same-size boxes, and the coordinator keeps them in step.

## Step 11 again, slowly (parts 1–4)

### Part 1: Why make a group?

Llama-3-8B has 32 layers. Request A uses boxes 7, 2, 9. How should vLLM write this down?

```text
Option A: one table per layer
  layer 0:  [7, 2, 9]
  layer 1:  [7, 2, 9]
  ...
  layer 31: [7, 2, 9]      ← 32 identical lists: wasted bookkeeping

Option B: one table shared by layers 0–31
  [7, 2, 9]                ← one list
```

vLLM uses option B. Box 7 means box 7 in every layer of the group.

This works for Llama because all 32 layers keep all tokens and use the same box size.

**Group** = layers that behave the same, sharing one block table.

### Part 2: When layers are different

gpt-oss-20b has two kinds of layers:

- Full layers (0, 2, ..., 22): keep all tokens.
- Sliding layers (1, 3, ..., 23): keep only the last 128 tokens.

```text
A 1,000-token request with 16-token boxes:
full layers:     need all 1,000 tokens  → 63 boxes
sliding layers:  need the last 128      → about 9 boxes
```

If both kinds shared one table:

- The sliding layers would be forced to lock 54 extra boxes each, in 12 sliding layers.
- If the sliding layers freed box 7, it would also be freed for the full layers, which still need it.

Solution: 2 groups, so 2 tables.

```text
group 0 (full):    [7, 2, 9, 4, 11, ...]
group 1 (sliding): [0, 0, 0, ..., 15, 3, 8]   old entries = null box (0)
```

Each group has its own manager:

| Manager | What it does |
| :--- | :--- |
| FullAttentionManager (group 0) | keeps every box |
| SlidingWindowManager (group 1) | drops boxes older than 128 tokens |

### Part 3: One shared pool

All groups borrow boxes from ONE block pool. This way, memory can move to whichever group needs it right now. So one box must be the same number of bytes in every group.

What is "one box"? It is the memory for K and V of 16 tokens, in one layer. For Llama-3-8B in bf16 that is 65,536 bytes. Box number 7 means box 7 in each layer of the group.

In gpt-oss, the full and sliding layers have the same heads and head size, so they save the same bytes per token (2 × 8 heads × 64 × 2 bytes = 2,048 bytes; a box of 16 tokens = 32,768 bytes for both). So there is nothing to fix. They only differ in how long they keep tokens.

A rare case: one kind of layer saves fewer bytes per token. Then vLLM puts more tokens in its box. Think of lockers:

```text
every locker = 64 liters

big items:   4 L × 16 = 64 L   → locker full ✅
small items: 2 L × 16 = 32 L   → locker half empty ❌

fix: put 32 small items in each locker
small items: 2 L × 32 = 64 L   → locker full ✅

32 small items: before the fix → 2 half-empty lockers
                after the fix  → 1 full locker
```

In the code: `unify_kv_cache_spec_page_size` (`vllm/v1/core/kv_cache_planning.py:216`). Layers like Mamba, whose size is fixed, get padding instead.

**Main point:** different behavior → different groups. All groups share one pool → same box size, which most models already have.

### Part 4: The coordinator (the team leader)

The coordinator keeps all groups working together (`vllm/v1/core/kv_cache_coordinator.py`).

```text
Scheduler
   ↓
KV cache manager
   ↓
Coordinator
   ├──→ group 0 manager: "give A 1 more box"
   └──→ group 1 manager: "give A 1 more box, drop old ones"
              ↓
       one shared pool
```

Its 3 jobs:

- Get boxes for every group, and check the pool has enough. If not, the request waits.
- Prefix-cache lookup that all groups agree on. Example: a 1,000-token prompt; the full group can reuse 992 tokens, the sliding group only 960. The coordinator picks 960.
- Free the boxes in every group when a request finishes.

Which coordinator is used:

| Coordinator | When it is used | Example |
| :--- | :--- | :--- |
| UnitaryKVCacheCoordinator | the model has 1 group | Llama |
| HybridKVCacheCoordinator | the model has many groups | gpt-oss |
| KVCacheCoordinatorNoPrefixCache | prefix caching is turned off | any model |

**In short:** a group shares one block table; different layer kinds get different groups; all groups share one pool with same-size boxes; the coordinator makes the groups agree.

**Level 2 complete.**

---

[← Previous: Prefix caching](10-prefix-caching.md) | [Home](../README.md) | [Next: MHA, MQA, GQA →](../level-3/12-mha-mqa-gqa.md)
