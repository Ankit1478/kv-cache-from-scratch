# Step 16: Mamba / linear attention: a state instead of KV

## The problem

Attention saves K and V for every token, so the KV cache grows forever:

```text
1K tokens   → 1K slots
128K tokens → 128K slots
```

## The idea: one fixed-size state

Instead of saving every token, keep one summary of fixed size, called the state. Each new token updates it:

```text
state₀ ─"I"→ state₁ ─"love"→ state₂ ─"cats"→ state₃
```

The state is the same size for 10 tokens or for 1,000,000 tokens.

Think of a diary. Attention keeps every page you ever wrote. Mamba keeps just one summary note, and rewrites it every day.

## What is inside the state (Mamba2)

- **Conv state:** the last few tokens (for example, 4).
- **SSM state:** a big summary matrix of everything so far.

In vLLM this is described by `MambaSpec`, which lists the shapes and dtypes of these parts (`vllm/v1/kv_cache_interface.py:682`).

## The trade-off

Attention vs Mamba:

| | Attention | Mamba |
| :--- | :--- | :--- |
| Memory per request | grows with every token | fixed |
| Cost per new token | grows with every token | fixed |
| Exact recall of old tokens | very good | weaker |

## Hybrid models

Most new models mix both kinds of layers:

| Model | Mix |
| :--- | :--- |
| Jamba | Mamba + attention layers |
| Qwen3-Next | 3 linear (Gated DeltaNet) : 1 full attention |
| Nemotron-H, Granite 4.0, Falcon-H1 | Mamba2 + some attention layers |

Linear attention (like Gated DeltaNet) is stored the same way: as a fixed-size state.

## How vLLM stores it

- Mamba layers get their own group, with `MambaManager` (`vllm/v1/core/single_type_kv_cache_manager.py:2063`).
- Each request needs one state box.
- Because all groups share one pool, the state box is padded to match the attention box size (`mamba_page_size_padded`, `vllm/config/cache.py:324`).

```text
Example: a request at 10,000 tokens (box of 16 tokens):
attention table: [7, 2, 9, ...]   625 boxes, and it keeps growing
mamba table:     [15]             1 box, fixed
```

## Prefix caching is harder

Attention keeps every token, so any prefix can be reused. Mamba has only ONE state: the state at the end. The state for an earlier point is gone.

So vLLM saves checkpoints: copies of the state at box boundaries (every `mamba_block_size` tokens). A new request with the same start resumes from the latest matching checkpoint.

**In short:** Mamba and linear attention keep one fixed-size state per request instead of K and V for every token. Memory does not grow, but exact recall is weaker, so most models mix them with some attention layers. vLLM gives them their own group and one padded state box per request.

## Example: "ankit is good boy he eat rice"

7 tokens: ankit, is, good, boy, he, eat, rice.

**Attention** keeps every token:

```text
[ankit] [is] [good] [boy] [he] [eat] [rice]     7 slots, and it keeps growing
```

At "he", attention looks back and finds "ankit" exactly.

**Mamba** keeps one running summary, rewritten after every token:

```text
start  → (empty)
ankit  → "a person named Ankit"
is     → "Ankit is ..."
good   → "Ankit is good ..."
boy    → "Ankit, a good boy"
he     → "he = Ankit (good boy)"
eat    → "Ankit eats ..."
rice   → "Ankit, good boy, eats rice"
```

- The old tokens themselves are thrown away. Only the summary is kept.
- At "he", Mamba asks the summary who "he" is.
- The real state is a matrix of numbers. The words here only show what it remembers.

Memory used:

| Tokens | Attention | Mamba |
| :--- | :--- | :--- |
| 7 | 7 slots | 1 state |
| 1,000 | 1,000 slots | 1 state |
| 1,000,000 | 1,000,000 slots | 1 state |

**The weakness:** 100,000 tokens later, ask "what was the exact 3rd word?". Attention still has "good" ✅. Mamba may have lost it ❌.

## Asking later: "is he good?"

- Short text: both answer "yes".
- Long text, with 100,000 tokens about cricket, weather and food in between:

```text
attention: "good" is still in its slot      → "yes" ✅ (exact)
Mamba:     the fixed-size summary was rewritten again and again,
           so "good" may have faded         → "not sure" or wrong ❌
hybrid (e.g. Qwen3-Next): mostly linear layers, but a few attention
           layers still find "good" exactly → "yes" ✅, and memory is saved
```

**Level 3 complete.**

---

[← Previous: Sparse attention + indexer](15-sparse-attention-indexer.md) | [Home](../README.md) | Next: Tensor parallel (coming next)
