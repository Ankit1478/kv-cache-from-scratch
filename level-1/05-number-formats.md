# Step 5: Number formats and bytes

## Bits and bytes

- **A bit** is the smallest piece of computer memory. It is either 0 or 1.
- **A byte** is 8 bits.

Every number in the KV cache is saved using some bits. Fewer bits = less memory, but less exact.

## How a decimal number is saved (a "float")

A float is saved in three parts:

- **Sign:** is it + or −?
- **Exponent:** the range. How big or how small the number can be.
- **Mantissa:** the precision. How much detail the number has.

```text
Example:  −1.25 × 2³
           │  │     │
        sign  │     exponent (range)
              mantissa (detail)
```

## The common formats

More exponent bits = bigger range. More mantissa bits = more detail.

| Format | Bytes | Exponent / mantissa bits | What it is good at |
| :---- | :---- | :---- | :---- |
| float32 | 4 | 8 / 23 | very exact |
| float16 | 2 | 5 / 10 | good detail, but small range |
| bf16 | 2 | 8 / 7 | same range as float32, less detail (default for most models) |
| fp8 e4m3 | 1 | 4 / 3 | more detail |
| fp8 e5m2 | 1 | 5 / 2 | more range |

bf16 is the default for most models today.

## Scales, explained simply

fp8 is so small that it cannot hold real values well by itself. So it needs a scale.

Think of a map. A real road is 5 km long. On the map, it is drawn as 5 cm. At the bottom, the map says "1 cm = 1 km". That line is the scale. It turns the small drawing back into the real size.

```text
real value = stored value × scale
   5 km    =    5 cm      × (1 km per cm)
```

Why does DeepSeek use 4 scales per token?

- Each token has 512 numbers. DeepSeek gives one scale to every 128 numbers: 512 ÷ 128 = 4 scales.
- One scale for all 512 numbers: if one number is very big, the small numbers get squashed toward 0 and lose detail.
- One scale for every number: very exact, but 512 × 4 bytes = 2,048 bytes, more than the data itself.
- One scale for every 128 numbers: exact enough, and it costs only 4 × 4 = 16 bytes.

Each scale is a float32, so each scale takes 4 bytes.

## Kinds of scales

- **Per-tensor:** one scale for a whole big table of numbers.
- **Per-block:** one scale for each small chunk. DeepSeek uses one scale per 128 numbers.
- **Per-token-head:** one scale for each token and each head.

## Choosing the KV cache format in vLLM

```bash
vllm serve MODEL --kv-cache-dtype fp8
```

Some options (the full list is in `vllm/config/cache.py`, line 44):

- **auto:** the same format as the model (usually bf16).
- **fp8, fp8_e4m3, fp8_e5m2:** 1 byte per number.
- **fp8_ds_mla:** DeepSeek's own format, 656 bytes per token.
- **Some 4-bit formats** (even smaller).

## What it changes: memory

```text
Llama-3-8B, 128K-token request:
bf16:  128 KB per token  →  about 16 GB
fp8:    64 KB per token  →  about  8 GB
```

With fp8, the same GPU memory holds about 2× more requests.

**In short:** a number format decides how many bytes each number takes. Fewer bytes = more requests fit, but less detail; fp8 uses scales to stay accurate.

---

[← Previous: Why the KV cache exists](04-why-kv-cache.md) | [Home](../README.md) | [Next: KV math for a normal model →](06-kv-math.md)
