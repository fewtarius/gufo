# Qwen3.8 Flash-Next q8_0 KV cache

## What it is

`QWEN_KV_CACHE_TYPE=q8_0` stores the full-attention K/V rows in q8_0 instead
of F16. One binary16 scale and 32 signed codes per 32 elements: a row keeps
**53.125%** of its F16 bytes. The format and the numeric contract are in
[../../../kv-codec.md](../../../kv-codec.md); the codec itself is
model-agnostic and lives in `src/core/kv_codec/`.

Flash-Next is a second Qwen extension, so it reads the same variable the
Qwen3.5/3.8 runner does. One process's environment selects one format for the
whole family it loads.

```bash
QWEN_KV_CACHE_TYPE=q8_0 gufo serve llm --port 8080 \
  --model models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --context 262144
```

F16 is the default. The variable accepts `f16` or `q8_0` and rejects anything
else at model load, before a session declares its state. A checkpoint records
the format it was written with, so a q8_0 checkpoint is refused by an F16
session rather than restored into one.

## Why it matters here

Flash-Next is hybrid: 48 layers, and only every fourth one is full attention.
The other 36 hold recurrent state whose size does not grow with context. The
12 full-attention layers hold a row of `num_key_value_heads * head_dim` =
2 x 256 = 512 values per token, in a K plane and a V plane.

| | per token of context | at 262,144 | at 409,600 (YaRN 1.5625) |
| --- | ---: | ---: | ---: |
| F16 K/V | 24 KiB | 6.0 GiB | 9.4 GiB |
| q8_0 K/V | 12.75 KiB | 3.2 GiB | 5.0 GiB |

With the shared-Q8 MTP predictor loaded, add its own 1-layer F16 cache (2
KiB/token in both formats) plus the pooled block keys and the indexer ring:
about 27.5 KiB/token at F16 against 14.5 at q8_0. The switch buys the whole
difference in context capacity, which is what the long-context section of the
[model page](../../../models/qwen3.8-flash-next.md) is bounded by.

## What it covers, and what it does not

The switch moves the two full-context planes of the 12 full-attention layers.
It deliberately leaves alone:

- **The pooled block keys** (`block_k`): one F16 row per four-token block per
  layer, 768 bytes per token. Packing them would save less than the codec
  costs on a row that attention reads once per block.
- **The indexer ring** (`index_k`): F32 and bounded by `indexer_top_k`, not by
  context, so its size does not depend on the format.
- **The MTP predictor's cache**: 1 layer, kept F16 the way Inkling 2 keeps its
  drafter F16. A second packed path for one layer is not worth its risk.

## What it changes

The cache was already row-bytes driven - `state.Context({.row_bytes, .rows})`
- so the format only changes the number that goes in:

- **Sizing:** `KvRowBytes(kv_elements, kv_format())` replaces
  `AttentionKvDim() * sizeof(__half)`; the arena, the session state report and
  the load estimate all follow it.
- **Serializer:** `h.kv_format` joins `h.kv_row` in the header, and the
  serializer, the deserializer and the disk cache compute from the pair. A
  header from an older build reads as f16.
- **Writers:** `PrepareAttention` (rotated K) and `StoreKv` (V and unrotated
  K) encode the group instead of storing the halves.
- **Readers:** `AttentionKernel` and `WmmaCausalAttention` load an 8-half
  group through the shared decoder. The WMMA math and the online softmax are
  shared with F16.
- **Re-rotation:** `RerotateKeys` decodes, rotates and re-encodes, for the
  dynamic-YaRN path and for row copies out of a retained snapshot.
- **Identity:** the continuation layout takes its K/V row bytes from the
  format, and the identity carries the format, so a component cache written
  under one format is not reused under the other.

`kernels/rocm/kv_row.hpp` is only Flash-Next's addressing; the arithmetic is
the shared device codec, so the contract has one home.

## Verified

**Selection and row size.** `qwen38_flash_next.kv_format` checks the default,
both accepted values, four refused ones, the ordinal round trip, and
`KvRowBytes(512, q8_0) = 544`.

**Against the host codec.** `qwen38_flash_next.kv_q8_ops` runs every writer
and reader on the device over the model's real geometry and compares them to
an F16 cache built from the same inputs:

- `StoreKv` round trip: 0.5 of a block step.
- `PrepareAttention`: decoded packed rows against the F16 rows within one
  step; queries and gates bitwise identical.
- Both readers over the same rows: attention output within the packed row's
  own quantisation.
- `RerotateKeys` into a target scaling against a cache built at that scaling
  directly: within two block steps, the cost of decoding and re-encoding.

The rerotation case also caught a real defect: the kernel had taken the row
number as an offset into a buffer the caller had already offset. The
production callers offset the plane and pass the absolute row, which is what
`CopyNativeKeys` always did; the test now does the same.

**Not yet run against a real Flash-Next checkpoint.** The target model is on
the Nimo Axis N161, not on the deck this was written on. The unit and device
tests use the model's declared geometry, and the production engine builds with
the switch, but the first real serve is still owed. `llm serve --kv-cache
q8_0` is the check: the engine parses `QWEN_KV_CACHE_TYPE`, a deep prompt
returns coherent output, and `/proc/<pid>/environ` carries the variable.
