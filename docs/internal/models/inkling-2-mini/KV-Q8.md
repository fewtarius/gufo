# Inkling 2 Mini q8_0 KV cache

## What it is

`INKLING_KV_CACHE_TYPE=q8_0` stores the attention K/V rows in q8_0 instead of
F16. One binary16 scale and 32 signed codes per 32 elements: a row keeps
**53.125%** of its F16 bytes. The format and the numeric contract are in
[../../../kv-codec.md](../../../kv-codec.md); the codec itself is
model-agnostic and lives in `src/core/kv_codec/`.

```bash
INKLING_KV_CACHE_TYPE=q8_0 gufo serve llm --port 8080 \
  --model models/Inkling-2-Mini-UD-Q4_K_XL.gguf
```

F16 is the default. The variable accepts `f16` or `q8_0` and rejects anything
else at model load. `kv_dtype=` in the runner's capability output names the
format in use, and a checkpoint records it, so a q8_0 checkpoint is refused by
an F16 session rather than restored into one.

## Why this model needs it

Inkling keeps K/V for all 48 visits of every token: 8 global visits that hold
the whole history and 40 window visits that hold a ring. At the model's native
1,048,576-token context the K/V rows are effectively the whole session state,
so the cache decides whether a session fits at all.

Measured on the Steam Deck (24 GiB total, `gufo prompt` fit refusal, December
2026), per session at native context:

| | state per session |
| --- | ---: |
| F16 | 35,203,234,792 bytes (32.8 GiB) |
| q8_0 | 18,703,891,432 bytes (17.4 GiB) |

**46.9% less.** Neither format fits one session at native context on this
device, but q8_0 brings it within reach of a smaller one, and it is what makes
several concurrent sessions possible where F16 allows one.

## What serves instead

Without `--context` the window is chosen from what the device has left once
the weights and a drafter are resident: the loader multiplies the per-context
session state by `--sessions`, binary-searches the largest window inside the
heap minus the weight reserve (1 GiB), and lands on a 4096-token boundary below
the exact fit. The same run on the deck serves at 155,648 tokens:

```
event=context_clamped native=1048576 context=155648 sessions=1
session_bytes=3158999040 free_bytes=4236193792 reserve_bytes=1059048448
```

The arithmetic is `src/core/hip/context_fit.hpp`, shared with the Qwen clamp so
both families round, floor and refuse the same way. A `--context` the device
cannot back is the operator's call: the load refuses it with the numbers rather
than reducing it.

## What it changes

The rows are addressed as bytes with a byte row stride. `SlotEntry` carries a
`q8` flag, `AttnArgs` and `PrefillAttn` carry one too, and each writer and
reader picks its path:

- **Decode KV write** (`kvprep_block`): one warp covers one 32-value block, so
  the block's absmax is a warp reduction (`KvQ8StoreWarp`).
- **Prefill KV write** (`k_kv_write`, `k_kv_conv_write`): each lane owns four
  consecutive elements and eight lanes fill a block
  (`KvQ8StoreQuad`). `q8` is a launch-time constant per session, so the branch
  is warp-uniform.
- **Attention**: every K and V read goes through `LoadRow8<Q8>` /
  `LoadRow4<Q8>`, which reconstruct the group on the way from global memory
  into registers. Everything after that - the WMMA math, the online softmax -
  is shared with F16.
- **The drafter stays F16.** Its 3 layers have their own store and attention
  kernels, and 3 layers of saving is not worth a second path.

`src/models/inkling2/hip/kv_q8.hpp` is only Inkling's addressing; the
arithmetic is the shared device codec, so the contract has one home.

## Verified

**Against the host codec.** `inkling2.kv_q8` (in
`src/models/inkling2/tests/kv_q8/`) runs both store mappings and the group
loader on the device and compares them to `kv_codec::EncodeRow` and
`DecodeRow` byte for byte, including an exact rounding tie, an all-zero block
and a block with one dominant value.

It found a real bug while being written. `KvQ8StoreQuad` was written for four
lanes per block; a warp covers a 128-element head, so eight lanes share a
block. With four, lanes 4-7 overwrote lanes 0-3's codes and each scale covered
16 values instead of 32. The test caught it as a byte mismatch on the first
run.

**Checkpoints round-trip bit for bit.** `inkling2_cache_test` under q8_0 passed
its chunk-invariance section: 22 chunkings of 1,853 tokens and 2 restores equal
one prefill, logits and 4 decode steps, `max |dlogit| 0.000e+00`. A q8_0 row
captured and restored is the same bytes, so a restore continues exactly.

The row width flows through the cache layer as `StateLayout::kv_row_bytes()`
and `StateComponent::descriptor.row_bytes` rather than a constant, and the
runner's cache identity now spells `kv_dtype=` with the live format instead of
a hard-coded `f16`. The identity is what a cache lookup matches on, so a
checkpoint written by a q8_0 session is never offered to an F16 one, or the
reverse. The test's own mutation guard had to follow: it sized its reentrant
capture buffer with the F16 constant, which was correct while every row was F16
and is wrong for a q8_0 session, where `CopyRowsOut` rejects the mismatched
size.

**F16 is unchanged.** Every F16 read and write is the code that was there
before; `Q8` is a template parameter, and the F16 instantiations are the
original path.

## Measured quality

**Nvidia-free control, and the reason you need one.** Inkling's prefill is not
bit-reproducible run to run: three F16 runs of the same 2,048 tokens agree on
the top-1 token at only **1,762 of 2,048 positions (86.0%)**. A single q8
versus f16 comparison is therefore meaningless - it measures mostly engine
noise. So the comparison is conditioned: measure q8 only where F16 agrees with
itself.

Steam Deck (`gfx1103`, ROCm 6.4), Unsloth `UD-Q4_K_XL`, 2,048 tokens of
teacher forcing through `inkling2_oracle`, scored by
`tests/oracle/compare_dumps.py`. December 2026.

| Subset | top-1 | mean KL | median KL |
| --- | --- | --- | --- |
| q8_0 where F16 is deterministic (1,762) | **99.60%** | 6.134e-3 | 4.884e-3 |
| F16 vs F16 on the same positions | 100.00% | 6.439e-3 | 5.075e-3 |
| q8_0 where F16 is not (286) | 9.09% | 8.859e-3 | 6.588e-3 |
| F16 vs F16 on the same positions | 3.85% | 9.218e-3 | 6.677e-3 |

Where the engine is deterministic, q8_0 keeps **99.60%** of the top-1 token and
its mean KL is *below* the F16-versus-F16 control. The q8_0 deviation is at the
engine's own noise floor. A second q8_0 run reproduced the first exactly.

**Greedy output.** On the 32-token DSpark prompt, speculative decoding under
q8_0 produced **32 of 32** tokens identical to plain decoding's, the same
prefix length F16 achieved.

**Draft acceptance is unaffected.** DSpark on the same prompt, both formats:

| | accepted | tokens/cycle | decode tok/s |
| --- | --- | --- | --- |
| F16 | 21/40 (52.5%) | 3.10 | 26.13 |
| q8_0 | 21/40 (52.5%) | 3.10 | 26.23 |

This is the opposite of Laguna, where q8_0 dropped DFlash2 acceptance from 57%
to 41%. Inkling's drafter keeps its own F16 K/V and does not read the target's
cache, so a lossy target cache does not perturb its proposals.

## Measured speed

Paired, alternating F16 and q8_0 to cancel drift, same host and model,
December 2026. Each context shows two runs per format.

| context | prefill F16 | prefill q8_0 | decode F16 | decode q8_0 |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 596.8 / 513.4 | 517.4 / 516.6 | 19.84 / 19.09 | 19.42 / 19.38 |
| 4,096 | 594.4 / 546.8 | 551.5 / 550.9 | 18.97 / 18.65 | 19.05 / 19.08 |

The first run of each pair carries warm-up variance; the repeats agree with
each other. Prefill is within noise. Decode at 4,096 is where reading the cache
dominates, and q8_0 is marginally ahead, which is what a narrower row should
do. Treat the decode difference as at most a couple of percent either way - it
is not the reason to use the format.

These are `gfx1103` numbers. The production target is `gfx1151`; re-measure
there before quoting this table anywhere.

## When to use it

q8_0 is a **memory** trade. Use it when the K/V rows have to fit somewhere F16
cannot: a smaller device, a longer context, or several concurrent sessions. On
a machine with room to spare, F16 is exact and there is no speed reason to
switch.

## See also

- [../../../kv-codec.md](../../../kv-codec.md) - the codec contract and numeric rules
- [QUALITY.md](QUALITY.md) - logits against llama.cpp, and the engine's own
  run-to-run variance
- [README.md](README.md) - the engine's structure
