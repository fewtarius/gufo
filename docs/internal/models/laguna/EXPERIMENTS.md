# Laguna S 2.1 experiments

Retained decisions and the measurements that settled them.

## Laguna runs on the GPU, with no NPU step

Laguna's forward pass has no NPU step, so the shared-expert gate/up is computed
on the GPU like every other matrix. The reason is what the device is good at,
and it is not this.

The designs do matrix products; norms, activations and softmax stay on the
host, an embedding request costs about 190 dependent dispatches, and the
program is limited by data movement rather than arithmetic ([the NPU
notes](../../npu.md)). Standalone, an embedding pass runs at 15-31% of the
GPU's throughput ([measured November 13,
2026](../embeddinggemma-2/BENCHMARKS.md#npu)). Decode on this part moves about
as much data as it computes and both engines draw on the same memory, so a
dispatch and a copy per layer reallocates the bottleneck instead of relieving
it.

There is one prefill path; a second bank that overlaps work with the NPU would
have nothing to overlap.

The NPU earns its place in this tree on work that runs beside the GPU:
EmbeddingGemma 2, Qwen3-ASR and Qwen3-TTS hold the array while a chat model
holds the GPU.

## Block-sparse attention is opt-in

`LAGUNA_SPARSE_ATTN` is presence-checked, so any value enables it and unset
leaves it off; the default is off. It is a prefill win that grows with depth:
694.6 tok/s dense to 958.0 tok/s sparse at 100,616 tokens (+37.9%), and 633.4 to
965.5 at 141,211 (+52%). It is approximate above about 18.5k tokens of context
and exact below it, and it applies to prefill only: a single-row decode
measured 14.9 tok/s dense against 11.6 with it on, because the block scoring is
paid once per split per K/V head.

Those figures come from `gufo prompt` with the whole document as the prompt, so
the prefill rate is a full-context pass. The 11 November 2026 tables in
[BENCHMARKS.md](BENCHMARKS.md) measure a 2,048-token continuation instead and
report lower prefill rates at the same depth; the gain table here has not been
re-measured against the current engine.

## The pooled block bounds travel in the snapshot

The bounds are derived from the keys, so restoring a session used to
re-derive them from the whole restored K/V cache. That is O(context) and it
dominated the restore: 290-672 ms at 158k tokens, against 75 ms with sparse
attention off. Carrying them in the snapshot cut the restore to 58-77 ms and
the per-turn time-to-first-token from 507-894 ms to 275 ms, with the same
output.

## Speculation runs for sampled requests

The server used to refuse to draft whenever the request sampled, so an agent
client that sends a temperature got plain decode and none of the documented
DFlash2 speed. The prompt CLI never had that gate. The server now uses the
CLI's rule: sample the drafter's proposals at the target's temperature and
accept a draft with probability `P_target(draft)`, resampling from the
residual on a miss. That rule is unbiased, and `sampling_test` checks it.

## The q8_0 KV cache is opt-in

It saves 6.2 GiB of device memory at a 262144-token context (-7%) and costs
3.7% of prefill and plain decode. With the drafter on it costs more, because
draft acceptance falls from 57% to 41%. F16 stays the default.

## The DFlash executor carries three Laguna methods

Laguna needs three things of the drafter's executor: device-side
target-context injection, a rewind of the injected frontier, and a persistent
snapshot of that context. It captures the drafter's taps on the device, rewinds
the drafter's frontier with the target's K/V rewind, and carries the frontier
in the session snapshot. All three are in the executor Laguna uses, ported from
the fork this work started from and adapted to this tree's internals.

## Two link errors in the merged tree

`src/cli/extension_diagnostics.cpp` had moved out of the library that
`src/cli/diagnose/diagnose.cpp` lives in, so every target that linked the
diagnostics library failed with an undefined `ExtensionDiagnostics`. And the
DeepSeek V4 Flash tests linked the CPU tier while calling into the HIP tier.
Both are fixed here.

## The routed down projection writes F16 rows in 128-token tiles

In the 2,048-token prefill profile the routed down projection took 333 ms of a
1.63 s pass, as much as gate/up (331 ms) for half the arithmetic: a 2,048-row
chunk gives each expert about 80 rows, which 48-row tiles split into two passes
over the weight matrix. Two changes fix it. `RoutedDownF16Kernel`'s 128-token
tile covers that bucket in one pass, instantiated for the Q5_K and Q6_K down
rows both quants use (Q4_K has no decoder there and keeps the 48-row tile).
And the down rows are F16 (`down_half`), halving the largest routed
intermediate on both sides of the combine; `MoeCombineKernel` reads them four
elements per thread, and the F32 `down_e` buffer shrinks to the vector path's
`kVecExpertRows` slots (-0.9 GiB of session scratch at the default tile).

`gufo bench -p 2048 -n 128 -d 0 --speculative off` on UD-Q4_K_XL,
26 December 2026:

| build | pp2048 tok/s | tg128 tok/s |
| --- | ---: | ---: |
| before | 1249.29 | 25.43 |
| F16 down rows | 1292.58 | 26.58 |
| plus 128-row down tile | 1356.69-1381.23 | 26.47-26.58 |

The decode router took the rest of the decode win. `RouterF32Kernel` put one
warp on each (token, expert) row and streamed the 3 MiB matrix at 63 GB/s for
52 us a layer of a 37 ms step; `RouterF32BlockKernel` gives the whole block
the row with float4 loads and one shared reduction, 15.5 us a layer (2.4 ms ->
0.73 ms a step, tg128 25.43 -> 26.47 together with the prefill change).

`qwen4exp.routed_wmma_ops` checks the 128-row tile's output bit for bit against
the 48-row output rounded to F16 and guards the row count; `gufo bench
--validate-prefill 100` keeps top-1 and reports a slightly smaller
batched-vs-sequential spread than before (max_abs_diff 2.17 -> 1.85, cosine
0.9921 -> 0.9929). The server tables in [BENCHMARKS.md](BENCHMARKS.md) predate
this and have not been re-run.

Not kept: reordering `RouterGemmKernel`/`GateGemmKernel`'s tile loads so
lanes sweep k (measured +6-10% on both kernels: the store side gains LDS bank
conflicts that cost more than the load side saves).

## The BF16 drafter's block matrices quantize to Q8_0 at load

Speculative decoding on Laguna was break-even at best. Measured on
26 December 2026 with `gufo prompt` on a 1,344-token prompt, greedy:
25.49 tok/s plain against 26.56 with the drafter (54/121 drafts accepted).

A speculative round verifies four rows (anchor plus three drafts) in one
forward. That verify costs 61.5 ms against 36.9 ms for a plain one-token step.
The dense part is 18.1 ms in both cases, since it reads its weights once for
every row. The routed part triples, 12.9 to 35.6 ms: the four rows' 40 slots
route to about 29 distinct experts, so the verify reads 7.5 GB of expert
weights at 90% of the DRAM read ceiling. A rejected draft also leaves its
replacement token without a hidden state, so most rounds pay a plain 1-token
forward (39 ms) as well.

The drafter's own forward was 15 ms of the round. It is a 2.1 GB BF16
artifact whose block matrices (q, output, gate, up, down over 6 layers) are
96% of that read, and every proposal round reads all of them. Packing them as
Q8_0 on device at load, the same quantization the draft head already takes,
halves it: 28.97/28.96 tok/s before against 30.91/31.07 after on a 384-token
decode, with the same accepted count (184/353) and the same emitted tokens.
The gate still suspends drafting when acceptance is low: on the `gufo bench`
tg128 prompt the drafter never pays for itself, so the change does not show
there.

Not kept: grouping the verify rows' MoE slots by expert. The gate/up
projection already groups them; the down projection does not, and reads ~10%
more weights than the 29 distinct experts need, which is worth about 3 ms of
a 65 ms round.
