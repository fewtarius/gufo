# Qwen3.8 Flash-Next benchmarks

Hybrid attention with per-layer embeddings, 103.7 GiB. Unsloth UD-Q4_K_XL,
sharded over four files. Greedy decode, temperature 0, thinking off, one
session. Measured on Gufo `0e7b3333`. Method and protocol:
[benchmark methodology](../../benchmarks.md).

## Nimo Axis N161

Strix Halo: Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, 40 CUs, 124.9 GiB RAM,
114,688 MiB pool. Context 262,144, the model's native window, with F16 K/V.
Loading reports 87,431 MiB of the pool.

Three consecutive sweeps at this context completed without error, so native
context is usable. One earlier launch aborted with
`HSA_STATUS_ERROR_INVALID_PACKET_FORMAT: The AQL packet is malformed` and
`fatal_signal signal=6` on its first request, minutes after a previous 82 GiB
model exited, and did not recur once the device was given time to settle. That
is the between-run settling behaviour the methodology describes, showing up as
a GPU queue error rather than non-finite logits. Space consecutive large loads
before concluding anything about this model's context ceiling.

## Single user, autoregressive

Approximately pp2048 / tg128; depth is the cached prefix in tokens.
Context capacities differ between engines; see the measurement details.

<!-- bench:single-ar -->
| Qwen3.8-Flash-Next AR<br>Depth (tokens) | pp (tok/s) | tg (tok/s) |
| ---: | ---: | ---: |
| 0 | 1763.88 ± 8.78 | 28.30 ± 1.21 |
| 8,192 | 1652.39 ± 27.77 | 27.69 ± 0.03 |
| 32,768 | 1608.38 ± 37.66 | 27.97 ± 1.92 |
| 65,536 | 1567.54 ± 12.70 | 27.25 ± 2.85 |
| 131,072 | 1512.59 ± 0.83 | 27.50 ± 2.19 |
| 196,608 | 1404.72 ± 33.16 | 28.81 ± 0.34 |
<!-- /bench -->

<!-- bench:loading -->
| Qwen3.8-Flash-Next<br>Target | ready (s) |
| --- | ---: |
| Q4 | 50.30 ± 7.06 |
<!-- /bench -->

<!-- bench:memory -->
| Qwen3.8-Flash-Next AR<br>Workload | GiB |
| --- | ---: |
| pp2048 + tg128 | 85.51 |
| 32K prefix, pp4096 + tg128 | 85.64 |
<!-- /bench -->

## AYANEO Flip KB

The model file is not installed on the handheld, and 103.7 GiB of weights would
not fit its 20,480 MiB pool in any case.

## Not measured in this pass

Speculative decoding with the MTP sidecar. The shipped head is bound by the
loader as of `799a9a48`, but no MTP sweep has been run on these weights since
the move to the Unsloth Dynamic 3.1 set, so this page reports autoregressive
throughput only.



![Memory occupation](artifacts/charts/memory.svg)

## Cache cost calibration (November 12, 2026)

Diagnostic least-squares fits of the retained single-user pp2048 depth sweeps
above, using `tools/cache/fit_cost.py`. These reuse the dated measurements;
they are not a new speed qualification. For interval `[a,b)`, seconds are
`d*(b-a) + e*(b-a)*(b+a)/200000`. Policy thresholds remain unchanged.

| Sweep | d (s/token) | e (s/token) | Maximum fit error |
| --- | ---: | ---: | ---: |
| [single-ar](artifacts/cache-cost-single-ar.csv) | 0.000573457239 | 0.000058015348 | 3.39% |
| [single-mtp](artifacts/cache-cost-single-mtp.csv) | 0.000591766466 | 0.000067029640 | 2.79% |

Restore estimates use the [measured 96 GB/s RAM control](../../design/cache-redesign/RFC.md#measured-constants)
and the [3.3 GB/s disk observation](../../cache.md). Both are approximate hardware
controls. Other quantizations, cold files and concurrent work can differ; inspect
the `cost_estimate` event beside actual request timings before using the estimates.

## Text LoRA overhead (December 11, 2026)

UD-Q4_K_XL on gfx1151 in the balanced power profile, `gufo serve` with one session, a 16,384-token context and the RAM cache off for these requests (`cache_prompt: false`). Main `7172d597` served stock requests. This branch, rebased onto it, served the same requests with the HUIHUI-V2 adapter registered and selected at scale 1e-20, which leaves every token ID and logprob byte-identical to main and so isolates the adapter's cost. Each server first answered a short stock request, which captures a decode graph, then decoded 128 greedy tokens with top-5 logprobs for the 1,917- and 2,120-token prompts, twice each. Main and branch servers alternated over six rounds per mode, in an order rotated each round, and no request overlapped desktop GPU use. The table gives the mean paired difference against main at the same request position, over both positions of each prompt (12 pairs).

| Mode | Prefill, 1,917 / 2,120 tokens | Decode, 1,917 / 2,120 tokens |
| --- | --- | --- |
| AR | +2.6% / +2.8% | +0.6% / +0.4% (main 32.3 / 32.9 ms per token) |
| MTP | +1.8% / +2.0% | −2.6% / −0.8% (accepted/drafted 117/135, 118/129) |
| DFlash2 | +2.0% / +2.1% | −2.7% / +1.5% (accepted/drafted 116/135, 120/120) |

Adapted targets run without decode graphs. Since #1935, an eager pass after a stock graph capture runs as fast as before it, so the AR cost no longer depends on whether the server has served a stock request. Each paired standard error is under 0.3 points, except DFlash2 decode on the 2,120-token prompt. There the second request accepted 119 of 120 drafts on the branch against 120 of 120 on main in all six rounds, with the same tokens and logprobs, and its extra verification step made it 3.7% slower; the first request of that prompt measured −0.7%.

## Two hosts over RDMA

A TP=2 pair runs the model on two Strix Halo hosts: each holds half of every
split weight block, and they sum their partial results over RDMA after each
mixer and MoE block ([setup](../../server.md#tp2-across-two-hosts)). The
workloads are those of the one-host tables; "Gufo" is the same build on one
host, and gain is the pair over it. With twice the memory, a single user also
reaches depths one host cannot hold (context 262,144).

Measured on December 16, 2026: a release build of `e8a2407b` on two Strix
Halo hosts (Ryzen AI MAX+ 395, 128 GB) linked by two USB4 cables at Gen3
through thunderbolt-ibverbs; the one-host column is the same build on rank 0's
host. The pair prefills 14–27% faster than one host: each rank runs one host's
prefill kernels on its half, and a prompt pass runs as two batches whose
exchanges overlap the other batch's compute. Decode gains 15–26% in AR and
12–42% with MTP, including a single user on repetitive text, where the ranks
agree on the copy verification width. Every MTP completion matched the same
topology's AR control. A TP=2 pair refuses a DFlash2 drafter.

### Single user, autoregressive

<!-- bench:single-ar-tp2 -->
| Flash-Next Q4 AR<br>Depth (tokens) | Gufo pp (tok/s) | Gufo RDMA pp (tok/s) | Gain | Gufo tg (tok/s) | Gufo RDMA tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1681.19 | 1921.88 | +14.3% | 31.30 | 35.89 | +14.7% |
| 4,096 | 1572.01 | 1848.59 | +17.6% | 31.19 | 36.67 | +17.6% |
| 32,768 | 1514.42 | 1822.61 | +20.4% | 31.25 | 36.59 | +17.1% |
| 65,536 | 1475.96 | 1803.41 | +22.2% | 31.08 | 37.25 | +19.9% |
| 131,072 | 1502.07 | 1817.72 | +21.0% | 30.83 | 36.28 | +17.7% |
| 258,048 | — | 1659.22 | — | — | 36.48 | — |
<!-- /bench -->

![Single user, autoregressive, one host and RDMA](artifacts/charts/single-ar-tp2.svg)

### Single user, MTP

<!-- bench:single-mtp-tp2 -->
| Flash-Next Q4 MTP<br>Depth (tokens) | Gufo pp (tok/s) | Gufo RDMA pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | Gufo RDMA tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | Gufo RDMA tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1778.02 | 2034.61 | +14.4% | 44.50 | 60.92 | +36.9% | 163.88 | 224.06 | +36.7% |
| 4,096 | 1558.26 | 1879.22 | +20.6% | 49.06 | 57.72 | +17.7% | 163.16 | 213.61 | +30.9% |
| 32,768 | 1475.13 | 1812.13 | +22.8% | 45.54 | 60.45 | +32.7% | 148.39 | 197.56 | +33.1% |
| 65,536 | 1432.78 | 1822.79 | +27.2% | 50.69 | 56.70 | +11.9% | 145.98 | 183.02 | +25.4% |
| 131,072 | 1454.60 | 1774.86 | +22.0% | 53.56 | 62.21 | +16.2% | 150.69 | 194.62 | +29.2% |
| 258,048 | — | 1642.23 | — | — | 58.26 | — | — | 176.44 | — |
<!-- /bench -->

![Single user, MTP, one host and RDMA](artifacts/charts/single-mtp-tp2.svg)

### Multiple users, autoregressive

<!-- bench:multi-ar-tp2 -->
| Flash-Next Q4 AR<br>Users | Gufo AR (tok/s) | Gufo RDMA AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 31.21 | 37.91 | +21.5% |
| 2 | 57.59 | 68.54 | +19.0% |
| 4 | 98.12 | 118.38 | +20.6% |
| 6 | 122.94 | 149.26 | +21.4% |
| 8 | 139.41 | 175.87 | +26.2% |
<!-- /bench -->

![Multiple users, autoregressive, one host and RDMA](artifacts/charts/multi-ar-tp2.svg)

### Multiple users, MTP

<!-- bench:multi-mtp-tp2 -->
| Flash-Next Q4 MTP<br>Users | Gufo mixed (tok/s) | Gufo RDMA mixed (tok/s) | Gain | Gufo repetitive (tok/s) | Gufo RDMA repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 44.78 | 63.67 | +42.2% | 176.53 | 234.37 | +32.8% |
| 2 | 78.64 | 98.28 | +25.0% | 187.04 | 235.14 | +25.7% |
| 4 | 123.83 | 146.86 | +18.6% | 244.76 | 304.57 | +24.4% |
| 6 | 145.48 | 182.66 | +25.6% | 258.39 | 328.45 | +27.1% |
| 8 | 166.86 | 206.73 | +23.9% | 264.50 | 343.12 | +29.7% |
<!-- /bench -->

![Multiple users, MTP, one host and RDMA](artifacts/charts/multi-mtp-tp2.svg)

## Text LoRA factor storage (December 12, 2026)

UD-Q4_K_XL, 128 generated tokens. Registration now stores each factor tensor as F16 where it fits (see the [CLI](../../../cli.md)). One-session `gufo serve` legs of release builds of this change and its parent on gfx1151 in the balanced power profile, a 16,384-token context, `--speculative off` and the adapter registered without applying; each request selected it at scale 1e-20, so both builds emitted the same text, and decoded greedy tokens with top-5 logprobs for the 1,917- and 2,120-token prompts after a short warm-up. Three rounds per adapter. Each pair ran back to back under one lock hold, the parent first in rounds 1 and 3. The rank-64 rows are from the earlier F16-file run. The table gives the mean paired difference against the parent, ± standard error over rounds.

| Adapter | Prefill, 1,917 / 2,120 tokens | Decode, 1,917 / 2,120 tokens |
| --- | --- | --- |
| HUIHUI-V2, rank 1 (F32 file, all 192 tensors stored as F16) | +0.41 ± 0.32% / +0.01 ± 0.20% | +0.04 ± 0.02% / +0.02 ± 0.05% (parent 33.05 / 33.57 ms per token) |
| Synthetic rank 64 at all 96 sites (F16 file) | −2.1 ± 0.7% / −2.2 ± 0.3% | −1.25 ± 0.07% / −1.26 ± 0.04% (parent 36.6 / 37.2 ms per token) |

The refreshed HUIHUI-V2 run recorded no desktop GPU time on any request. In the earlier rank-64 run the desktop overlapped all 12 requests, three above 20 ms (at most 27 ms). Excluding them preserves the direction of the changes.

## Split text LoRA decode (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the split decode change served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 128 greedy tokens with top-5 logprobs. HUIHUI-V2 ran at scale 1 and synthetic F16 adapters at all 96 sites ran at 1e-20. To reproduce the comparison, use the split decode commit and its parent. These measurements predate slot-owned scratch and the revised F16 storage cutoff. Dense sites now reuse the same scratch address within a slot. Kernel signatures and launch shapes are unchanged. The table gives mean times and paired changes over two back-to-back comparisons, reversing build order in the second round. The returned choices matched byte for byte. All 24 measured requests recorded 0 ms of desktop GPU time.

| Adapter | Prefill change, 1,917 / 2,120 tokens | Decode, 1,917 tokens (ms/token) | Decode, 2,120 tokens (ms/token) |
| --- | ---: | ---: | ---: |
| HUIHUI-V2, rank 1 | 1052.79 → 1052.87 (+0.01%) | 1174.71 → 1174.55 (-0.01%) | -0.04% / -0.02% |
| Synthetic rank 16 | −0.58% / −0.12% | 32.96 → 32.66 (−0.91%) | 33.51 → 33.19 (−0.96%) |
| Synthetic rank 64 | −0.34% / +0.01% | 35.78 → 32.85 (−8.19%) | 36.40 → 33.39 (−8.28%) |

## Tiled text LoRA prefill (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the dense tile change, both with the revised F16 storage cutoff, served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 32 greedy tokens with top-5 logprobs. HUIHUI-V2 ran at scale 1. HUIHUI-V2 is rank 1 and stays on the original kernel. The synthetic rows below use unchanged F16 files and come from the earlier comparison of the same kernels at scale 1e-20. Each pair ran back to back under one GPU lock, base first in rounds 1 and 3. The table gives mean times and the mean paired change over three rounds. In the refreshed run the maximum desktop GPU time per request was 0 ms (20 ms cutoff).

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, 1,917 / 2,120 tokens |
| --- | ---: | ---: | ---: |
| HUIHUI-V2, rank 1 | 1058.90 → 1051.28 (−0.72%) | 1171.95 → 1174.01 (+0.18%) | +0.06% / −0.03% |
| Synthetic rank 16 | 1069.48 → 1057.39 (−1.13%) | 1193.40 → 1175.90 (−1.47%) | −0.02% / −0.05% |
| Synthetic rank 64 | 1170.39 → 1064.57 (−9.04%) | 1306.27 → 1185.41 (−9.25%) | −0.06% / −0.05% |

## Text LoRA above rank 64 (December 12, 2026)

Two synthetic F16 adapters cover all 96 dense sites at rank 64 and 512 with alpha equal to the rank: standard normal A over the square root of the input width and B times 0.02 over the square root of the rank, from NumPy `default_rng(30)`. On gfx1151 in the balanced power profile, a UD-Q4_K_XL release build with the 512-rank cap before the revised storage cutoff registered two adapters without applying them. Each of two legs started a fresh one-session server with 16,384 tokens of context and speculation off, and sent each prompt stock and with each adapter at scale 1, back to back. The second leg reversed the order. Requests skipped the prompt cache and generated 32 greedy tokens. The table gives the mean of the two legs and the mean paired change against stock. Each leg began with an eight-token stock warm-up. The 12 timed requests and two warm-ups recorded 0 ms of desktop GPU time.

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode, ms/token |
| --- | ---: | ---: | ---: |
| Stock | 1032.4 | 1143.6 | 32.17 / 32.70 |
| Synthetic rank 64 | 1057.3 (+2.4%) | 1178.8 (+3.1%) | +0.70 / +0.71 |
| Synthetic rank 512 | 1192.0 (+15.5%) | 1327.1 (+16.1%) | +5.26 / +5.29 |

The rank-512 factors take 558 MiB. In separate legs, the rank-64 adapter returned byte-identical choices, logprobs included, from the release builds before and after the rank-cap change; prefill differed by +0.56% and −0.14%.

## Attention and GDN input adapters (December 12, 2026)

On gfx1151 with ROCm 10.1 and the balanced power profile, two fresh release servers per mode ran the same requests in opposite orders. Each had one session, context 16,384 and four adapters registered with `--lora-init-without-apply`. After a seven-token stock prompt and eight output tokens, requests used stock or a single adapter at scale 1. Raw completions used C++ source followed by a partial Python merge function, greedy sampling, top-5 logprobs and ignored EOS. Prompt lookup was off, with zero reused tokens and snapshot capture enabled.

The three prompt-length columns give AR prefill time at the indicated prompt lengths, with 64, two and two generated tokens respectively. Decode uses the 512-token prompt and 64 generated tokens per leg. Times are means of the two legs. Changes in parentheses are paired against stock within each process, then averaged. Acceptance pools accepted and proposed tokens. The rank-1, 32 and 96 files are synthetic F16 pairs on every new input site with alpha equal to rank. Zero B forces the adapted routes at rank 1, so it includes the low-rank launches and eager decode. The two nonzero synthetic files and the stripped adapter can change the continuation and the acceptance rate.

On Flash-Next UD-Q4_K_XL the runs used the shared Q8_0 MTP sidecar and the incoai Q4_K_M DFlash2 drafter. The stripped file omits 96 shared-expert gate and up pairs from `nchapman/Qwen3.8-Flash-Next-Swift-1.5-LoRA`. The remaining 204 rank-32 pairs cover 108 inputs and 96 outputs.

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 432.9 | 1140.2 | 2149.6 | 31.93 | 15.56 | 98/118 (83.1%) | 12.78 | 100/112 (89.3%) |
| Zero B, rank 1 | 463.1 (+7.0%) | 1242.5 (+9.0%) | 2355.3 (+9.6%) | 32.78 (+0.85) | 14.25 (−1.31) | 98/118 (83.1%) | 12.97 (+0.18) | 100/114 (87.7%) |
| Rank 32 | 457.1 (+5.6%) | 1251.8 (+9.8%) | 2373.4 (+10.4%) | 33.06 (+1.12) | 15.65 (+0.09) | 96/126 (76.2%) | 13.15 (+0.37) | 100/118 (84.7%) |
| Rank 96 | 462.3 (+6.8%) | 1269.4 (+11.3%) | 2400.0 (+11.6%) | 33.67 (+1.74) | 13.33 (−2.23) | 104/122 (85.2%) | 12.99 (+0.21) | 102/120 (85.0%) |
| Swift 1.5 stripped | 461.7 (+6.6%) | 1287.4 (+12.9%) | 2419.0 (+12.5%) | 33.53 (+1.60) | 15.46 (−0.10) | 96/122 (78.7%) | 13.36 (+0.58) | 100/118 (84.7%) |

At 4,096 tokens, the rank-1 zero-B file already added 9.6% to prefill. Stripped Swift added 12.5% and raised AR decode by 1.60 ms/token. The MTP result is sensitive to order. Stock took 17.15 and 13.97 ms/token with the same 49/59 acceptance in each leg, and Swift's paired changes were −2.03 and +1.82 ms/token. These two observations do not establish an MTP speedup. At each prompt length, stock and zero B returned byte-identical choices including top-5 logprobs. All three decode modes agreed on those bytes for each selection.

## Shared-expert gate and up adapters (December 12, 2026)

On gfx1151 with ROCm 10.1 and the balanced power profile, two fresh release servers per mode ran the same requests in opposite orders, with the AR prompt lengths reversed as well. Each had one session, context 16,384 and every file of the table registered with `--lora-init-without-apply`. After a seven-token stock prompt and eight output tokens, requests used stock or a single adapter at scale 1. Raw completions used C++ source followed by a partial Python merge function, greedy sampling, top-5 logprobs and ignored EOS. Prompt lookup was disabled with `cache_prompt: false` and snapshot capture stayed enabled; every response reported zero reused tokens.

The three prompt-length columns give AR prefill time, with 64, two and two generated tokens respectively. Decode uses the 512-token prompt and 64 generated tokens per leg. Times are means of the two legs. Changes in parentheses are paired against stock within each process, then averaged. Acceptance pools accepted and proposed tokens over both legs. A stripped file is the original without its shared-expert gate and up pairs; its other tensors and alpha are byte-identical to the original. The stripped Swift file is the one measured for the [input sites](#attention-and-gdn-input-adapters-december-12-2026). A layer with a gate or up update runs its shared projections, updates and SwiGLU separately in decode and verification. These figures are paired adapter costs on one prompt; they do not qualify stock speed or speculative acceptance for output-only adapters.

The runs used the shared Q8_0 MTP sidecar and the incoai Q4_K_M DFlash2 drafter on UD-Q4_K_XL. `nchapman/Qwen3.8-Flash-Next-Swift-1.5-LoRA` has 300 rank-32 F16 pairs; the whole file adds 96 shared gate and up pairs on all 48 layers to the 204 of the stripped one. The synthetic file has rank 32 at the same 300 sites, F16, with alpha equal to rank.

| Adapter | 512 tokens (ms) | 2,048 tokens (ms) | 4,096 tokens (ms) | AR (ms/token) | MTP (ms/token) | MTP accepted | DFlash2 (ms/token) | DFlash2 accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 437.1 | 1145.8 | 2157.7 | 32.41 | 14.12 | 98/118 (83.1%) | 12.64 | 100/112 (89.3%) |
| Swift 1.5 stripped | 478.9 (+9.6%) | 1291.8 (+12.7%) | 2443.2 (+13.2%) | 33.96 (+1.55) | 15.39 (+1.26) | 96/122 (78.7%) | 13.23 (+0.59) | 100/118 (84.7%) |
| Swift 1.5 whole | 471.7 (+7.9%) | 1305.8 (+14.0%) | 2490.6 (+15.4%) | 34.43 (+2.01) | 15.50 (+1.38) | 96/122 (78.7%) | 13.43 (+0.79) | 100/122 (82.0%) |
| Synthetic rank 32, all Swift sites | 472.2 (+8.0%) | 1300.8 (+13.5%) | 2498.3 (+15.8%) | 34.47 (+2.06) | 13.51 (−0.61) | 104/128 (81.2%) | 12.18 (−0.46) | 104/118 (88.1%) |

Paired in each leg, whole Swift minus stripped Swift was +2.2% and +1.7% of prefill at 4,096 tokens, +0.46 and +0.48 ms/token in AR, +0.08 and +0.15 in MTP and +0.16 and +0.23 in DFlash2. At 512 tokens the two legs disagreed in sign (−3.9% and +0.9%). Each selection returned the same choices, top-5 logprobs included, in both legs and all three modes.
