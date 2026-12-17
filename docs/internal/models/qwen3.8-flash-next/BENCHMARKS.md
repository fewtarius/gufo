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
