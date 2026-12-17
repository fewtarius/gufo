# Qwen3.8-27B benchmarks

Dense, 27.3B parameters. Unsloth UD-Q4_K_XL, 16.35 GiB. Greedy decode,
temperature 0, thinking off, one session. Measured on Gufo `0e7b3333`. Method
and protocol: [benchmark methodology](../../benchmarks.md).

## Nimo Axis N161

Strix Halo: Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, 40 CUs, 124.9 GiB RAM,
114,688 MiB pool. Context 131,072, F16 K/V.

<!-- bench:single-ar -->
| Qwen3.8-27B AR<br>Depth (tokens) | pp (tok/s) | tg (tok/s) |
| ---: | ---: | ---: |
| 0 | 579.04 ± 51.89 | 11.56 ± 0.00 |
| 8,192 | 502.58 ± 4.14 | 11.28 ± 0.01 |
| 32,768 | 388.01 ± 29.85 | 10.50 ± 0.00 |
| 65,536 | 303.86 ± 9.49 | 9.61 ± 0.01 |
| 98,304 | 256.31 ± 3.16 | 8.86 ± 0.00 |
<!-- /bench -->

<!-- bench:loading -->
| Qwen3.8-27B<br>Target | ready (s) |
| --- | ---: |
| Q4 | 7.04 ± 0.03 |
<!-- /bench -->

<!-- bench:memory -->
| Qwen3.8-27B AR<br>Workload | GiB |
| --- | ---: |
| pp2048 + tg128 | 27.03 |
| 32K prefix, pp4096 + tg128 | 27.03 |
<!-- /bench -->

## AYANEO Flip KB

Ryzen 7 7840U, Radeon 780M `gfx1103`, 8 CUs, 25.2 GiB RAM, 20,480 MiB pool.
Context 32,768 with q8_0 K/V.

The weights are 16.35 GiB of a 20,480 MiB pool, so this model loads by leaving
part of itself in host memory. Decode tracks active parameters, and the spill
adds host round trips on top, so the rate is far below the same model on the
Nimo. The numbers describe a configuration that works, not one worth using.

<!-- bench:single-ar-handheld@artifacts-flip -->
| Qwen3.8-27B AR<br>Depth (tokens) | pp (tok/s) | tg (tok/s) |
| ---: | ---: | ---: |
| 0 | 113.91 ± 0.43 | 3.79 ± 0.01 |
| 8,192 | 107.16 ± 0.47 | 3.65 ± 0.00 |
| 16,384 | 100.39 ± 0.06 | 3.53 ± 0.00 |
| 24,576 | 94.34 ± 0.14 | 3.41 ± 0.00 |
| 28,672 | 88.46 ± 0.10 | 3.36 ± 0.00 |
<!-- /bench -->

<!-- bench:loading-handheld@artifacts-flip -->
| Qwen3.8-27B<br>Target | ready (s) |
| --- | ---: |
| Q4 | 9.41 ± 3.26 |
<!-- /bench -->

<!-- bench:memory-handheld@artifacts-flip -->
| Qwen3.8-27B AR<br>Workload | GiB |
| --- | ---: |
| pp2048 + tg128 | 16.83 |
| 16K prefix, pp4096 + tg128 | 16.83 |
<!-- /bench -->

## K/V cache format

[q8_0 against F16 on this model](KV-Q8.md) covers what the cache format costs in
throughput and saves in memory.

## What the numbers show

Decode is low for the weight size: 11.6 tok/s at depth 0 on the Nimo, against
43.4 for Qwen3.6-35B-A3B at 21.28 GiB. Dense decode reads every weight per
token, so 27.3B dense costs more per token than a 35.5B mixture that activates
about 3B. Prefill is closer between them (579 against 1,923 tok/s at depth 0)
because prompt processing is compute bound on the same class of GEMM either way.

On the handheld the model spills out of the 20,480 MiB pool, and the result is
113.9 tok/s of prefill and 3.8 tok/s of decode at depth 0. That is 20% and 33%
of the Nimo's rates for a model that would otherwise be a reasonable fit at a
smaller context.

![Memory occupation](artifacts/charts/memory-q8.svg)

## Strix Point (`gfx1150`) reference

The tables above are Strix Halo (`gfx1151`, 40 CU, LPDDR5X 256-bit). This
section records one Strix Point run for scale: Ryzen AI 9 HX 470, Radeon 890M
(`gfx1150`, 16 CU), DDR5-5600 dual channel, 128-bit bus. Same Q4_K_XL target
and Q4_K_M DFlash2 draft, greedy, thinking off, `-r 1`.

| Qwen27B Q4, depth 0 | Gufo (tok/s) | llama.cpp `b11069` (tok/s) | Gain |
| --- | ---: | ---: | ---: |
| pp2048 | 143.17 ± 0.32 | 106.70 ± 1.19 | +34.2% |
| tg128 AR | 4.41 ± 0.08 | 3.93 ± 0.00 | +12.2% |
| pp2048 DFlash2 | 133.11 ± 0.17 | — | — |
| tg128 DFlash2 | 8.23 ± 0.04 | — | — |

DFlash2 gives 1.87× over autoregressive generation on this part (4.41 → 8.23
tok/s), against +2.6% for AR on Strix Halo. On a memory-bound host the draft
verifies several tokens per weight read, so speculative decoding is the
dominant lever; kernel-level tuning is not.

The absolute numbers are a hardware ceiling, not a kernel defect. A HIP
read-bandwidth probe on the same host measures 87.3 GB/s against a DDR5-5600
128-bit theoretical peak of 89.6 GB/s (97%). Token generation reads every
weight per token, so the ceiling is `bandwidth / model_size`:

| Host | Measured bandwidth | Ceiling `87.3/17.56` | Measured tg128 | Ratio to Strix Halo |
| --- | ---: | ---: | ---: | ---: |
| Strix Point `gfx1150` | 87.3 GB/s | 4.97 tok/s | 4.41 | 1.00× |
| Strix Halo `gfx1151` | ~240 GB/s | 13.67 tok/s | 12.37 | 2.80× |

The 2.80× generation gap tracks the 2.75× bandwidth gap, not the 2.5× CU gap.
Prefill is compute-bound as well, so its gap is wider (4.43×).

llama.cpp `llama-bench` has no speculative mode, so the DFlash2 rows have no
reference counterpart. `Q4_0` does not load: gufo does not accept Q4_0 for
`token_embd.weight`, which is an engine limitation unrelated to the GPU.

## Cache cost calibration (November 12, 2026)

Diagnostic least-squares fits of the retained single-user pp2048 depth sweeps
above, using `tools/cache/fit_cost.py`. These reuse the dated measurements;
they are not a new speed qualification. For interval `[a,b)`, seconds are
`d*(b-a) + e*(b-a)*(b+a)/200000`. Policy thresholds remain unchanged.

| Sweep | d (s/token) | e (s/token) | Maximum fit error |
| --- | ---: | ---: | ---: |
| [single-ar-q4](artifacts/cache-cost-single-ar-q4.csv) | 0.001546656847 | 0.001801318560 | 6.01% |
| [single-dflash2-q4](artifacts/cache-cost-single-dflash2-q4.csv) | 0.001803122153 | 0.001717645411 | 5.52% |

Restore estimates use the [measured 96 GB/s RAM control](../../design/cache-redesign/RFC.md#measured-constants)
and the [3.3 GB/s disk observation](../../cache.md). Both are approximate hardware
controls. Other quantizations, cold files and concurrent work can differ; inspect
the `cost_estimate` event beside actual request timings before using the estimates.
