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

## Text LoRA factor storage (December 12, 2026)

UD-Q4_K_XL, 48 generated tokens. Registration now stores each factor tensor as F16 where it fits (see the [CLI](../../../cli.md)). One-session `gufo serve` legs of release builds of this change and its parent on gfx1151 in the balanced power profile, a 16,384-token context, `--speculative off` and the adapter registered without applying; each request selected it at scale 1e-20, so both builds emitted the same text, and decoded greedy tokens with top-5 logprobs for the 1,917- and 2,120-token prompts after a short warm-up. Three rounds per adapter, each pair back to back. The rank-64 rows come from a run of only those pairs, each under one lock hold, the parent first in rounds 1 and 3. The Heretic rows come from an earlier run of all four adapters on the preceding revision of the change (storage and kernels are identical for that file), the parent first in rounds 1 and 3. The table gives the mean paired difference against the parent, ± standard error over rounds.

| Adapter | Prefill, 1,917 / 2,120 tokens | Decode, 1,917 / 2,120 tokens |
| --- | --- | --- |
| Heretic, rank 3 (F16 file) | −0.8 ± 0.3% / −0.3 ± 0.5% | −0.02 ± 0.03% / −0.01 ± 0.03% (parent 84.1 / 86.7 ms per token) |
| Synthetic rank 64 at all 128 sites (F16 file) | −1.0 ± 0.1% / −1.5 ± 0.7% | −1.59 ± 0.05% / −1.66 ± 0.02% (parent 95.9 / 98.9 ms per token) |

Desktop GPU use overlapped 4 of the 12 Heretic requests (all above 20 ms, at most 36 ms) and all 12 rank-64 requests (8 above 20 ms, at most 271 ms). The new build decoded faster in every rank-64 pair: by 1.47 to 1.67 ms per token in these rounds, all with desktop overlap. In the earlier run the one pair without desktop overlap saved 0.41 and 0.48 ms per token and the other pairs 1.51 to 2.26. These observations do not bound the true gain; read it as a direction.

## Split text LoRA decode (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the split decode change served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 48 greedy tokens with top-5 logprobs. Heretic ran at scale 1 and synthetic F16 adapters at all 128 sites ran at 1e-20. To reproduce the comparison, use the split decode commit and its parent. These measurements predate slot-owned scratch and the revised F16 storage cutoff. Dense sites now reuse the same scratch address within a slot. Kernel signatures and launch shapes are unchanged. The table gives mean times and paired changes over two back-to-back comparisons, reversing build order in the second round. The returned choices matched byte for byte. All 24 measured requests recorded 0 ms of desktop GPU time.

| Adapter | Prefill change, 1,917 / 2,120 tokens | Decode, 1,917 tokens (ms/token) | Decode, 2,120 tokens (ms/token) |
| --- | ---: | ---: | ---: |
| Heretic, rank 3 | +0.05% / +0.03% | 83.70 → 83.77 (+0.09%) | 86.41 → 86.50 (+0.11%) |
| Synthetic rank 16 | −0.02% / −0.20% | 85.62 → 83.92 (−1.99%) | 88.49 → 86.82 (−1.88%) |
| Synthetic rank 64 | +0.14% / +0.58% | 93.65 → 84.54 (−9.73%) | 96.55 → 87.08 (−9.80%) |

With slot-owned scratch, a separate 27B check repeated one pair per adapter against the parent of the split decode change under the same conditions. The base ran first for Heretic and second for rank 64. In prompt order, Heretic took 83.70 → 83.88 (+0.22%) and 86.46 → 86.54 (+0.08%) ms/token. Synthetic rank 64 took 93.60 → 84.60 (−9.62%) and 96.68 → 87.19 (−9.82%) ms/token. The returned choices including logprobs matched byte for byte, and all eight measured requests recorded 0 ms of desktop GPU time.

## Tiled text LoRA prefill (December 12, 2026)

On gfx1151 in the balanced power profile, UD-Q4_K_XL release builds before and after the dense tile change served the same two prompts in `gufo serve --sessions 1` with a 16,384-token context and speculation off. After a stock warm-up, each request skipped the prompt cache and generated 16 greedy tokens with top-5 logprobs. Heretic ran at scale 1 and synthetic F16 adapters at all 128 sites ran at 1e-20; their returned choices, logprobs included, matched byte for byte. Each pair ran back to back under one GPU lock, base first in rounds 1 and 3. The table gives mean times and the mean paired change over three rounds. All 36 measured requests recorded 0 ms of desktop GPU time. All 3,671 existing GPU function entries of the base release are byte-identical in the tiled release, which adds six tile kernels. A second dense tile build routes the same tiles with the same arithmetic: its replies to these requests (one leg per adapter) matched these byte for byte, and its per-site kernel times stayed within 0.4% (median per rank) of the first tiled build.

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, 1,917 / 2,120 tokens |
| --- | ---: | ---: | ---: |
| Heretic, rank 3 | 3115.06 → 3116.30 (+0.04%) | 3478.08 → 3484.86 (+0.19%) | +0.04% / +0.18% |
| Synthetic rank 16 | 3175.93 → 3119.35 (−1.78%) | 3543.35 → 3488.23 (−1.55%) | −0.00% / +0.11% |
| Synthetic rank 64 | 3498.38 → 3173.46 (−9.29%) | 3902.57 → 3502.29 (−10.26%) | −0.00% / −0.28% |

Heretic takes the unchanged kernel; its rounds ranged from −0.27% to +0.32%.

## Text LoRA above rank 64 (December 12, 2026)

On gfx1151 in the balanced power profile, a UD-Q4_K_XL release build with the 512-rank cap and revised storage cutoff registered two adapters without applying them. Each of two legs started a fresh one-session server with 16,384 tokens of context and speculation off, and sent each prompt stock and with each adapter at scale 1, back to back. The second leg reversed the order. Requests skipped the prompt cache and generated 16 greedy tokens. The table gives the mean of the two legs and the mean paired change against stock. Each leg began with an eight-token stock warm-up. Across the 12 timed requests and two warm-ups, desktop GPU time peaked at 0 ms per request (20 ms cutoff).

| Adapter | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode, ms/token |
| --- | ---: | ---: | ---: |
| Stock | 2993.4 | 3413.1 | 83.68 / 85.01 |
| Clef (F16, ranks 239–320) at 48 attention output, FFN down and recurrent output sites | 3062.0 (+2.3%) | 3545.0 (+3.9%) | +1.18 / +2.59 |
| NVIDIA SoloSpec (PEFT F32, rank 512) at 16 attention output and 48 recurrent output sites | 3290.5 (+9.9%) | 3746.4 (+9.8%) | +5.83 / +5.90 |

Both are shape tests. Clef is probably an embedding fine-tune, so a scratch copy kept only the sites Gufo accepts. SoloSpec is a drafter adapter. Its PEFT factors were written to GGUF unchanged, except that the `lora_a` columns of `ssm_out` were permuted from grouped to tiled value-head order (16 key heads, head size 128) to match the base weight. In SoloSpec, 734 values in 127 tensors round to zero within the [storage cutoff](../../../cli.md#text-models). All 128 tensors are stored as F16 and all 64 pairs take the tile. Resident factors take 441,030,656 bytes for Clef and 738,197,504 for SoloSpec.

## Text LoRA at the mixer inputs (December 12, 2026)

Same setup as above with a UD-Q4_K_XL release build that also accepts `attn_q`, `attn_k`, `attn_v`, `attn_qkv`, `attn_gate`, `ssm_alpha` and `ssm_beta`. Each server registered four adapters: a file with input sites and its output-only counterpart, twice. Two legs, the second in reverse order. The table gives the mean of the two legs and the mean paired change against stock. Desktop GPU time stayed at 0 ms on every request.

| Adapter | Pairs | Resident bytes | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode change, ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | | | 3016.5 | 3445.6 | (83.77 / 85.06) |
| Clef without FFN gate and up (F16, ranks 21–320) | 138 | 788,074,112 | 3235.2 (+7.3%) | 3693.4 (+7.2%) | +5.24 / +5.11 |
| Clef output sites only | 48 | 441,030,656 | 3162.3 (+4.8%) | 3566.1 (+3.5%) | +3.73 / +2.57 |
| harness-hub super-adapter without FFN gate and up (rank 96) | 128 | 402,653,184 | 3151.9 (+4.5%) | 3584.3 (+4.0%) | +3.14 / +2.91 |
| super-adapter output sites only | 80 | 311,427,072 | 3135.9 (+4.0%) | 3552.9 (+3.1%) | +1.94 / +1.94 |

| Synthetic adapter (F16, every site of the kind) | Pairs | Prefill, 1,917 tokens | Prefill, 2,120 tokens | Decode change, ms/token |
| --- | ---: | ---: | ---: | ---: |
| Stock | | 3028.1 | 3428.9 | (83.86 / 85.49) |
| Mixer inputs, rank 3 | 240 | 3121.1 (+3.1%) | 3545.4 (+3.4%) | +2.63 / +1.48 |
| Output sites, rank 3 | 128 | 3189.9 (+5.4%) | 3575.8 (+4.3%) | +2.56 / +1.01 |
| Mixer inputs, rank 64 | 240 | 3123.1 (+3.2%) | 3559.1 (+3.8%) | +3.90 / +2.54 |
| Output sites, rank 64 | 128 | 3165.0 (+4.5%) | 3589.1 (+4.7%) | +1.95 / +1.74 |

An input site adds its update to the projection buffer and keeps the projection's fused kernel, so its prefill cost is mostly the update itself. Below the FP16 route, an adapted layer's attention norm writes FP32 rows and quantizes them in a second launch. An output site splits its GEMM from the residual add, which is why the rank-3 output file costs more prefill than the rank-3 input file. On the 1,917-token prompt the two legs of some rows differ by up to 5.4 points (super-adapter input file: +7.2% and +1.8%). The 2,120-token prompt agrees within 0.4 points. All adapters kept the stock greedy text, and both legs returned identical choices, logprobs included. These are shape tests: Clef is probably an embedding fine-tune.

Heretic (output sites only, rank 3) returned byte-identical choices, including top-5 logprobs, from the release builds before and after this change, as did stock. Full logits were not compared. Each of two legs per build registered Heretic alone and sent the same requests in a fixed order. A rerun of the four legs above on a release build with the FP32 norm fix returned byte-identical replies.

## Text LoRA at FFN gate and up (December 12, 2026)

UD-Q4_K_XL release build on gfx1151, ROCm 10.1, balanced power profile. Each leg started a fresh server with one adapter registered at zero default scale or with no adapter. After an eight-token stock warm-up, each prompt ran at scale zero and scale one, with file and request order reversed on the second leg. One session, 16,384 tokens of context, speculative decoding off, prompt lookup disabled with `cache_prompt: false`, capture enabled, 16 greedy tokens, EOS ignored and top-5 logprobs. Desktop GPU time stayed at 0 ms on all requests.

The table gives two-leg means. The stock row uses a server without an adapter. Changes against stock use the paired scale-zero request in the same process. Decode numbers follow the two prompt lengths in order. Peak GTT is the absolute device counter sampled every 20 ms from launch through shutdown, including registration. The stripped files omit only FFN gate and up.

| File | Pairs | Resident bytes | Peak GTT (MiB) | Prefill, 1,917 tokens (ms) | Prefill, 2,120 tokens (ms) | Decode (ms/token) | Decode change from stock (ms/token) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 0 | 21,987.2 | 2,980.8 | 3,327.2 | 82.62 / 83.33 | — |
| Clef stripped | 138 | 788,074,112 | 22,740.3 | 3,204.4 (+7.9%) | 3,671.1 (+7.1%) | 87.50 / 90.23 | +5.03 / +5.06 |
| Clef whole | 186 | 1,335,910,016 | 23,264.3 | 3,481.9 (+17.1%) | 3,977.0 (+16.0%) | 92.52 / 94.42 | +9.69 / +9.43 |
| Super-adapter stripped | 128 | 402,653,184 | 22,372.3 | 3,118.3 (+5.0%) | 3,567.9 (+4.2%) | 85.20 / 87.93 | +2.47 / +2.91 |
| Super-adapter whole | 256 | 956,301,312 | 22,900.3 | 3,531.1 (+19.2%) | 3,999.0 (+16.8%) | 89.79 / 92.03 | +7.04 / +6.95 |

Adding gate and up to Clef (F16, ranks 21–320, 24 layers with these updates) cost 277.5 / 306.0 ms of prefill (+8.7% / +8.3%), 5.02 / 4.19 ms per decode token and 524 MiB of peak GTT over the stripped file. For the harness-hub super-adapter (F16, rank 96, all 64 layers) the increases were 412.8 / 431.1 ms (+13.2% / +12.1%), 4.58 / 4.10 ms per token and 528 MiB. The two legs agreed within 0.5 percentage points on all four prefill changes. These differences include both the extra updates and the cost of splitting the projections from SwiGLU.

All adapters kept the stock greedy text on these prompts. This measures file compatibility and cost. Heretic (rank 3, outputs only) and stock returned byte-identical choices including top-5 logprobs before and after the change, with two runs per build.
