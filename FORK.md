# gufo-laguna

This is a fork of [gufo-org/gufo](https://github.com/gufo-org/gufo) that adds
the **Laguna S 2.1** model.

It is not a replacement for upstream Gufo. Upstream remains the engine; this
fork carries the Laguna model family, the pieces of shared infrastructure
Laguna needs that upstream does not have, and the changes to upstream's own
files that Laguna's presence requires.

## What this fork adds

| | |
|---|---|
| **Laguna S 2.1** | A MoE text model on gfx1151: 48 layers, hidden 3,072, 8 KV heads of 128, 256 experts with 10 routed plus a shared expert, sliding-window attention of 512 on 3 of every 4 layers. See [docs/models/laguna.md](docs/models/laguna.md). |
| **Block-sparse attention** | Quest-style block selection on the 12 full-attention layers, opt-in via `LAGUNA_SPARSE_ATTN`. A prefill win that grows with depth: +52% at 141k tokens. |
| **DFlash2 speculative decoding** | The drafter predicts a block of tokens from the target's tapped hidden states; each is verified against the target's own logits. |
| **Native tool calls** | Laguna's `<tool_call>{name}<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` dialect, compiled into the sampler as a grammar and read back by a scanner. |
| **KV row codec** | A model-agnostic q8_0/q4_0 row codec in `src/runtime/quant/kv_codec/`, with the contract in [docs/kv-codec.md](docs/kv-codec.md). The Laguna engine and the Qwen runner can store their K/V cache as q8_0. See [Laguna](docs/internal/models/laguna/KV-Q8.md) and [Qwen](docs/internal/models/qwen3.8-27b/KV-Q8.md). |
| **Sampled-request speculation** | The server drafts for sampled requests as well as greedy ones, using the prompt CLI's acceptance rule. |

## What this fork does not carry

- **Laguna's expert offload.** Laguna's forward pass has no NPU step, so the
  shared-expert gate/up is computed on the GPU like every other matrix. The NPU
  runtime itself is in the tree and built; what is absent is a place in
  Laguna's forward pass that would use it. [The NPU](#the-npu) has the reason.
- **Flint and GLM-5.3.** Models from the fork this work started from, which
  upstream does not have and this fork does not need.
- **A separate NemoChonk Nano extension.** Upstream v0.44.0 ships
  `src/models/nemochonk_nano`; the fork's `src/models/nemochonk` (adopted from
  [lucasmcoleman/nemochonk-gufo-extension](https://github.com/lucasmcoleman/nemochonk-gufo-extension))
  is retired in its favor. The safetensors checkpoint reader it carried is not
  part of upstream's extension.
- **A fork-specific Flash-Next performance series.** The series in this tree is
  upstream's, documented under
  [docs/internal/models/qwen3.8-flash-next](docs/internal/models/qwen3.8-flash-next/README.md).

## The NPU

The XDNA NPU is part of this tree and built with it. `src/core/npu` drives the
device through XRT, `src/core/npu/kernels` holds the designs compiled at build
time, and three sidecar encoders run on it: EmbeddingGemma 2 with `--npu`,
Qwen3-ASR and Qwen3-TTS.

It is a second engine, not a helper for the GPU. Measured on a Strix Halo on
November 13, 2026
([evidence](docs/internal/models/embeddinggemma-2/BENCHMARKS.md#npu)),
standalone embedding runs at 15-31% of the GPU's throughput. The designs do
matrix products; norms, activations and softmax stay on the host, about 190
dependent dispatches per request, and the program is limited by data movement
rather than arithmetic ([the NPU notes](docs/internal/npu.md)). What the NPU
buys is concurrency: those encoders hold the array while the GPU holds a chat
model, and neither waits for the other.

The NPU therefore earns its place on work that runs beside the GPU, not inside
its critical path. That is the whole of the Laguna decision: decode on this
part moves as much data as it computes, and both engines draw on the same
memory, so a dispatch and a copy per layer reallocates the bottleneck instead
of relieving it.

`GUFO_ENABLE_NPU` defaults to `AUTO`: the module builds where XRT is present,
and a host without XRT builds the rest of the tree unchanged. `ON` requires
XRT. To install it, see
[build from source](docs/install/source.md).

## How to build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON \
  -DENGINE_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build --parallel
```

The pinned-toolchain build needs no local ROCm install:

```sh
nix build .#release
```

Prerequisites, the CMake presets and the rest of the setup are in
[docs/install/source.md](docs/install/source.md) and
[docs/internal/development.md](docs/internal/development.md).

The maintainer's own workspace sources `../scripts/env.sh rocm` first to put
ROCm on `PATH` and wraps the server in `../gufo-run.sh`. Neither script is part
of this repository, so the commands here do not use them.

## How to run

```sh
gufo serve llm --host 0.0.0.0 --port 9090 \
  --model models/Laguna-S-2.1-UD-Q4_K_XL-00001-of-00003.gguf --context 131072 \
  --speculative dflash2 \
  --dflash-model models/Laguna-S-2.1-DFlash-BF16-gufo.gguf --draft-tokens 2
```

The weights are three shards; the path is the first one. `-d` is the short form
of `--draft-tokens` on `gufo serve`; `gufo prompt` has no `-d` and wants the
long form.

`LAGUNA_KV_CACHE_TYPE=q8_0` stores the attention K/V cache as q8_0 instead of
F16. See [docs/internal/models/laguna/KV-Q8.md](docs/internal/models/laguna/KV-Q8.md).

## Layout

The Laguna model follows upstream's extension contract, so it is laid out the
way every other model is:

```
src/models/laguna/
  extension.json        the manifest: providers, targets, options, docs
  extension.cmake       the build definition
  provider.cpp          registers the provider with ext::Registry
  probe.cpp             recognises a Laguna GGUF
  runner.cpp            the ext::TextModelRunner implementation
  runner.hpp            the runner header
  drivers.cpp           the bench, prompt and chat CLI drivers
  runtime/config.cpp    the GGUF config parser
  chat_template.cpp     the chat template
  tool_calls.cpp        the native tool-call scanner
  reference.cpp         the CPU reference implementation
  gpu/                  the GPU engine and its kernels
```

## Changes to upstream's own files

Upstream keeps the layer split that v0.39.0 introduced: `src/protocol`,
`src/formats`, `src/runtime`, `src/platform`, `src/serving`, alongside
`src/models`, `src/families` and `src/ext`. These are the fork's edits to
upstream's own files, at the paths they have in that tree. Each one is small
and self-contained; `git diff v0.40.0 -- src` lists the whole of the change.

| File | Why |
|---|---|
| `src/ext/text.hpp` | The dialect contract carries the per-argument and per-call scan offsets the recovery path needs, and a `prefill_grid_tokens` capability. The offsets are live; `prefill_grid_tokens` is declared but unread, the checkpoint grid having moved to `prefill_alignment`. |
| `src/runtime/diagnostics/gpu_architecture.hpp`, `src/runtime/diagnostics/machine_inventory/src/{arch,compatibility,inventory}.rs`, `src/cli/src/diagnose/machine.rs` | `GUFO_SUPPORTED_HIP_ARCHITECTURES` admits the RDNA 3 `gfx11xx` and `gfx12xx` parts beside the RDNA 3.5 APUs, so the inventory reports them as supported and the check names the set it accepts. The C++ rule lives in `gpu_architecture.hpp`; the Rust reader and the compatibility wording carry the same set, and `gpu_architecture_test` pins the case-insensitive PCI-id lookup. |
| `src/serving/text/text_model_runner.cpp` | An automatic RAM budget that the host narrows serves without RAM checkpoints instead of refusing to start; only an explicit `--cache-ram-bytes` refuses. `--cache-ram-bytes` itself is parsed by the Rust command line in `src/cli/dispatch`. |
| `src/models/qwen/hip/dflash.hpp`, `src/models/qwen/hip/dflash/{executor.cpp,model.cpp}` | Device-side target-context injection, a rewind of the injected frontier, a persistent snapshot of that frontier, and a creation overload for a target that is not a `QwenGpuModel`. A BF16 draft artifact's block matrices are quantized to Q8_0 on device at load: the same proposal round reads them all, and on Laguna's 2.1 GB drafter that read is 30.9 vs 29.0 tok/s (same accepted drafts). |
| `src/models/qwen/dflash_weights.{hpp,cpp}` | DFlash v1 weight loading. The Laguna drafter is a v1 model. |
| `src/families/qwen/kernels/dflash_kernels.{hpp,hip}` | The v1 attention gate and the per-tap RMSNorm. |
| `src/families/qwen/text/tokenizer.{hpp,cpp}` | The Laguna control tokens and the Laguna pre-tokenizer, which the artifact's chat template and tokenizer require. Upstream's Qwen4 pre-tokenizer sits beside them. |
| `src/families/qwen/qwen4exp_mmq/**` | The richer MMQ surface the Laguna engine uses: the Q8_0 dense quantize/GEMM split (`qwen4exp_mmq_q8_1_mmq_bytes`, `qwen4exp_mmq_quantize_q8_1_mmq`, `qwen4exp_mmq_q8_0_dense_gemm_preq`), `qwen4exp_mmq_dense_vec` with its dense Q4_K/Q5_K/Q5_1/Q4_1/Q6_K dispatch, Q6_K in the routed vector projection, and the header-defined `MMVQ_MAX_*` limits. |
| `src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp` | The q8_0 K/V row plane the Qwen runner can store: packed stores and loads in `PrepareAttention`, `StoreKv`, `RerotateKeys`, `Attention` and `WmmaCausalAttention`. |
| `src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp`, `kernels_routed_gemm.hip.cpp`, `kernels_routed_wide.hip.hpp` | The paired routed gate/up GEMM with a selectable tile width and an output scale, the routed down-projection tile widths the Laguna experts ask for (64, 192) and `RoutedF16GemmQ8Wide`, which `kernels_routed_gemm.hip.cpp` includes. The wide Q8_0 dense path stages K in 4-block LDS rounds (1366 -> 1385 tok/s pp2048 on Laguna) for planar and plain weights alike. |
| `src/families/qwen/qwen4exp_engine/rocm/{executor,executor_layers,executor_passes,device_model}.cpp`, `device_model.hpp` | The K/V format travels with the session state and the snapshot (`kv_format` in the header); `Projection` re-encodes routed BF16 experts and Q4_K/Q5_K/IQ4_XS tiles as documented by the fork's loader fixes; `Session::~Session` drains the queue before releasing device storage and graphs, and `TrimRollback` guards the same way; the capture-stall report; the routed gate/up refusal names its dispatch; the q8_0 plane, KV-format selection, the host memory trace (`GUFO_TRACE_LOAD`), and the GPU memory fault reporter install in `Executor::Create`. |
| `src/families/qwen/qwen4exp_engine/rocm/dflash2.hip` | `#pragma clang fp reassociate(off) contract(off)` in the Q6_K GEMV, so a Q6_K row rounds alike at every pass width on this toolchain too. |
| `src/families/qwen/qwen4exp_engine/{engine,engine.hpp,runner}.cpp*` | The K/V format option and its validation, the non-finite logit diagnostic, the K/V format report and `QWEN_KV_CACHE_TYPE=q8_0` remedy in the resource claim, and the keep-q8-head decision for drafters. |
| `src/families/qwen/qwen4exp_model/{kv_format.{hpp,cpp},cpu_ops.cpp,ngram.cpp,weights.cpp}` | The q8_0 K/V format, Q5_0 and K-quant rows in the CPU decoder and n-gram table, the wider format lists for a 4-bit K-quant file, and the `output_hc` fallback for sidecars that name the nextn head mixer that way. |
| `src/families/qwen/qwen4exp_engine/{continuation_layout.hpp,continuation_adapter.cpp}`, `continuation_identity.hpp` | The q8_0 K/V row plane carried alongside upstream's DFlash2 window and the MTP layout. |
| `src/models/qwen/extension.cmake`, `extension.json` | Lists `qwen38_flash_next` in `depends`, links `gufo_qwen_qwen4exp_mmq`, and adds the Qwen3.6 35B-A3B docs page to the manifest. |
| `src/models/qwen/hip/arena.cpp` | The q8_0 plane lives in upstream's page-backed state region, so `d_attention_kv_q8` points into it instead of its own allocation; the plane geometry is shared by the snapshot copies; a purely recurrent model declares and snapshots no plane. |
| `src/models/inkling2/{engine,state_layout,cache_adapter}.{hpp,cpp}`, `src/models/inkling2/hip/{fast.hip,fast.hpp}`, `src/models/inkling2/{runner,extension}.*` | Inkling 2 Mini can store its K/V rows as q8_0, and its drafter context stays f16 whatever the target format is. The row width is a parameter of `StateLayout`, not a constant. |
| `src/families/qwen/kernels/sample.hip` | `LinearSpeculativeSamplingKernel` reported the draft token's weight through the array that holds the segment maxima, so a warp could overwrite a maximum another warp had not read yet; the residual CDF and the acceptance decision were wrong in about 40% of runs. The weights have their own array. Upstream's sorted path already does this. |
| `src/runtime/quant/ggml_dequant.{hpp,cpp}` | `QuantizeQ4_K`, ggml's `quantize_row_q4_K_ref` with the draft-head quantizer's plain-IEEE rounding, shared by the IQ4_XS upload re-encode and the MTP tests. A zero 6-bit scale keeps the search's codes, as ggml and the device kernel do. |
| `src/runtime/hip/transfer_pool.{hpp,cpp}` | A pool creates a lane's stream and a slot's event on first lease rather than at construction: a HIP stream reserves a command buffer in the device heap (8.5 MiB on ROCm 7 / gfx1151), and a pool sized for the worst case held 541 MiB before the first session existed. A creation that reports `hipErrorOutOfMemory` is retried once, which is what a driver that has just reclaimed a destroyed stream's queue reports. |
| `src/runtime/hip/component_cache_resources.cpp` | Reports the device heap the transfer lanes take, which a server with a handful of sessions was paying for all 64 of them. |
| `src/runtime/hip/memory_fault.{hpp,cpp}`, `address_space.{hpp,cpp}`, `scratch_arena.{hpp,cpp}`, `state_{lendable_range,page_pool,region,shared_page}.{hpp,cpp}` | The GPU memory fault reporter: ROCr's system event handler (`hsa_amd_register_system_event_handler`, resolved from the loaded ROCr) logs the faulting address, its reason bits, the gufo buffer that owns it (state region geometry and page state, parked slot, scratch arena page and set, pool scratch slot, lendable page), the `/proc/self/maps` VMA and host memory. Owner lookups take try_lock. `PagePool::ForDevice` and the qwen4exp `Executor::Create` install it. |
| `src/models/embedding_gemma2/extension.cmake` | Links `gufo_npu`, which the NPU encoder, audio tower and vision tower it compiles call. |
| `src/platform/npu/CMakeLists.txt` | A GPU-only tree (no XRT under `AUTO`, or `GUFO_ENABLE_NPU=OFF`) builds no backend module to load, and probing reports no device. |
| `CMakeLists.txt` | The KV codec in `gufo_core` (`src/runtime/quant/kv_codec`), its test, and the link fixes below. A model's own suites register in its own `tests/CMakeLists.txt`. `GUFO_ENABLE_NPU` defaults to `AUTO`: the NPU module builds where XRT is present and a host without it builds the rest of the tree unchanged, because this fork's own models run on the GPU. `ON` requires XRT; `OFF` builds a GPU-only tree. `gufo_cache_hip` and `gufo_mem_hip` link `gufo_logging`, because the runtime diagnostics above live in those libraries. `gufo_diagnostics` now carries `src/serving/program/model/cpp/diagnose.cpp`, the C++ half of the Rust diagnostics command, and `src/cli/extension_diagnostics.cpp` is gone with v0.46.0's Rust move. `platform_publish_test` links `gufo_platform`, which owns both `publish.cpp` and the `os_info.cpp` leaf whose `RandomU64` its Windows branch calls. |
| `cmake/GufoNpuDesigns.cmake` | `find_program` also looks in `<GUFO_XRT_INCLUDE_DIR>/../bin` for `xclbinutil`, which aiecc runs as its last step. A Linux XRT install keeps it out of `PATH`, so the design build failed on any host configured without XRT's bin directory exported. |
| `cmake/GufoExtensionDiscovery.cmake`, `tests/extensions/discovery_test.py` | A lock-mode selection excludes an extension whose manifest leaves out the platform, as discovery does, instead of failing the configure: `extensions.lock` names `laguna`, which is Linux-only, and the Windows release package builds from the lock. An explicit `-DGUFO_EXTENSIONS=` selection still refuses one. |
| `tools/ci/source-layout.json` | The duplicate names the fork's own files share with upstream's (`profile.hpp`, `ledger.*`, `adapter.hpp`, ...) and the size caps for the fork-edited sources that sit above the limit. |
| `.github/workflows/{checks,linux-build,windows-build,caches,warm-caches,devlab-windows,devlab-linux,pr-title}.yml` | The fork's branch model: its integration branch is `unstable` and it has no `main`. Triggers, Cachix and cache-save gates name `refs/heads/unstable`; `caches.yml` checks out and prunes `unstable`, and `PROTECTED_REF: refs/heads/unstable` names the ref whose caches the budget protects. `warm-caches.yml` runs on `unstable` so it fills the check compiler caches. `windows-build.yml` keeps the fork's release path: the release tag is checked out from this repository, the packaging tools come from `stable`, the tag regex accepts the `fewtarius-` prefix, and the job keeps the 180-minute limit a cold release build needs. `linux-build.yml`'s candidate step allows the cold build the fork's missing Cachix token needs. |
| `tools/ci/main_caches.py`, `tools/ci/prune_caches.py`, `tests/tools/{main_caches_test,cache_simulation,cache_workflows_test}.py` | `main_caches.py` reads `PROTECTED_REF` (default `refs/heads/main`) for the protected ref and names it in its reports and dispatches. The AUR cache belongs to upstream's release flow and is not part of the fork's budget, and the Windows NPU design cache cap is sized for the fork's designs. |
| `tests/serving/text/component_text_cache_prompt_test.cpp` | The stock-charge figures the fork's cache `Impl` and `RetentionPolicy` produce, 88 bytes over upstream's. |
| `tests/runtime/cache/CMakeLists.txt`, `tests/runtime/cache/transfer_pool_test.cpp`, `tests/runtime/cache/backing_test.cpp`, `tests/runtime/cache/fake_hip/hip/hip_runtime.h` | The pool creates its lanes and slots on first lease, so the suites count native handles at the point they must exist rather than straight after construction, and inject each native creation failure across the leases that bring a pair into being. `backing_test` warms a pool before it injects a stream-allocation failure, because the driver's own allocations during the first lease would otherwise take the injection. The suite compiles `component_cache_resources.cpp` directly, so it names `gufo_logging` itself. |
| `src/models/deepseek41flash/{runner.cpp,tool_calls.cpp}`, `kernels/rocm/mmq/{common.hip.hpp,ds41_ggml_stubs.h,vendors/hip.h}`, `dspark_sampler.hpp` | Compiler-warning and diagnostics fixes: `static inline` helpers in the vendored headers, the `logprobs` and `terminal_logprobs` defaults in the runner's stop paths, and the tool-dialect hooks. |
| `src/models/qwen/tests/qwen27b/CMakeLists.txt` | The serving test drives the Qwen model directly, so it links `gufo_qwen_hip` and `gufo_qwen_vision`, and follows the serving API drift. |
| `extensions.lock` | Adds `laguna` to upstream's shipped selection. Every other entry is upstream's. |

### What the v0.46.0 merge needed

v0.46.0 is the largest Rust move yet: the text request path, the request
scheduler (with its C ABI in `src/serving/text/scheduler`), the media services,
the program/model host and the diagnostics reports were rewritten in Rust.
Eleven C++ files the fork had edited were deleted upstream and their carries
were re-homed:

- `src/serving/text/text_generation_scheduler.cpp` (and its headers):
  `LogStateWait` gained a level and `state_preempted` is logged at `kWarn`;
  `ReportCaptureStall` reports a capture parked over 60 s once. Both are now in
  `src/serving/text/scheduler/src/` (`log.rs` gains `Level::Warn`, `state.rs`,
  `finish.rs`, `worker.rs` + `request.rs` fields), together with
  `cache_snapshot_ms=` in the generation log (`backend/src/result.rs`).
- `src/runtime/diagnostics/{system_inventory,compatibility,fingerprint,artifact_validator,gpu_architecture}.*`
  and `src/cli/diagnose/diagnose.cpp`: the wider GPU set and the 8ce7ccbeb fixes
  (unknown PCI id leaves the architecture empty; case-insensitive lookup) are
  in `machine_inventory/src/arch.rs`, `inventory.rs` and `compatibility.rs`, and
  the `machine_inventory_test` cross-check now compares against the fork's
  `gpu_architecture.hpp` rule. The machine goldens and the diagnostic-artifact
  goldens were regenerated for the wider set (gfx1100 is supported).
- `src/cli/command_failure.hpp` and the `noexcept` shims (`src/cli/text/`,
  `src/cli/transcribe/`, `src/cli/video/`, `src/cli/dispatch/cpp/`) are gone:
  upstream's Rust dispatcher passes the result through `GufoCliOut` and reports
  failures itself, so the guard has no caller left. `src/cli/command_failure.hpp`
  was removed with them.
- `src/serving/text/generation_metrics.hpp` and `scheduled_text_request.hpp` are
  superseded by `backend/src/result.rs` and the scheduler's ABI.

Other merge repairs: `qwen4exp_engine/rocm/device_model.cpp` had four
`allocations.push_back(ptr)` restored by the auto-merge where the fork uses
`Track(ptr)` (a packed-arena slice must not be recorded for its own `hipFree`);
`src/models/qwen/hip/arena.cpp` keeps the fork's MoE scratch inside upstream's
new `TakeBuffers`, and its `Count` path; `dflash/model.cpp` re-applies the v1
support and the BF16->Q8_0 requant onto the new `DeviceWeights` accounting;
`text_model_runner.cpp` keeps the settled-reserve helpers beside upstream's
`ExpertCacheRelief`; `video_jobs` takes the `Ending` guard (which subsumes the
fork's publish-after-change fix); `src/runtime/hip/bandwidth.cpp` keeps the
error-checked transfers and RAII cleanup while the statistics move to Rust;
`managed_alloc_test` gains the `hipFree` its fake HIP lacked.

`tests/runtime/hip/uncounted_allocations.json` grew the qwen engine's entries
(`PackBlockMatrix`'s requant, `prefill_chunk.cpp`'s profile slab, one more
snapshot plane). Four clang-format violations remain in files untouched by the
merge (`rr_gemm.hpp`, `host_pressure*`, `video_jobs_scenario_test.cpp`); they
are the host clang-format 20 disagreeing with the pinned one, as AGENTS.md
notes.

### What the v0.45.0 merge needed

The merge dropped a few fork edits that were re-applied afterwards: the
`windows-build.yml` release path (tag repository, packaging tools, the
`fewtarius-` tag form, the job limit), the fork's stock-charge figures, and the
cache-budget branch model above, which upstream's new scripts had written for a
`main` branch this repository does not have. `fork-release.yml` passes
`windows-build.yml` the `bundle` and `checks` parts v0.45.0 split the build
into.

v0.45.0 moved the command line into Rust (`src/cli/dispatch`), the HTTP routes
and the media services with them. `src/cli/main.cpp` is gone, and with it the
fork's exception guard: the `noexcept` shims the Rust command line calls are
now `src/cli/dispatch/cpp/*.cpp` and the C++ entry points they call
(`src/cli/text/text_model.cpp`, `src/cli/transcribe/transcribe.cpp`,
`src/cli/video/video.cpp`). The guard moved there, sharing
`src/cli/command_failure.hpp`. A command that throws is reported and exits 1
rather than terminating.

The Laguna parser reaches the model's scanner through the dialect contract
upstream now publishes (`ToolDialectId`, `FindToolDialect`, the scan offsets),
so the fork's `src/serving/api/openai_chat.cpp` edit and its `qwen_like`
generalization in `src/runtime/constraint/json_constraint.*` are gone: the
fork and upstream are identical in both places.

Model tests moved from `tests/models/<model>/` to
`src/models/<model>/tests/`, and `cmake/Checks.cmake` is replaced by
`gufo_add_test` in each directory, so the fork no longer generates test lists
into a shared file. The fork's suites live in `src/models/laguna/tests/`.
Qwen27b's serving test now sits at `src/models/qwen/tests/qwen27b/`.

The fork's GPU support set reaches the new Rust command line:
`src/cli/diagnose/diagnose.cpp` reports a `gfx11xx`/`gfx12xx` part as
supported and `src/cli/dispatch/src/machine.rs` names the accepted set.

`CMakeLists.txt` regained `GUFO_SUPPORTED_HIP_ARCHITECTURES` and the NPU
`AUTO` default, which the merge had dropped a second time: upstream's
configure required XRT of every host and restricted
`CMAKE_HIP_ARCHITECTURES` to the RDNA 3.5 APUs, so a RDNA 3 host could
neither configure without XRT nor build for its own GPU. The list now carries
`gfx1250` too, which `gpu_architecture.hpp` has always named.

### What the v0.44.0 merge needed

v0.44.0 split the qwen4exp kernel translation units: the routed-expert GEMMs
moved from `kernels_gemm.hip.cpp` to `kernels_routed_gemm.hip.cpp`, and the
selection kernels (SelectBlocks and friends) moved from
`kernels_attention.hip.cpp` to `kernels_select.hip.cpp`. The fork's K/V row
plane (`KvFormat`, the `kv_row.hpp` helpers) and routed GEMM edits followed
them; `kernels_routed_wide.hip.hpp` moved its include to
`kernels_routed_gemm.hip.cpp`.

v0.44.0 migrates every model's benchmark results into `benchmarks.json`
(`gufo-benchmarks/2`) and rewrites model-bench. The fork's models were migrated:
`laguna` and `qwen3.6-35b-a3b` gain a `benchmarks.json`; the handheld (AYANEO
Flip KB, gfx1103) results are stored on a new `Phoenix` platform in
`PLATFORM_RULES` instead of an `@artifacts-flip` marker directory, and
`qwen3.8-27b` carries its handheld suites the same way. The legacy
`*-gufo.json` artifacts are deleted.

v0.44.0 added its own `src/models/nemochonk_nano` extension. It uses the same
C++ namespace (`gufo::models::nemochonk`) and probe key (`gguf:nemochonk`) as
the fork's `src/models/nemochonk`, so both cannot link into `gufo`; the fork's
extension is retired and upstream's adopted. The fork's GGUF reader and native
context are in upstream's extension; its Mistral safetensors reader is not
carried.

The v0.43.0 merge had kept the fork's side of
`tests/serving/text/text_generation_scheduler_test.cpp` wholesale, dropping
upstream's added test cases; v0.44.0's file is taken and the fork's
`CapacityForFullSessions` fixture is re-applied.

### What the v0.42.0 merge needed

v0.42.0 split the old `src/models/qwen38_flash_next/` sources out into the
shared `src/families/qwen/` tree (`qwen4exp_model`, `qwen4exp_engine`,
`qwen4exp_mmq`, `qwen4exp_kernels`) and renamed `src/models/deepseek_v4_flash`
to `src/models/deepseek41flash`. The fork's edits moved with them:

- The q8_0 K/V plane, the MMQ surface, the paired routed GEMM and the executor
  protections that used to live under `src/models/qwen38_flash_next/` are now
  the `src/families/qwen/qwen4exp_*` rows in the table above. `DeviceModel`'s
  load-format rules and the `KVFormat` helpers moved to `qwen4exp_model`.
- `src/models/qwen38_flash_next` is again a thin binding (traits + operator
  table) like upstream's; the fork no longer edits its `extension.cmake` or
  `extension.json` except for the `kv_format` CPU test entry.
- `Executor::SessionBytes`, `Executor::DeclareSessionState` and the snapshot
  header carry the K/V row format; the fork's `KvFormat` and upstream's
  `MixerHeads` travel together.
- `qwen4exp_engine/engine.cpp` and `rocm/kernels_gemm.hip.cpp` sat over the
  3000-line source-layout cap after the merge: `NonFiniteLogitsError` moved to
  `engine.hpp`, and the Laguna-facing routed entry points moved to
  `kernels_routed_wide.hip.hpp`, included at the end of `kernels_gemm.hip.cpp`.
- `tools/ci/generate-infrastructure.py --write` regenerated the model-dependent
  infrastructure (Checks.cmake, the vendored-path list in check-format, docs
  and devlab manifests) at the new paths.
- `CMakeLists.txt` regained `GUFO_SUPPORTED_HIP_ARCHITECTURES` and the NPU
  `AUTO` default beside upstream's `if(ENGINE_ENABLE_HIP)` block, which had
  lost its `endif()` in the merge.

### What the v0.40.0 merge needed

The merge itself had to resolve three kinds of drift, and the tree was red
after it until they were done.

Paths: v0.39.0 moved every layer (`src/core` became `src/protocol`,
`src/formats`, `src/runtime` and `src/platform`; `src/cli/serve` became
`src/serving`; the tests mirror the new tree). The fork's additions moved with
them: the KV row codec is `src/runtime/quant/kv_codec`, the context-fit helper
is `src/runtime/hip/context_fit.hpp`, the device-profile helper is
`src/runtime/hip/profile.hpp`, host pressure is `src/runtime/cache`, and the
GPU architecture report is `src/runtime/diagnostics/gpu_architecture.hpp`.

Signatures: `ContinuationLayout` took a row format from the fork and a DFlash2
window from upstream, so it takes both; `Executor::Options` carries the K/V
format and DFlash2's feature taps; `StateLayout` takes a `DraftShape`, the
format and a drafter that is no longer a fixed three layers;
`Model::SessionBytes` keeps the optional format.

Build: `gufo_diagnostics` owns the extension report, the extension lock lost a
duplicated `qwen38_flash_next`, and the tests that include `src/...` paths
followed their sources.

## Keeping up with upstream

Upstream moves fast. The fork tracks it through the `upstream` remote; there is
no `main` branch in this repository, because a local mirror only drifted from
the remote it was meant to copy.

```sh
git fetch upstream
git switch -c merge/upstream-x.y.z unstable
git merge upstream/main
```

- Merge or rebase onto `upstream/main` before starting anything that touches
  shared infrastructure. The Laguna-specific files conflict rarely.
- The shared-infra edits listed above are where conflicts land. Keep them as
  separate commits from the Laguna work, so a conflict resolution is a
  reviewable diff rather than a merge.
- Take `version.txt` and `CHANGELOG.md` from upstream: they describe upstream's
  release, not the fork's work. [docs/internal/releasing.md](docs/internal/releasing.md)
  has the full procedure, including the tag that records the adoption.
- The serve layer moved into `src/ext/`. A refactor of that layer hits
  `runner_body.inc` and the DFlash executor first.

## Provenance

The Laguna model support was ported from
[mikealanni/gufo](https://github.com/mikealanni/gufo) (MIT), where the model
was first brought up. The KV row codec's numeric contract was derived from
the [Gufetto](https://github.com/fewtarius/gufetto) fork's Flash-Next q8 KV
work; the implementation here is independent. See `NOTICE` and
`THIRD_PARTY_NOTICES.md`.

