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
[build from source](docs/install.md#build-from-source).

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
[docs/install.md](docs/install.md#build-from-source) and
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
| `src/runtime/constraint/json_constraint.{hpp,cpp}` | The native tool-call dialect, and a `qwen_like` generalization that a Qwen-family artifact can select. |
| `src/ext/text.hpp` | The dialect contract carries the per-argument and per-call scan offsets the recovery path needs, and a `prefill_grid_tokens` capability. The offsets are live; `prefill_grid_tokens` is declared but unread, the checkpoint grid having moved to `prefill_alignment`. |
| `src/cli/main.cpp` | The Rust command line calls each one-shot command through a `noexcept` shim, so a command that throws (a drafter that cannot be opened, for one) aborted the process with a core dump. The shim reports the exception and exits 1 instead. `serve` keeps terminating, which its process handlers report. |
| `src/serving/text/text_model_runner.cpp` | An automatic RAM budget that the host narrows serves without RAM checkpoints instead of refusing to start; only an explicit `--cache-ram-bytes` refuses. `--cache-ram-bytes` itself is parsed by the Rust command line in `src/cli/dispatch`. |
| `src/serving/api/openai_chat.cpp` | The Laguna parser reaches the model's scanner through the dialect contract instead of naming the model. |
| `src/models/qwen/hip/dflash.hpp`, `src/models/qwen/hip/dflash/{executor.cpp,model.cpp}` | Device-side target-context injection, a rewind of the injected frontier, a persistent snapshot of that frontier, and a creation overload for a target that is not a `QwenGpuModel`. |
| `src/models/qwen/dflash_weights.{hpp,cpp}` | DFlash v1 weight loading. The Laguna drafter is a v1 model. |
| `src/families/qwen/kernels/dflash_kernels.{hpp,hip}` | The v1 attention gate and the per-tap RMSNorm. |
| `src/families/qwen/text/tokenizer.{hpp,cpp}` | The Laguna control tokens and the Laguna pre-tokenizer, which the artifact's chat template and tokenizer require. Upstream's Qwen4 pre-tokenizer sits beside them. |
| `src/models/qwen38_flash_next/kernels/rocm/**` | The richer MMQ surface the Laguna engine uses, the paired routed gate/up GEMM with a selectable tile width, and the routed GEMM tile widths the Laguna experts ask for. `Session::~Session` also drains the queue before releasing device storage and graphs: a launch queued by the last request can still reference both, and when the queue cannot be drained the storage is left to the driver's teardown rather than returned while live commands walk it. `TrimRollback` guards the same way and returns early when the depth is already trimmed, so the destructor needs its own drain. |
| `src/models/qwen38_flash_next/{kv_format,continuation_layout,continuation_adapter}.{hpp,cpp}` | The q8_0 K/V row plane the Qwen runner can store, carried alongside upstream's DFlash2 window and the MTP layout. |
| `src/models/qwen38_flash_next/extension.cmake`, `extension.json` | The MMQ kernel library is declared as an extension target and exported as `gufo::qwen38_flash_next_mmq`, because the Qwen and Laguna extensions link it and upstream's extension gate requires a declared dependency and a namespaced export. |
| `src/models/qwen/extension.cmake`, `extension.json` | Lists `qwen38_flash_next` in `depends` and links that extension's two exports. |
| `src/models/qwen/hip/arena.cpp` | The q8_0 plane lives in upstream's page-backed state region, so `d_attention_kv_q8` points into it instead of its own allocation; the plane geometry is shared by the snapshot copies; a purely recurrent model declares and snapshots no plane. |
| `src/models/inkling2/{engine,state_layout,cache_adapter}.{hpp,cpp}`, `src/models/inkling2/hip/{fast.hip,fast.hpp}`, `src/models/inkling2/{runner,extension}.*` | Inkling 2 Mini can store its K/V rows as q8_0, and its drafter context stays f16 whatever the target format is. The row width is a parameter of `StateLayout`, not a constant. |
| `src/families/qwen/kernels/sample.hip` | `LinearSpeculativeSamplingKernel` reported the draft token's weight through the array that holds the segment maxima, so a warp could overwrite a maximum another warp had not read yet; the residual CDF and the acceptance decision were wrong in about 40% of runs. The weights have their own array. Upstream's sorted path already does this. |
| `src/runtime/hip/transfer_pool.{hpp,cpp}` | A pool creates a lane's stream and a slot's event on first lease rather than at construction: a HIP stream reserves a command buffer in the device heap (8.5 MiB on ROCm 7 / gfx1151), and a pool sized for the worst case held 541 MiB before the first session existed. A creation that reports `hipErrorOutOfMemory` is retried once, which is what a driver that has just reclaimed a destroyed stream's queue reports. |
| `src/runtime/hip/component_cache_resources.cpp` | Reports the device heap the transfer lanes take, which a server with a handful of sessions was paying for all 64 of them. |
| `src/models/embedding_gemma2/extension.cmake` | Links `gufo_npu`, which the NPU encoder, audio tower and vision tower it compiles call. |
| `src/platform/npu/CMakeLists.txt` | A GPU-only tree (no XRT under `AUTO`, or `GUFO_ENABLE_NPU=OFF`) builds no backend module to load, and probing reports no device. |
| `CMakeLists.txt` | The KV codec in `gufo_core` (`src/runtime/quant/kv_codec`), its test, the Laguna tests, and the link fixes below. `GUFO_ENABLE_NPU` defaults to `AUTO`: the NPU module builds where XRT is present and a host without it builds the rest of the tree unchanged, because this fork's own models run on the GPU. `ON` requires XRT; `OFF` builds a GPU-only tree. `gufo_cache_hip` links `gufo_logging`, because the runtime diagnostic above lives in that library. `gufo_diagnostics` carries `src/cli/extension_diagnostics.cpp` and links `gufo_ext_runtime`, because `src/cli/diagnose/diagnose.cpp` calls it and every target that links the diagnostics library needs the symbols. |
| `cmake/Checks.cmake` | Registers the two Laguna suites in the hosted CPU gate, and adds them to the Windows skip list, where the extension is not selected and they have no targets. The block between `BEGIN GENERATED MODEL CTEST OVERRIDES` and its `END` is what the model list produces; the surrounding lines are the fork's own. |
| `cmake/GufoNpuDesigns.cmake` | `find_program` also looks in `<GUFO_XRT_INCLUDE_DIR>/../bin` for `xclbinutil`, which aiecc runs as its last step. A Linux XRT install keeps it out of `PATH`, so the design build failed on any host configured without XRT's bin directory exported. |
| `tools/ci/source-layout.json` | `src/runtime/hip/profile.hpp` and `src/runtime/sched/profile.hpp` are different components with the same name, and the two fork-edited serve sources sit above the size cap upstream sets for them. |
| `tests/runtime/cache/CMakeLists.txt`, `tests/runtime/cache/transfer_pool_test.cpp`, `tests/runtime/cache/backing_test.cpp`, `tests/runtime/cache/fake_hip/hip/hip_runtime.h` | The pool creates its lanes and slots on first lease, so the suites count native handles at the point they must exist rather than straight after construction, and inject each native creation failure across the leases that bring a pair into being. `backing_test` warms a pool before it injects a stream-allocation failure, because the driver's own allocations during the first lease would otherwise take the injection. The suite compiles `component_cache_resources.cpp` directly, so it names `gufo_logging` itself. |
| `tests/models/deepseek_v4_flash/CMakeLists.txt` | Undefined `ds4_*` symbols at link time, fixed here. |
| `tests/models/qwen27b/serving_test.cpp` | Serving-test API drift, fixed here. |
| `tests/models/qwen27b/sampling_test.hip` | Unchanged: the rollout test that caught the sampling race above. |
| `extensions.lock` | Adds `laguna` to upstream's shipped selection. Every other entry is upstream's. |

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
