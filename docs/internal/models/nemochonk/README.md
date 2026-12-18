# NemoChonk Nano: implementation notes

The model is `src/models/nemochonk`, a fork-only extension. It was adopted from
[lucasmcoleman/nemochonk-gufo-extension](https://github.com/lucasmcoleman/nemochonk-gufo-extension)
0.1.12 (MIT, see `src/models/nemochonk/LICENSE`) and reads Mistral's released
safetensors checkpoint, not a GGUF: the engine quantizes the dense linear
weights to int8 at load and keeps the routed experts in their native MXFP4.

## Why not the GGUF

Unsloth's GGUF needs llama.cpp's NemoChonk graph. Gufo runs the model on its own
HIP kernels, like every other model in the tree, so it reads the checkpoint the
GGUF was converted from. `consolidated-*.safetensors` is 63.3 GB, close to
`UD-Q8_K_XL`'s 58.0 GB.

## Layout

| File | Contents |
| --- | --- |
| `engine.hpp`, `engine.hip` | weights, sessions, forward passes, MTP verify/commit, prompt-cache rows and state |
| `kernels.hpp` | the gfx1151 kernels: Gated DeltaProduct scan, sparse MQA with the lightning indexer, latent MoE, dense matvec/GEMM |
| `runner.cpp` | the `ext::TextModelRunner` and the prompt-cache adapter |
| `text.cpp`, `text.hpp` | tekken tokenizer, the V15 chat format, the tool-call dialect |
| `third_party/inkling2/` | JSON and pre-tokenizer code from inkling2-gufo (MIT) |
| `third_party/mimo_v26/LICENSE` | the prompt-cache adapter follows the MiMo-V2.6 extension (MIT) |

The layer pattern is `M` (Gated DeltaProduct, 32 layers), `*` (sparse MQA with
the lightning indexer, 8 layers), `E` (latent mixture of experts, 28 layers) and
`-` (dense FFN, 4 layers). Block 40 is the MTP layer, which the engine reads
from the same checkpoint (`mtp_*` weights) and runs to draft.

`NEMOCHONK_DENSE4=1` adds 4-bit copies of the dense weights for batches of 1 to
4 tokens, which speeds up decode by 20-30% at some accuracy cost; it is off by
default. See the upstream README for the measurements.

## Correctness evidence

From the upstream extension, measured on a Ryzen AI Max+ 395 (gfx1151, 128 GB)
with ROCm 7.2.2:

- Greedy text: the first 16 generated tokens match a bf16 vLLM run on all four
  test prompts.
- Perplexity: within -1.58% to +0.73% of vLLM's.
- Top choice: the same at 95.9% to 100% of positions.
- Drafting: with 1, 2 or 3 drafts the 64 generated tokens match the undrafted
  run on every prompt.

Decode is 53.7 to 61.5 tokens/s at 128 to 12,000 tokens of context with two
drafts, and prefill is 1,243 to 1,313 tokens/s at 1,024 to 12,000 tokens.

## Tool calls

NemoChonk's calls end with their JSON object and have no closing marker. Gufo
accepts that format since upstream gufo#2141 (`cea9eab`), which this fork
carries as a cherry-pick; see [FORK.md](../../../../FORK.md).
