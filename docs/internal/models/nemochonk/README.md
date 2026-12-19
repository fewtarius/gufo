# NemoChonk Nano: implementation notes

The model is `src/models/nemochonk`, a fork-only extension. It was adopted from
[lucasmcoleman/nemochonk-gufo-extension](https://github.com/lucasmcoleman/nemochonk-gufo-extension)
0.1.12 (MIT, see `src/models/nemochonk/LICENSE`). The engine quantizes the dense
linear weights to int8 at load and keeps the routed experts in their native
MXFP4.

It reads Mistral's released safetensors checkpoint and llama.cpp's GGUF
conversion of the same weights. `weights.cpp` presents both as the tensor names
and layout the engine loads: the GGUF source maps the block-indexed names back
to the checkpoint's sublayer numbers, undoes the conversion's Householder
update reordering for the GDP projections and the conv1d kernel, re-packs the
MXFP4 experts from GGML's block layout into the engine's nibble order (the two
are the same values, so the payloads match the checkpoint byte for byte), and
recovers the logits of the wide-residual connections. The GGUF stores the
scaled stream weights; those are passed through instead of being inverted.

The MTP layer of a GGUF is either its last block (`nemochonk.block_count` one
higher than the trunk, as `convert_hf_to_gguf.py` writes by default) or a
second file, `mtp-<name>.gguf`, whose last block holds `nextn.*`.

## Layout

| File | Contents |
| --- | --- |
| `engine.hpp`, `engine.hip` | weights, sessions, forward passes, MTP verify/commit, prompt-cache rows and state |
| `kernels.hpp` | the gfx1151 kernels: Gated DeltaProduct scan, sparse MQA with the lightning indexer, latent MoE, dense matvec/GEMM |
| `shape.hpp` | the model's dimensions, shared by the kernels and the loaders |
| `weights.hpp`, `weights.cpp` | the checkpoint view: Mistral safetensors or llama.cpp GGUF |
| `runner.cpp` | the `ext::TextModelRunner` and the prompt-cache adapter |
| `text.cpp`, `text.hpp` | tekken tokenizer, the V15 chat format, the tool-call dialect |
| `third_party/inkling2/` | JSON and pre-tokenizer code from inkling2-gufo (MIT) |
| `third_party/mimo_v26/LICENSE` | the prompt-cache adapter follows the MiMo-V2.6 extension (MIT) |

The layer pattern is `M` (Gated DeltaProduct, 32 layers), `*` (sparse MQA with
the lightning indexer, 8 layers), `E` (latent mixture of experts, 28 layers) and
`-` (dense FFN, 4 layers). Block 40 is the MTP layer, which the engine reads
from the same checkpoint (`mtp_*` weights) and runs to draft.

`--context 0` is the checkpoint's own context: `max_position_embeddings` of
params.json or `nemochonk.context_length` of a GGUF, 1,048,576 either way. The
key/value and indexer rows take `(ctx + 1) * 1156 * 9` bytes, about 10.2 GiB at
the native context.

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

## Weights test

`tests/weights_test.cpp` (`nemochonk_weights_test`) compares the GGUF view of a
checkpoint with the safetensors one: the MXFP4 expert payloads byte for byte, the
F32 and BF16 tensors exactly, the Q8_0 tensors within Q8_0's rounding, the
reordered conv1d kernel, the residual weights, the tokenizer built from the GGUF
metadata and the native context. It needs both checkpoints:

```sh
nemochonk_weights_test <safetensors-dir> <gguf> <mtp.gguf>
```

## Tool calls

NemoChonk's calls end with their JSON object and have no closing marker. Gufo
accepts that format since upstream gufo#2141 (`cea9eab`), which this fork
carries as a cherry-pick; see [FORK.md](../../../../FORK.md).
