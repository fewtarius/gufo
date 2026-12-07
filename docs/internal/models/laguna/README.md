# Laguna S 2.1 implementation notes

Developer detail behind the [public model page](../../../models/laguna.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)
· [Checkpoint caching](CACHE.md) · [q8_0 K/V](KV-Q8.md)

## Shape

48 layers, hidden 3,072, 8 K/V heads of 128, 256 experts with 10 routed and one
shared expert, and a sliding window of 512 on 3 of every 4 layers. That period
splits the layers 36 to 12: the sliding-window layers keep a ring buffer, and
the 12 full-attention layers keep every row and carry the sparse selection.

The GGUF is sharded in three files; the model path is the first one.

## Where it runs

On the GPU. The forward pass has no NPU step, and there is no expert offload to
add one; the reason is in [experiments](EXPERIMENTS.md) and the device's shape
is in [the NPU notes](../../npu.md).

The extension is Linux-only (`platforms` in the manifest), so every reference
to its targets is guarded by `if(TARGET ...)` and a host on another OS still
configures. It lists `qwen38_flash_next` as a dependency, which supplies the
MMQ kernels the expert GEMMs use.

## Scheduling

The runner declares one scheduling profile: `pass_tokens` is
`min(max_context, 4096)`, one layer group, and a decode width of 1. The 4096
matters. Laguna does not implement `PrefillThrough`, so a cache checkpoint can
only land at a pass end, and a pass that consumes the whole context makes every
peer session wait out an entire prefill. At 4096 the passes interleave: peers
decode between them, and the checkpoint grid still has boundaries to snap to.

## Speculation

The drafter is a DFlash2 v1 model in its own BF16 GGUF. It predicts a block of
tokens from the target's tapped hidden states and each is verified against the
target's own logits, so an accepted draft is the target's token. The block size
is the provider's declared default of three tokens; `--draft-tokens` is
deprecated and ignored, so this declaration is what sets it. Laguna's runner
reads the length directly and ignores the draft policy. Sampled requests draft
too, using the target's temperature and a residual resample on a miss;
[experiments](EXPERIMENTS.md) records the rule.

## Attention

`LAGUNA_SPARSE_ATTN` selects Quest-style block selection on the 12
full-attention layers. It is a prefill lever: it is off by default, it is
approximate above about 18.5k tokens of context, and it costs decode, because
the block scoring is paid once per split per K/V head. [Experiments](EXPERIMENTS.md)
has the measured gains and their depth.

## K/V format

`LAGUNA_KV_CACHE_TYPE=q8_0` stores the attention cache as q8_0 rows through the
shared [KV row codec](../../../kv-codec.md); F16 is the default and both
[costs](KV-Q8.md) are measured.

## Layout

```
src/models/laguna/
  extension.json        manifest: provider, targets, options, docs
  extension.cmake       build definition
  extension.cpp         registration entry point, including the tool dialect
  provider.cpp          registers the provider with ext::Registry
  probe.cpp             recognises a Laguna GGUF
  runner.cpp/.hpp       the ext::TextModelRunner implementation
  drivers.cpp           bench, prompt and chat CLI drivers
  runtime/config.cpp    GGUF config parser, with the expected shape asserted
  chat_template.cpp     chat template
  tool_calls.cpp        native tool-call scanner
  pooled_layout.hpp     sparse-selection block geometry (64 tokens x 256 values)
  continuation_adapter.cpp  the cache::Adapter that maps session state to components
  settle.hpp            retry policy for a forward that returns non-finite logits
  reference.cpp         CPU reference implementation, unread by tests
  gpu/                  the GPU engine and its kernels
```

The reference implementation is the intended oracle and no test calls it;
[quality](QUALITY.md) records that as the largest gap in this model's
verification.
