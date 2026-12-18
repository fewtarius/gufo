# NemoChonk Nano

NemoChonk Nano is Mistral's 95.2B-parameter mixture-of-experts model, Mistral 5
Nano Preview, with 6.7B active parameters. Gufo runs it from Mistral's released
safetensors checkpoint on a Radeon 8060S (`gfx1151`) and drafts tokens with the
model's own MTP layer.

## Files

| File | Needed for |
| --- | --- |
| `consolidated.safetensors.index.json` and `consolidated-0000*-of-00004.safetensors` | Text |
| `tekken.json` | Text |

```sh
gufo model install nemochonk
```

## Run

Pass the model directory, or the model ID.

```sh
gufo serve llm --model nemochonk --context 65536 --sessions 1 --speculative mtp
```

The default is two drafts per step. The MTP layer was trained for three; pass
`--draft-tokens 3` for it, which is faster past about 12,000 tokens of context.

## Decoding modes

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | The model produces one token per step. |
| MTP | `--speculative mtp` | The MTP layer proposes up to three tokens; the model checks them in one pass and keeps the ones it agrees with. |

## Reasoning

The model reasons at low, high or max effort. A request that sets no effort gets
high; a request that turns reasoning off gets low. `reasoning_effort` selects
the level.

## Sampling

The model's defaults are temperature 1, top-p 1 and min-p 0.005. Requests can
override each one.

## Limits

- **Strix Halo only.** The kernels use RDNA 3.5 matrix instructions written for
  `gfx1151`.
- **One request at a time.** Use `--sessions 1`; more sessions are untested.
- **Text only.** The checkpoint's vision projector is not read.
- **Memory.** 57,437 MiB of GTT at `--context 65536` and 59,589 MiB at
  `--context 262144`, measured on 2026-12-17.
- **Weights licence.** The weights are Mistral 5 Ecosystem Open-Weight licence;
  see [the model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

## Quality and speed

Greedy text matches a bf16 vLLM run of the same weights on the first 16 tokens
of every test prompt, with perplexity within 1.6% and the same top choice at
95.9% of positions. Decode runs at 53 to 62 tokens per second and prefill at
about 1,250 tokens per second on Strix Halo. The measurements are in
[the internal notes](../internal/models/nemochonk/README.md).
