# NemoChonk Nano quality

The evidence below comes from the upstream extension
([lucasmcoleman/nemochonk-gufo-extension](https://github.com/lucasmcoleman/nemochonk-gufo-extension)),
which compared the engine with a bf16 vLLM run of the same weights (Mistral's
vLLM with ROCm patches) on 4 prompts of 5 to 4,651 tokens. It has not been
re-run here.

| Measure | Result |
| --- | --- |
| Greedy text, first 16 tokens | The same on all 4 prompts |
| Perplexity, release 0.1.5 | Within -1.58% to +0.73% of vLLM |
| Top choice, longest prompt | The same at 4,459 of 4,651 positions (95.9%) |
| Drafted vs undrafted, 1, 2 or 3 drafts | The same 64 generated tokens, 12 of 12 runs |

Releases 0.1.1 to 0.1.5 produce bit-identical output.

## Dense 4-bit mode

`NEMOCHONK_DENSE4=1` trades quality for speed; it is off by default. With the
4-bit values in every batch (`sim`), the 4,651-token prompt scores 0.94% worse
perplexity than vLLM and the top choice matches at 92.7% of positions. With the
option as shipped, greedy text still matches vLLM on 3 of the 4 prompts and
drafted text matches undrafted text on all 12 runs.
