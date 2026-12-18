# NemoChonk Nano benchmarks

The numbers below come from the upstream extension's engine test tool
(`tests/oracle.cpp`) on its author's machine: one Ryzen AI Max+ 395 (gfx1151,
128 GB), ROCm 7.2.2, greedy decoding, one sequence. They have not been
re-measured on the maintainer's hardware.

## Decode

Tokens per second, by prompt length and drafted tokens:

| Prompt tokens | 0 drafts | 1 draft | 2 drafts (default) | 3 drafts |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 35.4 | 50.7 | **53.7** | 52.6 |
| 1,024 | 35.4 | 49.5 | **55.0** | 50.9 |
| 4,096 | 34.6 | 49.7 | **49.5** | 46.8 |
| 12,000 | 34.4 | 53.4 | **61.5** | 62.6 |

## Prefill

| Prompt tokens | Time | Tokens/s |
| ---: | ---: | ---: |
| 1,024 | 0.8 s | 1,243 |
| 4,096 | 3.1 s | 1,313 |
| 12,000 | 9.5 s | 1,263 |

## Through `gufo serve`

Upstream release 0.1.5: a 40,227-token prompt read at 1,194.6 tokens/s (first
token after 33.8 s), then decoded at 54.7 tokens/s with 2 drafts. Of 1,650
drafted tokens, 1,220 were accepted (74%).

## Long context

Release 0.1.8 with `--context 262144`: a needle test found all three needles in
a 126,047-token and a 243,047-token prompt. First token after 110.1 s
(1,145.7 tokens/s) and 236.8 s (1,026.7 tokens/s); decode 57.7 and 52.7
tokens/s.

## Memory

| Context | GTT |
| ---: | ---: |
| 65,536 | 57,437 MiB |
| 262,144 | 59,589 MiB |

Measured on 2026-12-17 on the machine above with `--sessions 1`.
