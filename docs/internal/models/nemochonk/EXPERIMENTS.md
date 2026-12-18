# NemoChonk Nano experiments

What the upstream extension measured while it was written, in order of release.
Each change either kept every output bit-identical or changed one measurement by
the amount given.

## 0.1.1: attention split across workgroups

Passes of up to 4 tokens split attention across workgroups, then merge. Decode
10-20% faster at 1,024 to 12,000 tokens of context; answers unchanged.

## 0.1.2: 4-bit output head for drafting

The drafter scores its proposals with a 4-bit copy of the output head; the
target verifies over the int8 head, so answers are unchanged. With 2 drafts,
decode 7-9% faster (54.5 against 50.2 tokens/s at 1,024 tokens); 464 MiB more
memory.

## 0.1.3: tiled int8 GEMM for prompt passes

The prompt GEMM stages weights and activations through LDS in 128x128 tiles,
double buffered: 9.8 to 22.6 TOPS on the largest matrix. Prompts 33-37% faster
at 1,024 to 12,000 tokens; outputs bit-identical.

## 0.1.4: MoE experts for prompt passes, GDP scan

The routed experts' GEMMs run 256 rows per block of 8 waves and share
activations through LDS, decoding FP4 weights to int8 once per block. The
down projection went from 17.3 to 7.7 ms per 2,048-token pass, the up
projection from 10.0 to 8.2 ms. The Gated DeltaProduct scan loads a batch's
inputs before use and keeps gates in LDS. Prompts 20-29% faster; outputs
bit-identical.

## 0.1.5: prefill attention through LDS

A token's selected keys go through LDS in coalesced stages of 256 keys x 64
dims, values 64 keys at a time. 256 tokens against 2,048 selected keys of
8,192: 5.95 to 2.18 ms. Attention's share of an 8,192-token prompt: 2,451 to
1,075 ms. Prompts 6-16% faster; outputs bit-identical.

## 0.1.7, 0.1.8: the attention key pick

The indexer's top-2048 key pick was rewritten to coalesce score reads and place
keys with wave ballots, then to run as one block per token with a block scan per
radix byte. One pick at 131,072 positions: 0.476 to 0.145 ms. After a
131,072-token prompt a decode step takes 30.63 instead of 32.91 ms without
drafts. First token at 243,047 tokens: 567.7 s, then 242.7 s, then 236.8 s.

## 0.1.9: 4-bit dense weights

`NEMOCHONK_DENSE4=1` adds 4-bit copies used for batches of 1 to 4 tokens.
Decode without drafts 35.5 to 46.0 tokens/s at 1,024 tokens; with 2 drafts at
12,000 tokens, 61.9 to 70.1. 1.92 GB more memory. Attention output projections
and the output head stay at 8 bits: at 4 bits either set made the long prompt's
perplexity more than 50% worse.
