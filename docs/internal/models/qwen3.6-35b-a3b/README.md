# Qwen3.6 35B-A3B implementation notes

Developer detail behind the [public model page](../../../models/qwen3.6-35b-a3b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

## What serves it

The `qwen` extension: `probe.cpp` recognises the `qwen35moe` architecture and
hands the model to the runner it shares with Qwen3.8 27B. The MTP head is
embedded in the weights and served by the Qwen Flash-Next runner, so this model
decodes speculatively without a separate drafter file.

There is no `src/models/qwen3_6/` directory. Model-specific work belongs in
`src/families/qwen/` and `src/models/qwen/`, and this directory holds only the
record of what it costs and what it gets wrong.

## What the load depends on

Three changes take a 131072-token context from "does not load" to "loads", and
each is a place to look first when memory accounting changes: the q8_0 K/V
cache, an activation scratch sized to the rows a prompt chunk can reach rather
than 4096, and a transfer pool that creates its HIP streams per leased slot.
[Experiments](EXPERIMENTS.md) has the byte table and the reasoning.

## K/V format

`--kv-cache q8_0` is what buys the context here; [experiments](EXPERIMENTS.md)
has the row cost, [benchmarks](BENCHMARKS.md) the measured rates. The codec is
the shared [KV row codec](../../../kv-codec.md).
