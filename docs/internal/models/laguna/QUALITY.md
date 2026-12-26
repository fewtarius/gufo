# Laguna S 2.1 quality

## Reference

The CPU reference implementation lives in `src/models/laguna/reference.cpp`. It
computes the forward pass on the host, one token at a time, from the same GGUF.

It is the intended oracle, and nothing in the tree calls it: no test compares GPU
logits against `ReferenceModel`, so that comparison runs by hand when a kernel
changes and is not a gate. Wiring it into a test is the largest missing piece of
this model's verification.

## Automated checks

- `laguna.chat_template` compares the chat template with golden cases built from
  the artifact's own Jinja template.
- `laguna.tool_calls` drives the native `<tool_call>` dialect scanner.
- `laguna.kv_q8` checks the device q8_0 store and dequantizer against the host
  codec, asserting byte-for-byte equality.

Prefill also checks against itself. `gufo bench --validate-prefill N` compares
one multi-token `Append` with the same N tokens appended one at a time, and on a
top-1 mismatch it prints both argmax tokens and their logit margins. Every width
tested during the port matched except **n=16**, which diverges with WMMA enabled
and with it disabled. That makes it a near-tie in the model rather than a kernel
defect, and it stays open.

## Accepted divergences

These are deliberate, and each is a property of the implementation rather than a
defect:

- **Block-sparse attention.** Above about 18.5k tokens of context the selection
  is approximate: a query reads 2 sink blocks, a 32-block local window and the
  256 best-scoring older 64-token blocks. Below that every candidate fits the
  budget and the result is exact. Needle-in-a-haystack matched dense at every
  depth tested.
- **The q8_0 KV cache.** Lossy by construction. See [KV-Q8.md](KV-Q8.md). F16 is
  the default.
- **F16 routed expert rows.** Both routed projections store their rows in F16:
  the gate/up output feeds the down projection and the down output feeds the
  combine, as the Qwen4 expert kernels do. Gate/up keeps its 1/64 activation
  scale so the F16 rows stay in range. Greedy output therefore drifts from an
  all-F32 pass the way every Q8 quantization change in this model does; the
  batched-versus-sequential spread at 100 prefill tokens is unchanged
  (top-1 match, max_abs_diff 1.85).
- **DFlash2 speculative decoding.** The drafter's proposals are verified against
  the target's own logits, so an accepted draft is the target's token. A rejected
  draft costs a verification pass, not correctness. The drafter's block matrices
  are stored as Q8_0 at load, which moves its proposals but not the tokens that
  are accepted from them.

## Replay guarantees

A snapshot restored into a session reproduces the cold session's output. The
session snapshot carries the attention K/V cache, the sparse pooled block bounds
and the drafter's injected-context frontier, so a restore does not re-derive any
of them from the restored state.

## Unresolved gaps

- No test compares GPU logits against the CPU reference; see above.
- The batched-versus-sequential divergence at n=16 has no root cause yet.
- The q8_0 KV cache has no measured KL divergence against F16 for this model. The
  codec contract is shared and its device path is checked against the host codec
  byte for byte, but the per-model quality cost is unmeasured.
- Tool calls need a description. The artifact's template renders `tool | tojson`
  of what the client sent, and a function sent without a description is called
  far less reliably under `tool_choice: "auto"`: the model answers in prose
  instead ("I don't have access to a function called ...") for some names,
  while `tool_choice: "required"` calls it. Every client that builds tool
  definitions from a schema sends one.
- **UI side requests get a label prefix.** Asked to reply with only `TITLE`,
  Laguna answers `TITLE: Blue Lantern and Empty Shelf`; asked for only `TAGS`
  it lists them after the label. The suite that checks this
  (`pressure_ui_title`, `pressure_ui_tags`) expects the single word, which
  Qwen3.8-27B returns. The rest of `cache-pressure` passes for Laguna once the
  budget matches what its checkpoints publish (`--sessions 1` and
  `--cache-ram-bytes` at about half the bytes 48 background requests publish).
  Parse the first line or the value after the label rather than expecting an
  exact reply.
