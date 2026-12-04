#pragma once

// Row limits of the routed vector kernels.
//
// They live in their own header because the dispatch that honours them is
// host code, and the kernel header that owns the kernels is not: it needs the
// device builtins. A limit stated twice is a limit that drifts, so the kernel
// header and the dispatch both read this one.

/// Tokens one dense vector projection takes per launch.
constexpr int MMVQ_MAX_BATCH_SIZE = 8;

/// Rows one wide gated routed projection takes per launch.
constexpr int MMVQ_MAX_ROUTED_BATCH = 64;
