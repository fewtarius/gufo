// Shapes of the NemoChonk Nano checkpoint that both the host loaders and the
// kernels depend on.
#pragma once

namespace gufo::models::nemochonk {

constexpr int D = 3072, VOCAB = 262144;
// Gated DeltaProduct: heads, key and value width, Householder updates;
// convolved channels (q, k, v), then gate, decay and beta rows.
constexpr int GH = 24, KD = 128, VD = 64, HP = 3,
              QKV = GH * (KD * (1 + HP) + VD * HP), GOUT = GH * VD,
              GIN = QKV + GOUT + GH * (1 + HP);
constexpr int SLOTS = 5, RING = 8,
              MAXROWS = 4;  // the state after p tokens is in slot p % SLOTS,
                            // the input of position p in row p % RING
// Sparse MQA: heads, head width, indexer heads and width, selected keys; rows
// of its fused projection.
constexpr int QH = 16, HD = 256, IH = 4, ID = 128, SEL = 2048;
constexpr int PK = QH * HD, PV = PK + HD, PIK = PV + HD, PIW = PIK + ID,
              PIQ = PIW + 32, PN = PIQ + IH * ID;
// Latent MoE.
constexpr int NE = 512, TOPK = 10, LAT = 768, EH = 4096, TILES = 4;
constexpr int ROW_GAP =
    128;  // rows of 4,096 bytes and its multiples collide in DRAM
constexpr int DENSE_FFN = 12288;  // the two dense Clamped ReLU^2 FFNs

}  // namespace gufo::models::nemochonk
