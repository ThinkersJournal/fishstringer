// SPDX-License-Identifier: MIT OR Apache-2.0
// Fused Q4_K x F32 gemv, baseline per-element form (correct and checkable first).
//
// output[n] = sum_k A[k] * dequant(W[n, k/256][k%256]); W is [N, K/256] super-blocks.
//
// Super-block layout (144 bytes; ggml block_q4_K, as in dequant_q4_km.slang):
//   [0..2) f16 d, [2..4) f16 dmin, [4..16) u8[12] packed 6-bit scales and mins, [16..144) u8[128] 4-bit quants.
// Element e (0..256): j = e / 64, half = (e % 64) / 32, l = e % 32,
//   quant byte = 16 + 32*j + l (low nibble when half = 0, high nibble when half = 1), sub-block is = 2*j + half,
//   value = d * sc(is) * nibble - dmin * m(is).
//
// Origin: `get_scale_min_k4` is a Slang translation of llama.cpp's function of the same name, and the decode order follows
// llama.cpp's dequantize_row_q4_K (ggml/src/ggml-quants.c at 9d57ce456c, MIT, Copyright (c) 2023-2026 The ggml authors),
// re-expressed per element. The licence text is in THIRD-PARTY-NOTICES.md.
//
// One workgroup per output column, 128 threads each stepping over K by 128, then a subgroup + shared-memory
// reduction whose cross-subgroup combine strides by the subgroup width.

struct Params {
    uint n;              // output length (N)
    uint k;              // contracted dim length (K, multiple of 256)
    uint blocks_per_row; // K / 256
    uint _pad;
};

[[vk::binding(0, 0)]] StructuredBuffer<float>   a_f32;   // [K]
[[vk::binding(1, 0)]] ByteAddressBuffer         w_q4_k;  // [N, K/256] super-blocks (raw bytes)
[[vk::binding(2, 0)]] RWStructuredBuffer<float> c_f32;   // [N]
[[vk::binding(3, 0)]] ConstantBuffer<Params>    p;

static const uint BYTES_PER_BLOCK = 144;
static const uint QK_K = 256;

groupshared float subgroup_partials[32];

uint load_u8(uint byte_off)
{
    uint word = w_q4_k.Load(byte_off & ~3u);
    return (word >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

uint2 get_scale_min_k4(uint j, uint scales_off)
{
    uint sc;
    uint m;
    if (j < 4u) {
        sc = load_u8(scales_off + j)      & 63u;
        m  = load_u8(scales_off + j + 4u) & 63u;
    } else {
        uint q_j4  = load_u8(scales_off + j + 4u);
        uint q_jm4 = load_u8(scales_off + j - 4u);
        uint q_j   = load_u8(scales_off + j);
        sc = (q_j4 & 0xFu) | ((q_jm4 >> 6u) << 4u);
        m  = (q_j4 >> 4u)  | ((q_j   >> 6u) << 4u);
    }
    return uint2(sc, m);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    uint n = gid.x;
    if (n >= p.n) return;

    uint tid = gtid.x;
    uint row_byte_off = n * p.blocks_per_row * BYTES_PER_BLOCK;

    float partial = 0.0;
    uint k_idx = tid;
    while (k_idx < p.k) {
        uint block_idx = k_idx / QK_K;
        uint e = k_idx % QK_K;
        uint j = e / 64u;
        uint half_idx = (e % 64u) / 32u;
        uint l = e % 32u;

        uint b = row_byte_off + block_idx * BYTES_PER_BLOCK;
        float d    = f16tof32(load_u8(b)      | (load_u8(b + 1u) << 8u));
        float dmin = f16tof32(load_u8(b + 2u) | (load_u8(b + 3u) << 8u));
        uint2 sm = get_scale_min_k4(2u * j + half_idx, b + 4u);

        uint qb = load_u8(b + 16u + 32u * j + l);
        uint nib = (half_idx == 0u) ? (qb & 0xFu) : (qb >> 4u);

        partial += a_f32[k_idx] * (d * float(sm.x) * float(nib) - dmin * float(sm.y));
        k_idx += 128u;
    }

    float sg_sum = WaveActiveSum(partial);
    uint sg_id = tid / WaveGetLaneCount();
    if (WaveIsFirstLane()) {
        subgroup_partials[sg_id] = sg_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    uint n_subgroups = 128u / WaveGetLaneCount();
    if (sg_id == 0) {
        float v = 0.0;
        for (uint sgi = tid; sgi < n_subgroups; sgi += WaveGetLaneCount()) {
            v = v + subgroup_partials[sgi];
        }
        float total = WaveActiveSum(v);
        if (WaveIsFirstLane()) {
            c_f32[n] = total;
        }
    }
}
