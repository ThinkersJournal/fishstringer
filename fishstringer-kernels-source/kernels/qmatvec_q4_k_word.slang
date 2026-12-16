// SPDX-License-Identifier: MIT OR Apache-2.0
// Q4_K x F32 gemv, eight quants at a time.
//
// Same bindings, parameters and dispatch count as qmatvec_q4_k.slang. A thread takes one word of quant bytes
// (4 consecutive l of one j: 4 low-nibble elements and the 4 high-nibble elements 32 on), loads A as two float4,
// and applies d*sc and dmin*m once per four elements (d*sc*sum(a*q) - dmin*m*sum(a)). Sums are added in another
// order, so results differ by rounding. Measurements: docs/design-device-profile.md.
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

struct Params {
    uint n;              // output length (N)
    uint k;              // contracted dim length (K, multiple of 256)
    uint blocks_per_row; // K / 256
    uint _pad;
};

[[vk::binding(0, 0)]] StructuredBuffer<float4>  a_f32;   // [K], read four at a time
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

    // One unit is 8 elements: 32 units per block (j = 0..4, l4 = 0..8).
    for (uint unit = tid; unit < p.blocks_per_row * 32u; unit += 128u) {
        uint block_idx = unit / 32u;
        uint j = (unit / 8u) % 4u;
        uint l = (unit % 8u) * 4u;
        uint b = row_byte_off + block_idx * BYTES_PER_BLOCK;

        uint qw = w_q4_k.Load(b + 16u + 32u * j + l); // blocks are 144 bytes: word aligned
        uint dw = w_q4_k.Load(b);
        float d    = f16tof32(dw & 0xFFFFu);
        float dmin = f16tof32(dw >> 16u);
        uint2 sm0 = get_scale_min_k4(2u * j,      b + 4u);
        uint2 sm1 = get_scale_min_k4(2u * j + 1u, b + 4u);

        uint a_at = (block_idx * QK_K + 64u * j + l) / 4u;
        float4 a_lo = a_f32[a_at];
        float4 a_hi = a_f32[a_at + 8u];
        float4 q_lo;
        float4 q_hi;
        [unroll]
        for (uint i = 0; i < 4; i++) {
            q_lo[i] = float((qw >> (i * 8u)) & 0xFu);
            q_hi[i] = float((qw >> (i * 8u + 4u)) & 0xFu);
        }
        partial += d * (float(sm0.x) * dot(a_lo, q_lo) + float(sm1.x) * dot(a_hi, q_hi))
                 - dmin * (float(sm0.y) * (a_lo.x + a_lo.y + a_lo.z + a_lo.w)
                         + float(sm1.y) * (a_hi.x + a_hi.y + a_hi.z + a_hi.w));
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
