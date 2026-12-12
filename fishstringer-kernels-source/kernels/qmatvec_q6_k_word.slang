// SPDX-License-Identifier: MIT OR Apache-2.0
// Q6_K x F32 gemv, sixteen quants at a time.
//
// Same bindings, parameters and dispatch count as qmatvec_q6_k.slang. The
// difference is the K loop: one word of qh bytes holds the high bits of 16
// elements (four groups g), so a thread takes those 16 together, loads the
// quant and scale bytes as words and the matching elements of A as four
// float4, and applies the block's d once to their sum. Sums are added in
// another order, so results differ by rounding.
//
// Measurements: docs/design-device-profile.md.
//
// Super-block layout (210 bytes; BlockQ6K in fuel-quantized, ggml block_q6_K):
//   [0..128)    u8[128]  ql: low 4 bits of each quant
//   [128..192)  u8[64]   qh: high 2 bits of each quant
//   [192..208)  i8[16]   scales, one per 16 elements
//   [208..210)  f16 d
// Element e (0..256): half h = e / 128, r = e % 128, group g = r / 32 (0..3), l = r % 32,
//   ql byte  = h*64 + l + (g & 1)*32   (low nibble when g < 2, high nibble when g >= 2)
//   qh byte  = 128 + h*32 + l,  2 bits at shift 2*g
//   scale    = i8 at 192 + h*8 + l/16 + 2*g
//   value    = d * scale * (((nibble) | (qh_bits << 4)) - 32)
// This is ggml's dequantize_row_q6_K written per element.
//
// Origin: the decode order follows llama.cpp's dequantize_row_q6_K (ggml/src/ggml-quants.c at 9d57ce456c,
// MIT, Copyright (c) 2023-2026 The ggml authors), re-expressed per element; no code is copied. The licence text
// is in THIRD-PARTY-NOTICES.md.

struct Params {
    uint n;              // output length (N)
    uint k;              // contracted dim length (K, multiple of 256)
    uint blocks_per_row; // K / 256 — super-blocks per output row
    uint _pad;
};

[[vk::binding(0, 0)]] StructuredBuffer<float4>  a_f32;      // [K], read four at a time
[[vk::binding(1, 0)]] ByteAddressBuffer         w_q6_k;     // [N, K/256] super-blocks (raw bytes)
[[vk::binding(2, 0)]] RWStructuredBuffer<float> c_f32;      // [N]
[[vk::binding(3, 0)]] ConstantBuffer<Params>    p;

static const uint BYTES_PER_BLOCK = 210;
static const uint QK_K = 256;

groupshared float subgroup_partials[32];

// Load 4 bytes at an even byte offset (blocks are 210 bytes, so a block can start mid-word).
uint load4(uint byte_off)
{
    if ((byte_off & 2u) == 0u) {
        return w_q6_k.Load(byte_off);
    }
    uint2 two = w_q6_k.Load2(byte_off & ~3u);
    return (two.x >> 16u) | (two.y << 16u);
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

    // One unit is 16 elements of a block: 4 consecutive l for every g of one half h.
    for (uint unit = tid; unit < p.blocks_per_row * 16u; unit += 128u) {
        uint block_idx = unit / 16u;
        uint h = (unit / 8u) % 2u;
        uint l = (unit % 8u) * 4u;
        uint b = row_byte_off + block_idx * BYTES_PER_BLOCK;

        uint ql0 = load4(b + h * 64u + l);
        uint ql1 = load4(b + h * 64u + l + 32u);
        uint qh = load4(b + 128u + h * 32u + l);
        // Scale of group g is byte 192 + h*8 + l/16 + 2*g.
        uint scale_off = b + 192u + h * 8u;
        uint2 scales = uint2(load4(scale_off), load4(scale_off + 4u));
        uint d_off = b + 208u;
        float d = f16tof32((w_q6_k.Load(d_off & ~3u) >> ((d_off & 2u) * 8u)) & 0xFFFFu);

        uint a_at = (block_idx * QK_K + h * 128u + l) / 4u; // K is a multiple of 256
        float sum = 0.0;
        [unroll]
        for (uint g = 0; g < 4; g++) {
            uint low = ((g & 1u) != 0u ? ql1 : ql0) >> (g < 2u ? 0u : 4u);
            float4 q;
            [unroll]
            for (uint i = 0; i < 4; i++) {
                uint nibble = (low >> (i * 8u)) & 0xFu;
                uint high = (qh >> (i * 8u + 2u * g)) & 3u;
                q[i] = float(int(nibble | (high << 4u)) - 32);
            }
            uint word = g < 2u ? scales.x : scales.y;
            uint at_byte = l / 16u + 2u * (g & 1u);
            int sc = int(word << (24u - at_byte * 8u)) >> 24; // sign-extended
            sum += dot(a_f32[a_at + g * 8u], q) * float(sc);
        }
        partial += sum * d;
    }

    // Subgroup reduction + cross-subgroup reduction through shared memory.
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
