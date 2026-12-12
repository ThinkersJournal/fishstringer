// SPDX-License-Identifier: MIT OR Apache-2.0
// Q4_0 x F32 gemv, four quant bytes at a time.
//
// Same bindings, parameters and dispatch count as qmatvec_q4_0.slang. The
// difference is the K loop: a thread takes a group of 4 quant bytes (8
// elements) of one block, loads them as a word, loads the matching elements
// of A as two float4, and applies the block's scale once to their sum. Sums
// are added in another order, so results differ by rounding.
//
// Measurements: docs/design-device-profile.md.

struct Params {
    uint n;              // output length (N)
    uint k;              // contracted dim length (K, must be multiple of 32)
    uint blocks_per_row; // K / 32 — number of Q4_0 blocks per output row
    uint _pad;
};

[[vk::binding(0, 0)]] StructuredBuffer<float4>  a_f32;      // [K], read four at a time
[[vk::binding(1, 0)]] ByteAddressBuffer         w_q4_0;     // [N, K/32] blocks (raw bytes)
[[vk::binding(2, 0)]] RWStructuredBuffer<float> c_f32;      // [N]
[[vk::binding(3, 0)]] ConstantBuffer<Params>    p;

static const uint BYTES_PER_BLOCK = 18;
static const uint BLCK_SIZE = 32;

groupshared float subgroup_partials[32];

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

    // One unit is one 4-byte group of quant bytes: 8 elements.
    for (uint unit = tid; unit < p.blocks_per_row * 4u; unit += 128u) {
        uint block_idx = unit / 4u;
        uint group = unit % 4u;
        uint off = row_byte_off + block_idx * BYTES_PER_BLOCK;
        uint scale_word = w_q4_0.Load(off & ~3u);
        float d = f16tof32((scale_word >> ((off & 2u) * 8u)) & 0xFFFFu);
        uint at = off + 2u + group * 4u;
        uint packed;
        if ((at & 2u) == 0u) {
            packed = w_q4_0.Load(at);
        } else {
            uint2 two = w_q4_0.Load2(at & ~3u);
            packed = (two.x >> 16u) | (two.y << 16u);
        }
        float4 lo;
        float4 hi;
        [unroll]
        for (uint i = 0; i < 4; i++) {
            uint byte = (packed >> (i * 8u)) & 0xFFu;
            lo[i] = float(int(byte & 0x0Fu) - 8);
            hi[i] = float(int(byte >> 4u) - 8);
        }
        uint at4 = block_idx * (BLCK_SIZE / 4u) + group; // K is a multiple of 32
        float s = dot(a_f32[at4], lo) + dot(a_f32[at4 + 4u], hi);
        partial += s * d;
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
