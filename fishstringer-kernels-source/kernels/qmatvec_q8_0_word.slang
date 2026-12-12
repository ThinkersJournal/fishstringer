// SPDX-License-Identifier: MIT OR Apache-2.0
// Q8_0 x F32 gemv, eight quants at a time.
//
// Same bindings, parameters and dispatch count as qmatvec_q8_0.slang. The
// difference is the K loop: a thread takes 8 consecutive quant bytes of one
// block, loads them as two words, loads the matching elements of A as two
// float4, and applies the block's scale once to their sum. Sums are added in
// another order, so results differ by rounding.
//
// Measurements: docs/design-device-profile.md.

struct Params {
    uint n;              // output length (N)
    uint k;              // contracted dim length (K, must be multiple of 32)
    uint blocks_per_row; // K / 32 — number of Q8_0 blocks per output row
    uint _pad;
};

[[vk::binding(0, 0)]] StructuredBuffer<float4>  a_f32;      // [K], read four at a time
[[vk::binding(1, 0)]] ByteAddressBuffer         w_q8_0;     // [N, K/32] blocks (raw bytes)
[[vk::binding(2, 0)]] RWStructuredBuffer<float> c_f32;      // [N]
[[vk::binding(3, 0)]] ConstantBuffer<Params>    p;

static const uint BYTES_PER_BLOCK = 34;
static const uint BLCK_SIZE = 32;

// Shared memory for cross-subgroup reduction (up to 32 subgroups at
// workgroup size 128; a 4-lane subgroup would need 32, narrower is unsupported).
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

    // One unit is 8 quant bytes of a block: 8 elements.
    for (uint unit = tid; unit < p.blocks_per_row * 4u; unit += 128u) {
        uint block_idx = unit / 4u;
        uint group = unit % 4u;
        uint off = row_byte_off + block_idx * BYTES_PER_BLOCK; // even: 34 bytes per block
        uint scale_word = w_q8_0.Load(off & ~3u);
        float d = f16tof32((scale_word >> ((off & 2u) * 8u)) & 0xFFFFu);
        uint at = off + 2u + group * 8u;
        uint2 packed;
        if ((at & 2u) == 0u) {
            packed = w_q8_0.Load2(at);
        } else {
            uint3 three = w_q8_0.Load3(at & ~3u);
            packed = (three.xy >> 16u) | (three.yz << 16u);
        }
        float4 lo;
        float4 hi;
        [unroll]
        for (uint i = 0; i < 4; i++) {
            uint up = 24u - i * 8u; // moves byte i to the top, to sign-extend it
            lo[i] = float(int(packed.x << up) >> 24);
            hi[i] = float(int(packed.y << up) >> 24);
        }
        uint at4 = block_idx * (BLCK_SIZE / 4u) + group * 2u; // K is a multiple of 32
        float s = dot(a_f32[at4], lo) + dot(a_f32[at4 + 1u], hi);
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
