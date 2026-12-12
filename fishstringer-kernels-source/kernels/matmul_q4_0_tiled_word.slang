// SPDX-License-Identifier: MIT OR Apache-2.0
// Fused Q4_0 x F32 matmul for M > 1, four quant bytes at a time.
//
// Same bindings, parameters and dispatch counts as matmul_q4_0_tiled.slang.
// The difference is the K loop, as in qmatvec_q4_0_word.slang: a thread takes
// a group of 4 quant bytes (8 elements) of one block, and for each of the TM
// rows loads the matching elements of A as two float4. Sums are added in
// another order, so results differ by rounding.
//
// Measurements: docs/design-device-profile.md.

struct Params {
    uint m;              // M rows (batch * seq)
    uint n;              // N cols
    uint k;              // contracted dim
    uint blocks_per_row; // K / 32
};

[[vk::binding(0, 0)]] StructuredBuffer<float4>  a_f32;    // [M, K]
[[vk::binding(1, 0)]] ByteAddressBuffer         w_q4_0;   // [N, K/32] blocks
[[vk::binding(2, 0)]] RWStructuredBuffer<float> c_f32;    // [M, N]
[[vk::binding(3, 0)]] ConstantBuffer<Params>    p;

static const uint BYTES_PER_BLOCK = 18;
static const uint BLCK_SIZE = 32;
static const uint TM = 8;     // M rows per workgroup tile
static const uint WG_SIZE = 128;

// Subgroup partials, one column per m row. 16 subgroups max at WG=128.
groupshared float sg_partials[TM][32];

uint load_u8(uint byte_off)
{
    uint word_off = byte_off & ~3u;
    uint byte_in_word = byte_off & 3u;
    uint word = w_q4_0.Load(word_off);
    return (word >> (byte_in_word * 8u)) & 0xFFu;
}

float load_f16_scale(uint byte_off)
{
    uint lo = load_u8(byte_off);
    uint hi = load_u8(byte_off + 1);
    return f16tof32(lo | (hi << 8u));
}

float dequant_elem(uint block_byte_off, uint elem, float d)
{
    uint nibble_idx;
    bool is_high;
    if (elem < 16) { nibble_idx = elem; is_high = false; }
    else           { nibble_idx = elem - 16; is_high = true; }
    uint packed = load_u8(block_byte_off + 2 + nibble_idx);
    uint raw = is_high ? (packed >> 4u) : (packed & 0x0Fu);
    int x = int(raw) - 8;
    return float(x) * d;
}

[shader("compute")]
[numthreads(WG_SIZE, 1, 1)]
void main(
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    uint n = gid.x;
    uint m_base = gid.y * TM;
    if (n >= p.n) return;

    uint tid = gtid.x;
    uint row_byte_off = n * p.blocks_per_row * BYTES_PER_BLOCK;

    // Per-thread register partials, one per m row in the tile.
    float partial[TM];
    for (uint i = 0; i < TM; i++) partial[i] = 0.0f;

    // One unit is one group of 4 quant bytes: 8 elements. A block starts on
    // a word or two bytes into one, so a group is either one word or the two
    // halves of neighbouring words.
    for (uint unit = tid; unit < p.blocks_per_row * 4u; unit += WG_SIZE) {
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
        uint base = block_idx * BLCK_SIZE + group * 4u;

        // Fan out the one weight load across TM A rows.
        [unroll]
        for (uint m_off = 0; m_off < TM; m_off++) {
            uint m = m_base + m_off;
            if (m < p.m) {
                uint row = (m * p.k + base) / 4u; // K is a multiple of 32
                float s = dot(a_f32[row], lo) + dot(a_f32[row + 4u], hi);
                partial[m_off] += s * d;
            }
        }
    }

    // Subgroup + cross-subgroup reduction, one m row at a time.
    uint sg_id = tid / WaveGetLaneCount();
    uint n_subgroups = WG_SIZE / WaveGetLaneCount();

    [unroll]
    for (uint m_off = 0; m_off < TM; m_off++) {
        float sg_sum = WaveActiveSum(partial[m_off]);
        if (WaveIsFirstLane()) {
            sg_partials[m_off][sg_id] = sg_sum;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Cross-subgroup: subgroup 0 reduces the per-SG partials for each m.
    if (sg_id == 0) {
        [unroll]
        for (uint m_off = 0; m_off < TM; m_off++) {
            float v = 0.0f;
            for (uint sgi = tid; sgi < n_subgroups; sgi += WaveGetLaneCount()) {
                v = v + sg_partials[m_off][sgi];
            }
            float total = WaveActiveSum(v);
            if (WaveIsFirstLane()) {
                uint m = m_base + m_off;
                if (m < p.m) {
                    c_f32[m * p.n + n] = total;
                }
            }
        }
    }
}
