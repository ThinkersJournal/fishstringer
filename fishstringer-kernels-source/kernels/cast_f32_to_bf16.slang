// SPDX-License-Identifier: MIT OR Apache-2.0
// Cast f32 → bf16. Pack 2 bf16 per u32 in the output buffer (matches
// the storage layout that matvec_bf16_b.glsl reads from).
//
// Requires `n` to be EVEN — the wrapper validates and falls back to
// CPU for odd-length tensors. One thread per output u32 (= one pair
// of bf16 elements). The conversion rounds to nearest, ties to even, and a
// NaN stays a NaN (sign and upper payload bits kept, quiet bit set); the same helper as the other bf16 kernels,
// with the full 23-bit mantissa test.

struct Params {
    uint n;       // number of f32 elements (also number of bf16 elements)
    uint _pad;
};

uint f32_to_bf16_bits(float x) {
    uint bits = asuint(x);
    uint exp_bits = (bits >> 23u) & 0xFFu;
    uint mant = bits & 0x7FFFFFu;
    if (exp_bits == 0xFFu && mant != 0u) {
        return (bits >> 16u) | 0x40u;
    }
    uint lsb = (bits >> 16u) & 1u;
    uint rounded = bits + 0x7FFFu + lsb;
    return (rounded >> 16u) & 0xFFFFu;
}

[[vk::binding(0, 0)]] StructuredBuffer<float>  input;   // f32, n elements
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> output;  // packed bf16, n/2 u32s
[[vk::binding(2, 0)]] ConstantBuffer<Params>   p;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID)
{
    uint pair_idx = gid.x;
    uint base = pair_idx * 2u;
    if (base + 1u >= p.n) return;

    uint lo_bits = f32_to_bf16_bits(input[base]);
    uint hi_bits = f32_to_bf16_bits(input[base + 1]);
    output[pair_idx] = lo_bits | (hi_bits << 16);
}
