#pragma once
#include "fp4.cuh"

namespace packing {
// A power-of-two team owns 16 consecutive values. Both MXFP8 blocks and
// NVFP4 blocks are complete, even in a partial final warp (width % 64 == 0).
template <int Lanes> __device__ inline float maximum(float peak) {
    static_assert(Lanes >= 1 && Lanes <= 16 && !(Lanes & (Lanes - 1)));
    int start = threadIdx.x & (32 - Lanes);
    unsigned mask = ((1u << Lanes) - 1) << start;
#pragma unroll
    for (int delta = Lanes / 2; delta; delta >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, delta));
    return peak;
}

template <int Lanes, bool MX, bool Activate>
__global__ void pack(const BF *__restrict__ x, Nvfp4 dst, int width, int blocks) {
    static_assert(Lanes == 1 || Lanes == 2 || Lanes == 4 || Lanes == 8);
    constexpr int count = 16 / Lanes;
    int tid = blockIdx.x * blockDim.x + threadIdx.x, block = tid / Lanes;
    if (block >= blocks)
        return;
    alignas(count > 8 ? 16 : count * 2) BF raw[count];
    memcpy(raw, __builtin_assume_aligned(x + tid * count, count > 8 ? 16 : count * 2), sizeof(raw));
    float v[count], peak = 0;
#pragma unroll
    for (int j = 0; j < count; ++j) {
        v[j] = Activate ? activation<false>(float(raw[j])) : float(raw[j]);
        peak = fmaxf(peak, fabsf(v[j]));
    }
    if constexpr (MX) {
        float a = maximum<2 * Lanes>(peak) / 448.f;
        float mx = __uint_as_float((__float_as_uint(a) + 0x7fffffU) & 0x7f800000U);
        // Every nonzero MX scale obtained from finite BF16 is a normal
        // power of two. Its reciprocal is exact, including for tiny scales.
        float inv = mx ? 1.f / mx : 0.f;
        peak = 0;
#pragma unroll
        for (int j = 0; j < count; j += 2) {
            float2 pair = make_float2(v[j] * inv, v[j + 1] * inv);
            float2 rounded = static_cast<float2>(__nv_fp8x2_e4m3(pair));
            v[j] = mx ? bf(rounded.x * mx) : 0.f;
            v[j + 1] = mx ? bf(rounded.y * mx) : 0.f;
            peak = fmaxf(peak, fmaxf(fabsf(v[j]), fabsf(v[j + 1])));
        }
    }
    __nv_fp8_e4m3 scale(maximum<Lanes>(peak) * (4.f / 6));
    if (!(tid % Lanes)) {
        int row = block / (width / 16), col = block % (width / 16);
        int tile = row / 128 * (width / 64) + col / 4;
        dst.scales[tile * 512 + (row % 32) * 16 + row % 128 / 32 * 4 + col % 4] = scale.__x;
    }
    float inv = scale.__x ? 4.f / float(scale) : 0.f;
    alignas(count / 2) uint8_t bytes[count / 2];
#pragma unroll
    for (int j = 0; j < count / 2; ++j)
        bytes[j] = __nv_fp4x2_e2m1(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv)).__x;
    memcpy(__builtin_assume_aligned(dst.values + tid * (count / 2), count / 2), bytes,
           sizeof(bytes));
}

template <int Lanes, bool MX, bool Activate>
inline Nvfp4 launch(const BF *x, uint8_t *dest, int rows, int width) {
    auto out = fp4_layout(dest, rows, width);
    int blocks = rows * (width / 16);
    pack<Lanes, MX, Activate><<<(blocks * Lanes + 127) / 128, 128>>>(x, out, width, blocks);
    return out;
}
} // namespace packing
