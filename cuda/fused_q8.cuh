#pragma once
#include "q8.cuh"
#include <cassert>

namespace fused_q8 {
// Read two consecutive groups of 32. Each warp_mx sees one original
// MXFP8 group, then Q8 takes the maximum of both groups together.
template <bool Activate, int Groups>
__global__ void pack(const float *__restrict__ x, int8_t *__restrict__ q,
                     float *__restrict__ scales, int count) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = t / 32 * Groups, lane = t % 32;
    float v[Groups][2];
#pragma unroll
    for (int j = 0; j < Groups; j++) {
        if (first + j >= count)
            break;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float value = x[64 * (first + j) + 32 * half + lane];
            v[j][half] = warp_mx(Activate ? activation<false>(value) : value);
        }
    }
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
        if (first + j >= count)
            break;
        unsigned peak = __float_as_uint(fmaxf(fabsf(v[j][0]), fabsf(v[j][1])));
        float factor = __uint_as_float(__reduce_max_sync(0xffffffff, peak)) / 127.f;
        if (!lane)
            scales[first + j] = factor;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int rounded = factor == 0.f ? 0 : __float2int_rn(v[j][half] / factor);
            q[(first + j) * 64 + half * 32 + lane] = max(-127, min(127, rounded));
        }
    }
}

template <bool Activate>
inline void launch(int mode, const float *x, int8_t *q, float *scales, int n) {
    assert(mode >= 1 && mode <= 5 && n > 0 && n % 64 == 0);
    int groups = n / 64;
    int warps = 1 << ((mode - 1) % 3);
    if (mode <= 3)
        pack<Activate, 1><<<(groups + warps - 1) / warps, warps * 32, 0, cudaStreamPerThread>>>(
            x, q, scales, groups);
    else
        pack<Activate, 2>
            <<<(groups + 2 * warps - 1) / (2 * warps), warps * 32, 0, cudaStreamPerThread>>>(
                x, q, scales, groups);
}
} // namespace fused_q8
