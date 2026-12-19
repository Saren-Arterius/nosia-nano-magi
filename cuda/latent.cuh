#pragma once
#include "ops.cuh"
#include <cassert>

namespace latent_norm {
constexpr int width = 768;

// Each lane owns Count adjacent features in each of the three 256-wide
// stripes. Preserve the ten router FMAs, BF16 rounding and original sum tree.
template <int Count, bool Trace, class T>
__global__ void fused(const T *__restrict__ bank, const Route *__restrict__ route,
                      const BF *__restrict__ weight, T *__restrict__ dst, float *combined) {
    constexpr int lanes = 32 / Count;
    int start = blockIdx.x * width;
    int t = threadIdx.x, first = t * Count;
    float x[3][Count] = {}, squares[Count] = {};
#pragma unroll
    for (int j = 0; j < 10; j++) {
        const T *row = bank + 10 * start + width * j;
        float factor = route[blockIdx.x].weight[j];
#pragma unroll
        for (int k = 0; k < 3; k++) {
            alignas(sizeof(T) * Count) T values[Count];
            memcpy(values, __builtin_assume_aligned(row + first + k * 256, sizeof(values)),
                   sizeof(values));
#pragma unroll
            for (int c = 0; c < Count; ++c)
                x[k][c] = fmaf(factor, float(values[c]), x[k][c]);
        }
    }
#pragma unroll
    for (int c = 0; c < Count; ++c) {
#pragma unroll
        for (int k = 0; k < 3; k++) {
            float v = x[k][c] = bf(x[k][c]);
            if constexpr (Trace)
                combined[start + first + k * 256 + c] = v;
            squares[c] = fmaf(v, v, squares[c]);
        }
#pragma unroll
        for (int d = lanes / 2; d; d >>= 1)
            squares[c] += __shfl_xor_sync(0xffffffff, squares[c], d);
    }
#pragma unroll
    for (int d = Count / 2; d; d >>= 1)
#pragma unroll
        for (int c = 0; c < d; ++c)
            squares[c] += squares[c + d];
    __shared__ float partial[8];
    if (!(t % lanes))
        partial[t / lanes] = squares[0];
    __syncthreads();
    if (t < 32) {
        float sum = warp_sum(t < 8 ? partial[t] : 0.f);
        if (!t)
            partial[0] = sum;
    }
    __syncthreads();
    float inv = rsqrtf(partial[0] / width + 1.e-5f);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        int i = first + 256 * k;
        alignas(sizeof(T) * Count) T result[Count];
#pragma unroll
        for (int c = 0; c < Count; ++c)
            result[c] = T(bf(x[k][c] * inv * float(weight[i + c])));
        memcpy(__builtin_assume_aligned(dst + start + i, sizeof(result)), result, sizeof(result));
    }
}

template <bool Trace, class T>
__global__ void wide(const T *bank, const Route *route, const BF *weight, T *dst, float *combined) {
    int t = threadIdx.x, start = blockIdx.x * width;
    float v = 0;
#pragma unroll
    for (int j = 0; j < 10; ++j)
        v = fmaf(route[blockIdx.x].weight[j], float(bank[10 * start + width * j + t]), v);
    v = bf(v);
    if constexpr (Trace)
        combined[start + t] = v;
    __shared__ float x[width], partial[8];
    x[t] = v;
    __syncthreads();
    if (t < 256) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float a = x[t + 256 * k];
            sum = fmaf(a, a, sum);
        }
        sum = warp_sum(sum);
        if (!(t % 32))
            partial[t / 32] = sum;
    }
    __syncthreads();
    if (t < 32) {
        float sum = warp_sum(t < 8 ? partial[t] : 0.f);
        if (!t)
            partial[0] = sum;
    }
    __syncthreads();
    dst[start + t] = T(bf(v * rsqrtf(partial[0] / width + 1.e-5f) * float(weight[t])));
}

template <bool Trace, class T>
void launch(int mode, int n, const T *bank, const Route *route, const BF *weight, T *dst,
            float *combined) {
    assert(mode > 0 && mode <= 4);
    if (mode == 1)
        fused<1, Trace><<<n, 256>>>(bank, route, weight, dst, combined);
    else if (mode == 2)
        fused<2, Trace><<<n, 128>>>(bank, route, weight, dst, combined);
    else if (mode == 3)
        fused<4, Trace><<<n, 64>>>(bank, route, weight, dst, combined);
    else
        wide<Trace><<<n, 768>>>(bank, route, weight, dst, combined);
}
} // namespace latent_norm
