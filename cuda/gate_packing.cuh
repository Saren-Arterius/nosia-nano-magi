#pragma once
#include "fp4.cuh"

namespace gate_packing {
constexpr int mode(int rows) {
    if (rows == 1024)
        return 4;
    return rows == 4096 ? 2 : rows >= 256 ? 3 : 0;
}
// A team handles one 64-value GDP output. Preserve the reference reduction:
// XOR 16, 8, 4, 2, 1 in each half, then add the two halves.
template <int Count, bool Trace>
__global__ void pack(const float *__restrict__ mixed, const BF *__restrict__ gate,
                     const BF *__restrict__ weight, Nvfp4 out, BF *debug) {
    static_assert(Count == 2 || Count == 4);
    constexpr int width = 1536;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int base = tid * Count;
    alignas(Count * 4) float x[Count];
    alignas(Count * 2) BF g[Count], w[Count];
    memcpy(x, __builtin_assume_aligned(mixed + base, Count * 4), sizeof(x));
    memcpy(g, __builtin_assume_aligned(gate + base, Count * 2), sizeof(g));
    memcpy(w, __builtin_assume_aligned(weight + base % width, Count * 2), sizeof(w));
    float squares[Count];
#pragma unroll
    for (int j = 0; j < Count; ++j) {
        float v = float(g[j]);
        x[j] = x[j] * v * sigmoid(v);
        squares[j] = x[j] * x[j];
#pragma unroll
        for (int d = 16 / Count; d; d >>= 1)
            squares[j] += __shfl_xor_sync(0xffffffff, squares[j], d);
    }
#pragma unroll
    for (int d = Count / 2; d; d >>= 1)
#pragma unroll
        for (int j = 0; j < d; ++j)
            squares[j] += squares[j + d];
    float sum = squares[0] + __shfl_xor_sync(0xffffffff, squares[0], 32 / Count);
    float inv = rsqrtf(sum / 64 + 1.e-5f);
    float peak = 0;
#pragma unroll
    for (int j = 0; j < Count; ++j) {
        x[j] = bf(x[j] * inv * float(w[j]));
        if constexpr (Trace)
            debug[base + j] = BF(x[j]);
        peak = fmaxf(peak, fabsf(x[j]));
    }
#pragma unroll
    for (int d = 8 / Count; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    __nv_fp8_e4m3 scale(peak * (4.f / 6));
    if (!(base % 16)) {
        int row = base / width, col = base % width / 16;
        int tile = (row / 128) * (width / 64) + col / 4;
        out.scales[tile * 512 + row % 32 * 16 + row % 128 / 32 * 4 + col % 4] = scale.__x;
    }
    float factor = scale.__x ? 4.f / float(scale) : 0.f;
    alignas(Count / 2) uint8_t bytes[Count / 2];
#pragma unroll
    for (int j = 0; j < Count / 2; ++j)
        bytes[j] = __nv_fp4x2_e2m1(make_float2(x[2 * j] * factor, x[2 * j + 1] * factor)).__x;
    memcpy(__builtin_assume_aligned(out.values + base / 2, Count / 2), bytes, sizeof(bytes));
}

template <bool Trace = false>
inline Nvfp4 launch(int mode, int n, const float *mixed, const BF *gate, const BF *weight,
                    uint8_t *dst, BF *debug = nullptr) {
    auto out = fp4_layout(dst, n, 1536);
    int threads = mode % 2 ? 64 : 128;
    if (mode <= 2)
        pack<2, Trace><<<n * 768 / threads, threads>>>(mixed, gate, weight, out, debug);
    else
        pack<4, Trace><<<n * 384 / threads, threads>>>(mixed, gate, weight, out, debug);
    return out;
}
} // namespace gate_packing
