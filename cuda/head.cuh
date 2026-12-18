#pragma once
#include "ops.cuh"

namespace head {
// Interleave vocabulary IDs so neighbours and frequent tokens usually fall
// into different buckets. Save a runner-up for each collision, including EOS.
constexpr int buckets = 2048, count = 2 * buckets;
static_assert(VOCAB % buckets == 0);

__global__ void select(const float *scores, int *ids, int *invalid) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    scores += blockIdx.y * VOCAB;
    ids += blockIdx.y * count;
    int first = b, second = b + buckets;
    float hi = -INFINITY, next = -INFINITY;
    bool bad = false;
#pragma unroll 8
    for (int i = b; i < VOCAB; i += buckets) {
        float score = scores[i];
        bad |= !isfinite(score);
        bool better = score > hi;
        if (score > next) {
            second = better ? first : i;
            next = better ? hi : score;
        }
        if (better) {
            first = i;
            hi = score;
        }
    }
    if (bad) {
        atomicExch(invalid + blockIdx.y, 1);
        first = b;
        second = b + buckets;
    }
    ids[b] = first;
    ids[b + buckets] = second;
}

// Use exactly the same per-lane products and warp summation as matvec<true>.
// Keep the approximate logits elsewhere for the MTP candidate buckets only.
__global__ void rescore(const BF *w, const float *hidden, float *scores, const int *ids) {
    int index = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int id = ids[blockIdx.y * count + index];
    w += id * D;
    hidden += blockIdx.y * D;
    float acc = 0;
#pragma unroll 2
    for (int i = lane * 8; i < D; i += 256) {
        alignas(16) BF p[8];
        alignas(16) float in[8];
        memcpy(p, __builtin_assume_aligned(w + i, 16), sizeof(p));
        memcpy(in, __builtin_assume_aligned(hidden + i, 16), sizeof(in));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc = fmaf(float(p[j]), in[j], acc);
    }
    acc = warp_sum(acc);
    if (!lane)
        scores[blockIdx.y * VOCAB + id] = acc;
}

__global__ void choose(const float *scores, const int *ids, const int *invalid, int *result,
                       const int *start, const int *allow, const Lane *lanes) {
    int row = blockIdx.x;
    bool mask = lanes ? lanes[row].position < lanes[row].allow_eos : start && *start + row < *allow;
    float best = -INFINITY;
    int token = VOCAB;
#pragma unroll
    for (int j = threadIdx.x; j < count; j += 256) {
        int id = ids[row * count + j];
        float v = scores[row * VOCAB + id];
        if (!isfinite(v)) {
            token = -1;
            best = INFINITY;
        } else if (!(mask && id == 2) && (v > best || (v == best && id < token))) {
            best = v;
            token = id;
        }
    }
    __shared__ int winner;
    if (!threadIdx.x)
        winner = VOCAB;
    float high = reduce<true>(best);
    if (best == high)
        atomicMin(&winner, token);
    __syncthreads();
    if (!threadIdx.x)
        result[row] = invalid[row] ? -2 : winner;
}
} // namespace head
