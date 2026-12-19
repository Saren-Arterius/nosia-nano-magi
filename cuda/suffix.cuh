#pragma once
#include "mtp.cuh"

// Experimental replacement for suffix_bonus on long histories. Keep the two
// launches independent of the current position so they can be captured once.
namespace suffix {
constexpr int blocks = 128;
static_assert(7 * CONTEXT <= 1 << 24); // rank is still exact in the float reduction

__global__ void matches(const DraftList *list, const uint32_t *token, const int *draft_position,
                        int *winners) {
    const int pos = *draft_position + 1;
    const uint32_t last = *token;
    const auto *p = list->prefix;
    int best = 0;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < pos; j += blockDim.x * gridDim.x) {
        if (p[j] != last)
            continue;
        int n = 1;
#pragma unroll
        for (; n < 6; ++n)
            if (n > j || p[j - n] != p[pos - n])
                break;
        best = max(best, n * CONTEXT + j);
    }
    int winner = int(reduce<true>(float(best)));
    if (!threadIdx.x)
        winners[blockIdx.x] = winner;
}

__global__ void update(float *scores, DraftList *list, const uint32_t *token,
                       const int *draft_position, const int *winners) {
    // No search block reads prefix[pos]. Install it before looking up the
    // continuation of a match ending at pos-1, including repeated tokens.
    if (!threadIdx.x)
        list->prefix[*draft_position + 1] = *token;
    __syncthreads();
    int best = int(reduce<true>(float(winners[threadIdx.x])));
    if (!best)
        return;
    uint32_t next = list->prefix[best % CONTEXT + 1];
    float bonus = 0.6f * (best / CONTEXT);
    if (next < COMMON) {
        if (!threadIdx.x)
            scores[next] += bonus;
    } else {
        for (int i = threadIdx.x; i < GATHER; i += blockDim.x)
            if (list->ids[i] == next)
                scores[COMMON + i] += bonus;
    }
}

inline void apply(float *scores, DraftList *list, const uint32_t *token, const int *draft_position,
                  int *winners) {
    matches<<<blocks, 256>>>(list, token, draft_position, winners);
    update<<<1, blocks>>>(scores, list, token, draft_position, winners);
}
} // namespace suffix
