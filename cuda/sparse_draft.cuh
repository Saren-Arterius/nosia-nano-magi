#pragma once
#include "sampling.cuh"
#include <cmath>

// Host-generated shortlist for one staged verifier pair, in vocabulary order.
// The target still checks every logit and applies its own grammar and filters.
struct SparseDraft {
    uint64_t seed;
    int position;
    float temperature;
    size_t count;
    uint32_t ids[256];
};
static_assert(sizeof(SparseDraft) == 1048 && offsetof(SparseDraft, ids) == 24);

inline bool valid_draft(const SparseDraft &d) {
    if (d.count > 256 || d.position < 0 || !std::isfinite(d.temperature) || d.temperature < 0)
        return false;
    for (auto id : d.ids)
        if (id >= VOCAB)
            return false;
    return true;
}

__global__ void sparse_proposal(const SparseDraft *d, const float *logits, uint32_t *out) {
    int t = threadIdx.x;
    auto id = d->ids[t];
    bool eligible = t < d->count && isfinite(logits[t]);
    float score = eligible ? logits[t] : -INFINITY;
    float peak = reduce<true>(score);
    if (eligible && d->temperature > 0) {
        float noise = sampling::gumbel_at(id, d->position, d->seed);
        score = fmaf(d->temperature, noise, score - peak);
    }
    __shared__ unsigned best;
    if (!t)
        best = VOCAB;
    float high = reduce<true>(score);
    if (eligible && isfinite(high) && score == high)
        atomicMin(&best, id);
    __syncthreads();
    if (!t)
        *out = best == VOCAB ? d->ids[0] : best;
}
