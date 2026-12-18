#pragma once
#include "sampling.cuh"
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>

namespace sampling {
struct FilterRow {
    Options options;
    bool mask_eos;
};

// Reuse the engine's attention scratch once the target logits are ready.
// The original logits must survive for MTP and exact prefix replays.
struct Filters {
    FilterRow rows[SLOTS];
    Candidate cuts[SLOTS];
    int ids[VOCAB];
    float keys[SLOTS][VOCAB], sorted[SLOTS][VOCAB];
    int ranks[SLOTS][VOCAB];
    double prefix[SLOTS][VOCAB];
};
constexpr int tile = 1024, tiles = VOCAB / tile;
static_assert(tiles == 256);

__global__ void prepare_keys(Filters *ws, const float *logits) {
    int row = blockIdx.y, id = blockIdx.x * blockDim.x + threadIdx.x;
    if (!row)
        ws->ids[id] = id;
    float value = logits[row * VOCAB + id];
    // The draw still checks every original logit for errors.
    if (!isfinite(value) || (id == 2 && ws->rows[row].mask_eos))
        value = -INFINITY;
    ws->keys[row][id] = value == 0.f ? 0.f : value;
}

// Only the first K scores contribute to the nucleus. Accumulate in double
// so that long, low-probability tails survive the prefix sum.
__global__ void tile_mass(Filters *ws) {
    int row = blockIdx.y, first = blockIdx.x * tile;
    auto opt = ws->rows[row].options;
    if (!opt.filtered() || opt.top_p == 0 || opt.top_p == 1 || first >= opt.top_k)
        return;
    using Scan = cub::BlockScan<double, 256>;
    __shared__ typename Scan::TempStorage storage;
    double weights[4];
    int start = first + 4 * threadIdx.x;
    const float *values = ws->sorted[row];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = start + j;
        weights[j] = i < opt.top_k && isfinite(values[i])
                         ? exp((double(values[i]) - values[0]) / opt.temperature)
                         : 0.;
    }
    Scan(storage).InclusiveSum(weights, weights);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        ws->prefix[row][start + j] = weights[j];
}

// Find the first tile reaching the requested mass, then the crossing token
// within it. Keep the token itself, including when its mass exceeds top_p.
__global__ void find_cut(Filters *ws) {
    int row = blockIdx.x, t = threadIdx.x;
    auto opt = ws->rows[row].options;
    if (!opt.filtered()) {
        if (!t)
            ws->cuts[row] = {-INFINITY, VOCAB};
        return;
    }
    int rank = opt.top_p == 0 ? 0 : opt.top_k - 1;
    if (opt.top_p > 0 && opt.top_p < 1) {
        using Scan = cub::BlockScan<double, tiles>;
        __shared__ typename Scan::TempStorage storage;
        __shared__ double totals[tiles];
        const double *prefix = ws->prefix[row];
        double mass = t * tile < opt.top_k ? prefix[(t + 1) * tile - 1] : 0.;
        double total;
        Scan(storage).InclusiveSum(mass, total);
        totals[t] = total;
        __syncthreads();
        if (t)
            return;
        double target = totals[tiles - 1] * opt.top_p;
        int lo = 0, hi = (opt.top_k - 1) / tile;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (totals[mid] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        double before = lo ? totals[lo - 1] : 0.;
        lo *= tile;
        hi = min(lo + tile, opt.top_k) - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (before + prefix[mid] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        rank = lo;
    }
    if (!t)
        ws->cuts[row] = {ws->sorted[row][rank], ws->ranks[row][rank]};
}

inline cudaError_t filter(Filters *ws, size_t bytes, const float *logits, int rows) {
    constexpr size_t offset = (sizeof(Filters) + 255) & ~size_t(255);
    if (bytes <= offset || rows < 1 || rows > SLOTS)
        return cudaErrorInvalidValue;
    auto *temp = reinterpret_cast<char *>(ws) + offset;
    prepare_keys<<<dim3(VOCAB / 256, rows), 256>>>(ws, logits);
    for (int i = 0; i < rows; ++i) {
        size_t available = bytes - offset;
        // Stable sort: ascending vocabulary ID breaks score ties.
        auto rc = cub::DeviceRadixSort::SortPairsDescending(
            temp, available, ws->keys[i], ws->sorted[i], ws->ids, ws->ranks[i], VOCAB,
            0, 32, cudaStreamPerThread);
        if (rc != cudaSuccess)
            return rc;
    }
    tile_mass<<<dim3(tiles, rows), 256>>>(ws);
    find_cut<<<rows, 256>>>(ws);
    return cudaGetLastError();
}
} // namespace sampling
