#pragma once
#include "filter.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cub/block/block_reduce.cuh>

namespace advanced {
struct Options {
    uint64_t seed;
    int position;
    float temperature;
    int top_k;
    double top_p;
    float min_p, repetition, frequency, presence;
    int mask_eos, top_n, original;
};
struct Result {
    int token;
    float logprob;
    int count;
    int ids[20];
    float logprobs[20];
};

namespace detail {
using sampling::Candidate;
using sampling::blocks;

// Row zero retains all adjusted scores in vocabulary order for the draw and
// logprob normalizer. Partial selection borrows row one's keys for group maxima.
struct Scratch {
    sampling::Filters filters;
    uint32_t mask[VOCAB / 32], history[VOCAB];
    float bias[VOCAB];
    Candidate partial[blocks];
    double mass[blocks];
    float peak;
    Result result;
};
constexpr size_t offset = (sizeof(Scratch) + 255) & ~size_t(255);
static_assert(offset < (64u << 20));
constexpr int invalid = -1, empty = -2, excluded = -3;

struct Best {
    __device__ Candidate operator()(Candidate a, Candidate b) const {
        return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
    }
};
__device__ inline Candidate winner(Candidate item) {
    using Reduce = cub::BlockReduce<Candidate, 256>;
    __shared__ typename Reduce::TempStorage storage;
    return Reduce(storage).Reduce(item, Best{});
}
__device__ inline double sum(double value) {
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ typename Reduce::TempStorage storage;
    return Reduce(storage).Sum(value);
}

__global__ void adjust(Scratch *ws, const float *logits, Options opt, const uint32_t *mask,
                       const float *bias, const uint32_t *history, bool rank) {
    Candidate best{-INFINITY, VOCAB};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int id = blockIdx.x * 256 + threadIdx.x + j * blocks * 256;
        uint32_t seen = history ? history[id] : 0;
        uint32_t count = seen & 0x7fffffffu;
        float value = logits[id];
        if (seen)
            value = value < 0 ? value * opt.repetition : value / opt.repetition;
        if (count) {
            value -= opt.frequency * count;
            value -= opt.presence;
        }
        float shift = bias ? bias[id] : 0;
        value += shift;
        // Check before masking: even a disallowed token can reveal a broken row.
        if (!isfinite(value) || fabsf(shift) > 100) {
            best = {INFINITY, invalid};
            value = -INFINITY;
        } else if ((opt.mask_eos && id == 2) || (mask && !(mask[id / 32] & (1u << (id % 32))))) {
            value = -INFINITY;
        } else {
            best = Best{}(best, {value, id});
        }
        ws->filters.keys[0][id] = value == 0 ? 0.f : value;
        if (rank)
            ws->filters.ids[id] = id;
    }
    best = winner(best);
    if (!threadIdx.x)
        ws->partial[blockIdx.x] = best;
}

__global__ void prepare(Scratch *ws, Options opt, bool filtered) {
    Candidate best = winner(ws->partial[threadIdx.x]);
    if (threadIdx.x)
        return;
    auto &f = ws->filters;
    auto &r = ws->result;
    ws->peak = best.score;
    r.token = best.id == VOCAB ? empty : best.id;
    r.logprob = 0;
    r.count = 0;
    if (r.token >= 0 && opt.original >= 0)
        r.token = isfinite(f.keys[0][opt.original]) ? opt.original : excluded;
    if (!filtered)
        return;

    // Both min-p and top-k keep a prefix. Pass its length to the existing
    // nucleus scan so its denominator excludes everything outside that prefix.
    int k = opt.top_k;
    if (opt.min_p > 0 && isfinite(best.score)) {
        double delta = log(double(opt.min_p)) * opt.temperature;
        int lo = 1;
        while (lo < k) {
            int mid = (lo + k) / 2;
            if (double(f.sorted[0][mid]) - best.score >= delta)
                lo = mid + 1;
            else
                k = mid;
        }
    }
    f.rows[0] = {{opt.seed, opt.temperature, 0, k, opt.top_p}, false};
}

// adjust already checked every score. With no logprobs, only the ranked
// candidates can affect the draw. Recover each original Philox counter and
// component from its vocabulary ID, independent of the candidate's rank.
__global__ void draw_prefix(Scratch *ws, Options opt) {
    if (!isfinite(ws->peak))
        return;
    constexpr int stride = blocks * 256;
    int rank = threadIdx.x;
    Candidate best{-INFINITY, VOCAB};
    if (rank < opt.top_k) {
        int id = ws->filters.ranks[0][rank];
        float value = ws->filters.sorted[0][rank];
        auto cut = ws->filters.cuts[0];
        if (isfinite(value) && (value > cut.score || (value == cut.score && id <= cut.id))) {
            uint4 counter = make_uint4(id % stride, opt.position, 0, 0);
            uint2 key = make_uint2(uint32_t(opt.seed), uint32_t(opt.seed >> 32));
            uint4 r = curand_Philox4x32_10(counter, key);
            int lane = id / stride;
            unsigned bits = lane < 2 ? (lane == 0 ? r.x : r.y) : (lane == 2 ? r.z : r.w);
            float score = fmaf(opt.temperature, sampling::gumbel(bits), value - ws->peak);
            best = isfinite(score) ? Candidate{score, id} : Candidate{INFINITY, invalid};
        }
    }
    best = winner(best);
    if (!rank)
        ws->result.token = best.id == VOCAB ? empty : best.id;
}

// Match sampling::draw's counter and lane mapping. Hard exclusions here use
// -infinity, which the normal draw would treat as an input error.
__global__ void evaluate(Scratch *ws, Options opt, bool draw, bool filtered) {
    if (!isfinite(ws->peak))
        return;
    int group = blockIdx.x * 256 + threadIdx.x;
    uint4 random{};
    if (draw) {
        uint4 counter = make_uint4(group, opt.position, 0, 0);
        uint2 key = make_uint2(uint32_t(opt.seed), uint32_t(opt.seed >> 32));
        random = curand_Philox4x32_10(counter, key);
    }
    uint32_t bits[] = {random.x, random.y, random.z, random.w};
    Candidate cut = filtered ? ws->filters.cuts[0] : Candidate{-INFINITY, VOCAB};
    Candidate best{-INFINITY, VOCAB};
    double mass = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int id = group + j * blocks * 256;
        float value = ws->filters.keys[0][id];
        if (!isfinite(value))
            continue;
        if (opt.top_n >= 0)
            mass += exp(double(value) - ws->peak);
        if (draw && (value > cut.score || (value == cut.score && id <= cut.id))) {
            float score = fmaf(opt.temperature, sampling::gumbel(bits[j]), value - ws->peak);
            best = isfinite(score) ? Best{}(best, {score, id}) : Candidate{INFINITY, invalid};
        }
    }
    if (opt.top_n >= 0) {
        mass = sum(mass);
        if (!threadIdx.x)
            ws->mass[blockIdx.x] = mass;
    }
    if (draw) {
        best = winner(best);
        if (!threadIdx.x)
            ws->partial[blockIdx.x] = best;
    }
}

__global__ void finish(Scratch *ws, Options opt, bool draw) {
    if (!isfinite(ws->peak))
        return;
    int t = threadIdx.x;
    double mass = opt.top_n >= 0 ? sum(ws->mass[t]) : 0;
    Candidate best = draw ? winner(ws->partial[t]) : Candidate{};
    if (t)
        return;
    auto &r = ws->result;
    if (draw)
        r.token = best.id == VOCAB ? empty : best.id;
    if (r.token < 0 || opt.top_n < 0)
        return;
    double normalizer = log(mass);
    r.logprob = float((double(ws->filters.keys[0][r.token]) - ws->peak) - normalizer);
    if (!isfinite(r.logprob))
        r.token = invalid;
    for (int i = 0; i < opt.top_n; ++i) {
        float value = ws->filters.sorted[0][i];
        if (!isfinite(value))
            break;
        r.ids[i] = ws->filters.ranks[0][i];
        r.logprobs[i] = float((double(value) - ws->peak) - normalizer);
        if (!isfinite(r.logprobs[i]))
            r.token = invalid;
        ++r.count;
    }
}

template <typename T, size_t N>
inline cudaError_t upload(T (&dest)[N], const T *src, uint64_t *upload_ns) {
    if (!src)
        return cudaSuccess;
    using Clock = std::chrono::steady_clock;
    auto start = upload_ns ? Clock::now() : Clock::time_point{};
    auto rc = cudaMemcpy(dest, src, sizeof(dest), cudaMemcpyHostToDevice);
    if (upload_ns) {
        auto elapsed = Clock::now() - start;
        *upload_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    }
    return rc;
}
} // namespace detail

// Only scratch and logits are device pointers. The final copy synchronizes
// the per-thread stream and leaves the original model row intact. upload_ns
// reports host time spent in this call's mask, bias and history copies only.
inline const char *select(void *scratch, size_t bytes, const float *logits, Options opt,
                          const uint32_t *mask, const float *bias, const uint32_t *history,
                          Result *out, bool partial = false, uint64_t *upload_ns = nullptr) {
    if (upload_ns)
        *upload_ns = 0;
    if (!scratch || bytes <= detail::offset || !logits || !out)
        return "invalid advanced sampling buffers";
    if (opt.position < 0 || !std::isfinite(opt.temperature) || opt.temperature < 0 ||
        opt.top_k < -1 || opt.top_k > VOCAB || !(opt.top_p >= 0 && opt.top_p <= 1) ||
        !(opt.min_p >= 0 && opt.min_p <= 1) || !std::isfinite(opt.repetition) ||
        opt.repetition <= 0 || !std::isfinite(opt.frequency) || !std::isfinite(opt.presence) ||
        opt.top_n < -1 || opt.top_n > 20 || opt.original < -1 || opt.original >= VOCAB)
        return "invalid advanced sampling options";
    if (opt.top_k <= 0)
        opt.top_k = VOCAB;
    auto *ws = static_cast<detail::Scratch *>(scratch);
    cudaError_t rc;
    if ((rc = detail::upload(ws->mask, mask, upload_ns)) != cudaSuccess ||
        (rc = detail::upload(ws->bias, bias, upload_ns)) != cudaSuccess ||
        (rc = detail::upload(ws->history, history, upload_ns)) != cudaSuccess)
        return cudaGetErrorString(rc);

    bool draw = opt.original < 0 && opt.temperature > 0 && opt.top_k > 1 && opt.top_p > 0;
    bool filtered = draw && (opt.top_k < VOCAB || opt.top_p < 1 || opt.min_p > 0);
    bool rank = filtered || opt.top_n > 0;
    // Reported alternatives may extend past the sampling cutoff.
    int keep = std::max(opt.top_k, opt.top_n);
    bool compact = partial && rank && keep <= sampling::max_partial;
    detail::adjust<<<sampling::blocks, 256>>>(ws, logits, opt, mask ? ws->mask : nullptr,
                                              bias ? ws->bias : nullptr,
                                              history ? ws->history : nullptr, rank && !compact);
    auto &f = ws->filters;
    if (compact) {
        static_assert(SLOTS >= 2);
        sampling::partial_top_k::maxima<true>
            <<<sampling::partial_top_k::groups, 256>>>(&f, f.keys[0]);
        sampling::partial_top_k::rank<true><<<1, 256>>>(&f, f.keys[0]);
    } else if (rank) {
        size_t available = bytes - detail::offset;
        auto *temp = static_cast<char *>(scratch) + detail::offset;
        rc = cub::DeviceRadixSort::SortPairsDescending(temp, available, f.keys[0], f.sorted[0],
                                                       f.ids, f.ranks[0], VOCAB, 0, 32,
                                                       cudaStreamPerThread);
        if (rc != cudaSuccess)
            return cudaGetErrorString(rc);
    }
    detail::prepare<<<1, 256>>>(ws, opt, filtered);
    if (filtered) {
        if (opt.top_p < 1)
            sampling::tile_mass<<<compact ? 1 : sampling::tiles, 256>>>(&f);
        sampling::find_cut<<<1, 256>>>(&f);
    }
    if (compact && draw && opt.top_n < 0) {
        detail::draw_prefix<<<1, 256>>>(ws, opt);
    } else if (draw || opt.top_n >= 0) {
        detail::evaluate<<<sampling::blocks, 256>>>(ws, opt, draw, filtered);
        detail::finish<<<1, 256>>>(ws, opt, draw);
    }
    if ((rc = cudaGetLastError()) != cudaSuccess)
        return cudaGetErrorString(rc);

    out->count = 0;
    size_t header = opt.top_n < 0 ? sizeof(int) : offsetof(Result, ids);
    rc = cudaMemcpy(out, &ws->result, header, cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess)
        return cudaGetErrorString(rc);
    if (out->token == detail::empty)
        return "no eligible tokens";
    if (out->token == detail::excluded)
        return "original token is masked";
    if (out->token < 0)
        return "non-finite sampling score or invalid logit bias";
    if (out->count) {
        // The two fixed-size arrays form two equal-pitch rows. Copy only their
        // populated prefixes, including when fewer than top_n tokens survived.
        static_assert(sizeof(out->ids) == sizeof(out->logprobs));
        static_assert(offsetof(Result, logprobs) - offsetof(Result, ids) == sizeof(out->ids));
        rc = cudaMemcpy2D(out->ids, sizeof(out->ids), ws->result.ids, sizeof(out->ids),
                          out->count * sizeof(int), 2, cudaMemcpyDeviceToHost);
        if (rc != cudaSuccess)
            return cudaGetErrorString(rc);
    }
    return nullptr;
}
} // namespace advanced
