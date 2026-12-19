#include "advanced.cuh"
#include <cassert>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>

namespace {
using advanced::Options;
using advanced::Result;
constexpr size_t bytes = 64u << 20;

void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}

void near(float actual, double expected) { assert(std::abs(actual - expected) < 2e-6); }

// Compare against the engine's normal draw with a known, hand-computed cutoff.
struct Reference {
    sampling::Candidate partial[sampling::blocks];
    int token;
};
template <bool Last>
__global__ void reference(Reference *ws, const float *logits, Options opt, sampling::Candidate cut) {
    sampling::draw<Last>({opt.seed, opt.temperature, 0}, opt.position, opt.mask_eos, logits,
                         ws->partial, &ws->token, &cut);
}

// Host latency includes the synchronizing result copy. Alternate which path
// runs first, replaying the same seed and position for each pair.
void benchmark(void *scratch, const float *scores, Options opt, const uint32_t *mask) {
    const char *enabled = std::getenv("NANO_BENCH_TOP_K");
    if (!enabled || std::strcmp(enabled, "1"))
        return;
    constexpr int warmups = 3, repeats = 7;
    using Clock = std::chrono::steady_clock;
    opt.temperature = 0.7f;
    opt.top_p = 0.9;
    for (int k : {8, 40, 64}) {
        opt.top_k = k;
        double us[2][repeats];
        for (int i = 0; i < warmups + repeats; ++i) {
            opt.position = i;
            Result results[2]{};
            for (int j = 0; j < 2; ++j) {
                int partial = (i + j) % 2;
                auto start = Clock::now();
                auto error = advanced::select(scratch, bytes, scores, opt, mask, nullptr,
                                              nullptr, &results[partial], partial);
                std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
                assert(!error);
                if (i >= warmups)
                    us[partial][i - warmups] = elapsed.count();
            }
            assert(results[0].token == results[1].token);
        }
        for (auto &row : us)
            std::sort(row, row + repeats);
        std::printf("Advanced k=%d T=0.7 p=0.9 %s, no logprobs (%d warmups, %d runs): "
                    "min/median/max us full %.1f/%.1f/%.1f partial %.1f/%.1f/%.1f\n",
                    k, mask ? "dense mask" : "unmasked", warmups, repeats,
                    us[0][0], us[0][repeats / 2], us[0][repeats - 1],
                    us[1][0], us[1][repeats / 2], us[1][repeats - 1]);
    }
}
} // namespace

int main() {
    void *scratch;
    float *scores;
    check(cudaMalloc(&scratch, bytes));
    check(cudaMallocManaged(&scores, VOCAB * sizeof(float)));
    std::vector<uint32_t> mask(VOCAB / 32), history(VOCAB);
    std::vector<float> bias(VOCAB);
    auto enable = [&](int id) { mask[id / 32] |= 1u << (id % 32); };
    const Options defaults{0xabcdef0123456789ULL, 0, 0, VOCAB, 1, 0, 1, 0, 0, 0, -1, -1};
    auto opt = defaults;
    Result result{};
    auto run = [&](const uint32_t *allowed = nullptr, const float *offset = nullptr,
                   const uint32_t *counts = nullptr) {
        const char *error = advanced::select(scratch, bytes, scores, opt, allowed, offset, counts,
                                             &result);
        if (error) {
            std::fprintf(stderr, "advanced::select: %s\n", error);
            std::exit(1);
        }
        return result.token;
    };

    // Compare the entire requested prefix, including ranks that only affect
    // the sampling cutoff. Poison the output so the full sort cannot hide a
    // missing write, and check that small K really skips the vocabulary tail.
    auto parity = [&](bool expect_partial, const uint32_t *allowed = nullptr,
                      const float *offset = nullptr, const uint32_t *counts = nullptr) {
        auto &f = static_cast<advanced::detail::Scratch *>(scratch)->filters;
        int n = expect_partial ? std::max(opt.top_k, opt.top_n) : 20;
        auto reset = [&] {
            check(cudaMemset(f.ranks[0], 0xff, sizeof(f.ranks[0])));
            check(cudaMemset(f.sorted[0], 0xff, sizeof(f.sorted[0])));
            check(cudaMemset(f.cuts, 0, sizeof(f.cuts[0])));
        };
        auto ranking = [&](bool compact) {
            std::vector<int> ids(n);
            std::vector<float> values(n);
            sampling::Candidate cut;
            int tail, outside;
            check(cudaMemcpy(ids.data(), f.ranks[0], n * sizeof(int), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(values.data(), f.sorted[0], n * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&cut, f.cuts, sizeof(cut), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&tail, f.ranks[0] + VOCAB - 1, sizeof(tail), cudaMemcpyDeviceToHost));
            assert((tail == -1) == compact);
            check(cudaMemcpy(&outside, f.ranks[0] + sampling::max_partial, sizeof(outside),
                             cudaMemcpyDeviceToHost));
            assert((outside == -1) == compact);
            return std::tuple{ids, values, cut.score, cut.id};
        };
        reset();
        result = {};
        run(allowed, offset, counts);
        auto expected = ranking(false);
        reset();
        Result other{};
        uint64_t ns = UINT64_MAX;
        auto error = advanced::select(scratch, bytes, scores, opt, allowed, offset, counts,
                                      &other, true, &ns);
        assert(!error);
        assert(ns != UINT64_MAX && (ns > 0) == bool(allowed || offset || counts));
        assert(!std::memcmp(&result, &other, sizeof(Result)));
        assert(ranking(expect_partial) == expected);
        return other.token;
    };

    // Both signs of repetition, prompt-only, generated-only, and both flags.
    // The grammar and EOS vetoes take precedence even over a +100 bias.
    std::fill_n(scores, VOCAB, -200.f);
    constexpr int last = VOCAB - 1;
    for (int id : {2, 31, 32, 33, 65536, last})
        enable(id);
    scores[2] = scores[30] = 100;
    bias[2] = bias[30] = 100;
    scores[31] = 6;
    history[31] = history[32] = 0x80000000u;
    bias[31] = -1;
    scores[32] = -1;
    bias[32] = 4;
    scores[33] = 4;
    history[33] = 3;
    scores[65536] = 1.25f;
    scores[last] = 0;
    history[last] = 0x80000001u;
    bias[last] = 4;
    std::vector<float> before(scores, scores + VOCAB);
    opt.repetition = 2;
    opt.frequency = 0.5f;
    opt.presence = 0.25f;
    opt.mask_eos = 1;
    opt.top_n = 20;
    assert(run(mask.data(), bias.data(), history.data()) == last);
    int ids[] = {last, 31, 32, 65536, 33};
    double values[] = {3.25, 2, 2, 1.25, 0.25};
    double sum = 0;
    for (double value : values)
        sum += std::exp(value);
    assert(result.count == 5);
    for (int i = 0; i < result.count; ++i) {
        assert(result.ids[i] == ids[i]);
        near(result.logprobs[i], values[i] - std::log(sum));
    }
    near(result.logprob, result.logprobs[0]);

    // At T=2 min-p retains weights 1, 0.535, 0.535 from the first four.
    // The nucleus then splits the tie, but logprobs still cover all five.
    auto greedy_options = opt;
    opt.temperature = 2;
    opt.top_k = 4;
    opt.min_p = 0.5f;
    opt.top_p = 0.7;
    opt.top_n = 0;
    bool saw_first = false, saw_second = false;
    for (opt.position = 0; opt.position < 16; ++opt.position) {
        int id = run(mask.data(), bias.data(), history.data());
        assert((id == last || id == 31) && result.count == 0);
        near(result.logprob, (id == last ? 3.25 : 2) - std::log(sum));
        saw_first |= id == last;
        saw_second |= id == 31;
    }
    assert(saw_first && saw_second);
    opt.top_n = 20;
    parity(true, mask.data(), bias.data(), history.data());
    assert(result.count == 5);
    opt.top_k = 40;
    opt.top_p = 1;
    opt.min_p = 0;
    parity(true, mask.data());
    parity(true, nullptr, bias.data());
    parity(true, nullptr, nullptr, history.data());
    opt = greedy_options;
    opt.frequency = -1;
    opt.presence = -0.5f;
    opt.top_n = -1;
    assert(run(mask.data(), bias.data(), history.data()) == 33);
    opt.mask_eos = 0;
    assert(run(mask.data(), bias.data(), history.data()) == 2);
    assert(std::equal(before.begin(), before.end(), scores));

    // Preserve an original draw even outside top-N and the sampling cutoff.
    // Logprobs use all three eligible model scores regardless of the filters.
    std::fill_n(scores, VOCAB, -200.f);
    scores[2] = 99;
    scores[17] = logf(5);
    scores[65536] = logf(3);
    scores[last] = logf(2);
    opt = defaults;
    opt.mask_eos = 1;
    opt.original = last;
    opt.temperature = 0.5f;
    opt.top_k = 1;
    opt.top_p = 0;
    opt.min_p = 1;
    opt.top_n = 1;
    assert(run() == last && result.count == 1 && result.ids[0] == 17);
    assert(parity(true) == last);
    near(result.logprob, std::log(0.2));
    near(result.logprobs[0], std::log(0.5));
    opt.top_n = 0;
    assert(run() == last && result.count == 0);
    near(result.logprob, std::log(0.2));

    opt.original = -1;
    opt.top_n = 3;
    assert(run() == 17 && result.count == 3 && result.ids[2] == last);
    near(result.logprob, std::log(0.5));
    near(result.logprobs[2], std::log(0.2));

    auto compare = [&](int greedy, int cutoff) {
        auto *ref = static_cast<Reference *>(scratch);
        sampling::Candidate cut{scores[cutoff], cutoff};
        for (opt.position = 0; opt.position < 16; ++opt.position) {
            check(cudaMemcpy(&ref->token, &greedy, sizeof(int), cudaMemcpyHostToDevice));
            reference<false><<<sampling::blocks, 256>>>(ref, scores, opt, cut);
            reference<true><<<1, 256>>>(ref, scores, opt, cut);
            int expected;
            check(cudaMemcpy(&expected, &ref->token, sizeof(int), cudaMemcpyDeviceToHost));
            assert(run() == expected);
        }
    };
    opt.top_k = VOCAB;
    opt.top_p = 1;
    opt.min_p = 0.3f; // at T=0.5 relative masses are 1, 0.36, 0.16
    compare(17, 65536);
    opt.temperature = 1;
    opt.min_p = 0.5f;
    opt.top_p = 0.6; // renormalizing after min-p gives 5/8 > 0.6
    compare(17, 17);
    opt.min_p = 0;
    opt.top_k = 2;
    compare(17, 17);
    opt.top_k = VOCAB;
    compare(17, 65536);
    opt.top_n = -1;
    opt.top_p = 1;
    compare(17, last);
    opt.top_p = 0;
    compare(17, 17);

    // Ties span several prefix tiles. Check both the crossing rank and
    // the full, untruncated softmax with a large common shift.
    std::fill_n(scores, VOCAB, 1e6f);
    opt = defaults;
    opt.top_n = 20;
    assert(run() == 0 && result.count == 20);
    for (int i = 0; i < 20; ++i) {
        assert(result.ids[i] == i);
        near(result.logprobs[i], -std::log(double(VOCAB)));
    }
    opt.temperature = 1e-10f;
    opt.mask_eos = 1;
    opt.min_p = 1;
    opt.top_k = 2050;
    opt.top_p = 0.5;
    compare(0, 1025);
    near(result.logprob, -std::log(double(VOCAB - 1)));

    // The top 20 all come from one tile despite k=2. The draw uses the
    // truncated distribution but logprobs still include the entire support.
    opt.top_k = 2;
    assert(parity(true) == 0 && result.count == 20);
    near(result.logprob, -std::log(double(VOCAB - 1)));
    opt.temperature = 0;
    assert(parity(true) == 0);

    // Dense quantized scores tie across tiles, including at the boundary.
    for (int i = 0; i < VOCAB; ++i)
        scores[i] = float((uint32_t(i) * 2654435761u) >> 17) / 4096.f - 4.f;
    scores[1023] = scores[1024] = scores[last] = 4.5f;
    opt = defaults;
    opt.temperature = 0.7f;
    opt.top_k = 40;
    opt.top_p = 0.9;
    opt.min_p = 0.4f;
    opt.position = 73;
    const auto replay = opt;
    int token = parity(true);
    opt.seed = 42;
    opt.position = 8;
    opt.top_n = 0;
    opt.top_k = 7;
    opt.temperature = 2;
    parity(true);
    opt.top_n = 20;
    opt.top_k = 64;
    parity(true);
    for (int k : {65, 2050, 0, -1, VOCAB}) {
        opt.top_k = k;
        parity(false);
    }
    opt = replay;
    assert(parity(true) == token);
    benchmark(scratch, scores, defaults, nullptr);
    std::fill(mask.begin(), mask.end(), UINT32_MAX);
    mask[1023 / 32] &= ~(1u << (1023 % 32));
    opt.top_n = 20;
    parity(true, mask.data());
    assert(result.ids[0] == 1024 && result.ids[1] == last);
    benchmark(scratch, scores, defaults, mask.data());

    // Cover all four Philox lanes with the same counter, high IDs, repeated
    // scores and distinct parent peaks. Exercise every compact cutoff.
    opt = replay;
    std::fill(mask.begin(), mask.end(), 0);
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 21; ++i) {
            int id = j * (VOCAB / 4) + (i * 2053 + 17) % (VOCAB / 4);
            enable(id);
            scores[id] = float((i + j) % 5) * 0.125f;
        }
    for (int k = 2; k <= sampling::max_partial; ++k) {
        opt.top_k = k;
        opt.top_p = k % 3 == 0 ? 1 : 0.9;
        opt.min_p = k % 2 ? 0.8f : 0.f;
        opt.seed = 0x7f3090d0a319a173ULL + k;
        opt.position = k * 11;
        parity(true, mask.data());
        // No requested logprobs: draw just the ranked prefix without
        // overwriting the first-pass maxima with a full-vocabulary draw.
        auto *ws = static_cast<advanced::detail::Scratch *>(scratch);
        sampling::Candidate first;
        check(cudaMemcpy(&first, &ws->partial[0], sizeof(first), cudaMemcpyDeviceToHost));
        assert(first.id == 3 * (VOCAB / 4) + 17 && first.score == scores[first.id]);
    }

    // Fail closed on empty masks, invalid originals and broken scores,
    // including errors outside the eligible set. Scratch remains reusable.
    opt = defaults;
    std::fill(mask.begin(), mask.end(), 0);
    auto expect_error = [&] {
        auto full = advanced::select(scratch, bytes, scores, opt, mask.data(), nullptr, nullptr,
                                     &result);
        auto partial = advanced::select(scratch, bytes, scores, opt, mask.data(), nullptr, nullptr,
                                        &result, true);
        assert(full && partial && !std::strcmp(full, partial));
    };
    expect_error();
    enable(2);
    opt.mask_eos = 1;
    opt.temperature = 1;
    opt.top_p = 0.9;
    opt.top_n = 20;
    expect_error();
    opt.top_k = 40;
    expect_error();
    opt.top_n = -1;
    expect_error(); // Empty support must not become a prefix draw.
    opt.top_n = 20;
    enable(last);
    opt.original = 2;
    expect_error();
    opt.original = -1;
    scores[1] = NAN;
    expect_error();
    opt.top_n = -1;
    expect_error(); // A masked invalid score must still abort the compact draw.
    scores[1] = 0;
    scores[2] = INFINITY;
    expect_error();
    opt.top_n = 20;
    expect_error();
    scores[2] = 0;
    bias[last] = NAN;
    assert(advanced::select(scratch, bytes, scores, opt, nullptr, bias.data(), nullptr, &result));
    scores[last] = -FLT_MAX;
    opt.repetition = 2;
    assert(advanced::select(scratch, bytes, scores, opt, nullptr, nullptr, history.data(), &result));
    opt.repetition = 1;
    assert(run(mask.data()) == last && result.count == 1 && result.ids[0] == last);
    near(result.logprob, 0);
    assert(advanced::select(scratch, 32, scores, opt, nullptr, nullptr, nullptr, &result));
    opt.top_n = 21;
    expect_error();
    opt.top_n = -1;
    opt.min_p = NAN;
    expect_error();
    check(cudaFree(scores));
    check(cudaFree(scratch));
    std::puts("Advanced: masks, penalties, logprobs, Philox, filters, partial top-k, uploads, "
              "ties and errors OK");
}
