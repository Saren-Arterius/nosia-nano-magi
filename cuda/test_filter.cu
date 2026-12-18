#include "filter.cuh"
#include <cassert>
#include <cstdio>
#include <numeric>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        auto rc = (expr);                                                                          \
        if (rc) {                                                                                  \
            std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(rc));                       \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

using namespace sampling;
template <bool Last>
__global__ void repeat_draw(const float *logits, const Filters *ws, Candidate *scratch, int *out) {
    int i = blockIdx.y;
    draw<Last>(ws->rows[0].options, i, false, logits, scratch + i * blocks, out + i, ws->cuts);
}

int main() {
    // Three leaders have probabilities 0.5, 0.3 and 0.2. The last row
    // exercises the whole vocabulary, including ties across tile boundaries.
    constexpr int n = SLOTS;
    constexpr size_t bytes = 64 << 20;
    Filters *ws;
    float *scores;
    CHECK(cudaMalloc(&ws, bytes));
    CHECK(cudaMalloc(&scores, n * VOCAB * sizeof(float)));
    std::vector<float> logits(n * VOCAB, -200.f);
    for (int i = 0; i < n - 1; ++i) {
        logits[i * VOCAB + 2] = logf(5);
        logits[i * VOCAB + VOCAB - 1] = logf(3);
        logits[i * VOCAB + 5] = logf(2);
    }
    std::fill_n(logits.data() + (n - 1) * VOCAB, VOCAB, 1.f);
    CHECK(cudaMemcpy(scores, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    FilterRow rows[n];
    auto set = [&](int row, int k, double p, float t = 1.f, bool mask = false) {
        rows[row] = {{123, t, 0, k, p}, mask};
    };
    set(0, 2, 1);
    set(1, VOCAB, 0.81);
    set(2, 2, 0.60); // renormalizing after top-k gives 5/8 > 0.60
    set(3, VOCAB, 0.60);
    set(4, VOCAB, 0.60, 0.5f);
    set(5, 1, 1, 1, true);
    set(6, VOCAB, 1);
    set(7, VOCAB, 0.5);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    CHECK(filter(ws, bytes, scores, n));
    CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    Candidate cuts[n];
    auto replay = [&] {
        CHECK(cudaMemcpy(ws->rows, rows, sizeof(rows), cudaMemcpyHostToDevice));
        CHECK(cudaGraphLaunch(exec, cudaStreamPerThread));
        CHECK(cudaMemcpy(cuts, ws->cuts, sizeof(cuts), cudaMemcpyDeviceToHost));
    };
    replay();
    int expected[] = {VOCAB - 1, 5, 2, VOCAB - 1, 2, VOCAB - 1, VOCAB, VOCAB / 2 - 1};
    for (int i = 0; i < n; ++i)
        assert(cuts[i].id == expected[i]);
    constexpr int draws = 2048;
    Candidate *scratch;
    int *out;
    CHECK(cudaMalloc(&scratch, draws * blocks * sizeof(Candidate)));
    CHECK(cudaMallocManaged(&out, draws * sizeof(int)));
    std::fill_n(out, draws, 2);
    repeat_draw<false><<<dim3(blocks, draws), 256>>>(scores, ws, scratch, out);
    repeat_draw<true><<<dim3(1, draws), 256>>>(scores, ws, scratch, out);
    CHECK(cudaDeviceSynchronize());
    int hits = std::count(out, out + draws, 2);
    assert(hits + std::count(out, out + draws, VOCAB - 1) == draws);
    assert(fabs(double(hits) / draws - 0.625) < 0.04);
    set(0, VOCAB, 0);
    set(1, 2, 1, 0);
    set(7, 2050, 0.5, 1, true);
    replay();
    assert(cuts[0].id == 2 && cuts[1].id == VOCAB && cuts[7].id == 1025);
    set(7, VOCAB, 0.999999999);
    replay();
    assert(cuts[7].id == VOCAB - 1);
    std::vector<float> after(logits.size());
    CHECK(cudaMemcpy(after.data(), scores, after.size() * sizeof(float), cudaMemcpyDeviceToHost));
    assert(after == logits);

    // Compare every lane of a replay with an independent CPU calculation.
    // Many tied scores, non-aligned K, and varying temperatures stress both scans.
    for (int i = 0; i < n * VOCAB; ++i)
        logits[i] = float((uint32_t(i) * 2654435761u) >> 20) / 512.f - 4.f;
    int limits[n] = {7, 40, 1024, 1025, 8191, 120001, VOCAB - 1, VOCAB};
    for (int i = 0; i < n; ++i)
        set(i, limits[i], 0.41 + 0.08 * i, 0.25f * (i + 1), i % 2);
    CHECK(cudaMemcpy(scores, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    replay();
    for (int i = 0; i < n; ++i) {
        auto opt = rows[i].options;
        const float *values = logits.data() + i * VOCAB;
        std::vector<int> ids(VOCAB);
        std::iota(ids.begin(), ids.end(), 0);
        if (rows[i].mask_eos)
            ids.erase(ids.begin() + 2);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return values[a] > values[b]; });
        ids.resize(std::min(ids.size(), size_t(opt.top_k)));
        double mass = 0;
        auto weight = [&](int id) { return std::exp(double(values[id]) / opt.temperature); };
        for (int id : ids)
            mass += weight(id);
        double cumulative = 0;
        int last = -1;
        for (int id : ids) {
            last = id;
            cumulative += weight(id);
            if (cumulative >= opt.top_p * mass)
                break;
        }
        assert(cuts[i].id == last && cuts[i].score == values[last]);
    }
    std::printf("Filters: %.4f vs 0.625; top-k, nucleus, mixed rows, EOS, ties and replay OK\n",
                double(hits) / draws);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaFree(out);
    cudaFree(scratch);
    cudaFree(scores);
    cudaFree(ws);
}
