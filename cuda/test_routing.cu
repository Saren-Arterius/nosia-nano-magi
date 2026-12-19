#include "ops.cuh"
#include "routing.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
template <typename T> T *allocate(size_t n) {
    T *d;
    assert(!cudaMalloc(&d, n * sizeof(T)));
    return d;
}

constexpr int sizes[] = {0, 32, 128, 512};
struct Test {
    static constexpr int rows = 4096;
    float *scores = allocate<float>(rows * 512), *bias = allocate<float>(512);
    Route *out = allocate<Route>(rows);
    int *error = allocate<int>(rows);
    cudaGraphExec_t graphs[4]{};
    int n = 0;
    bool separate = false;
    size_t comparisons = 0;

    void capture(int batch, bool per_row) {
        n = batch;
        separate = per_row;
        for (int k = 0; k < 4; ++k) {
            if (graphs[k])
                assert(!cudaGraphExecDestroy(graphs[k]));
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            if (!k)
                top10<<<n, 512>>>(scores, bias, out, error, separate);
            else
                routing::launch(sizes[k], n, scores, bias, out, error, separate);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&graphs[k], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void inputs(int shape) {
        std::vector<float> logits(n * 512), offsets(512);
        for (int i = 0; i < n * 512; ++i) {
            uint32_t bits = (unsigned(i) + 381u) * 0x9e3779b9u;
            bits ^= bits >> 14;
            logits[i] = bf_host((int(bits % 4096) - 2048) / 200.f);
            if (shape == 1)
                logits[i] = 0;
            if (shape == 2)
                logits[i] = i % 4 == 0 ? 1.f : -10.f;
            if (shape == 3)
                logits[i] = -1000;
            if (shape == 4 && (i / 512) % 4 == 0 && i % 512 == 511)
                logits[i] = NAN;
            if (shape == 5 && (i / 512) % 3 == 0 && i % 512 == 7)
                logits[i] = -INFINITY;
            if (shape == 7)
                logits[i] = i % 2 ? -1000 : 0;
            if (shape == 8)
                logits[i] = i % 32 == 31 ? 0 : -20;
        }
        for (int j = 0; j < 512; ++j) {
            if (shape == 0 || shape == 3)
                offsets[j] = float((j * 73) % 97 - 50) / 64;
            if (shape == 6 && j == 256)
                offsets[j] = INFINITY;
            if (shape == 7)
                offsets[j] = j % 2 ? -0.f : -0.5f;
        }
        assert(!cudaMemcpy(scores, logits.data(), logits.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
        assert(!cudaMemcpy(bias, offsets.data(), offsets.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
    }

    static float bf_host(float value) { return float(BF(value)); }

    void compare(int shape) {
        inputs(shape);
        std::vector<Route> ref(n), got(n);
        std::vector<int> flags(n), actual(n);
        for (int k = 0; k < 4; ++k) {
            assert(!cudaMemset(error, 0, n * sizeof(int)));
            if (shape == 8) // a prior routing failure must be sticky
                assert(!cudaMemset(error, 1, sizeof(int)));
            assert(!cudaMemset(out, 70 + k, n * sizeof(Route)));
            assert(!cudaGraphLaunch(graphs[k], cudaStreamPerThread));
            assert(!cudaMemcpy(got.data(), out, n * sizeof(Route), cudaMemcpyDeviceToHost));
            assert(!cudaMemcpy(actual.data(), error, n * sizeof(int), cudaMemcpyDeviceToHost));
            if (!k) {
                ref = got;
                flags = actual;
                for (int row = 0; row < n; ++row) {
                    for (int i = 0; i < 10; ++i) {
                        assert(ref[row].id[i] >= 0 && ref[row].id[i] < 512);
                        if (shape == 1 || shape == 7)
                            assert(ref[row].id[i] == i);
                        if (shape == 8)
                            assert(ref[row].id[i] == 31 + 32 * i);
                    }
                    bool failed = shape == 3 || (shape == 4 && row % 4 == 0) ||
                                  (shape == 5 && row % 3 == 0) || shape == 6 ||
                                  (shape == 8 && row == 0);
                    assert(bool(flags[row]) == (failed && (separate || !row)));
                }
            } else {
                assert(actual == flags);
                assert(!memcmp(ref.data(), got.data(), n * sizeof(Route)));
                comparisons += n;
            }
        }
    }

    void bench() {
        inputs(0);
        assert(!cudaMemset(error, 0, n * sizeof(int)));
        int rounds = n > 8 ? 24 : 256;
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        for (int run = -1; run < 12; ++run)
            for (int i = 0; i < 4; ++i) {
                int k = (run + 4 + i) % 4;
                assert(!cudaEventRecord(a, cudaStreamPerThread));
                for (int r = 0; r < rounds; ++r)
                    assert(!cudaGraphLaunch(graphs[k], cudaStreamPerThread));
                assert(!cudaEventRecord(b, cudaStreamPerThread));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("rows=%d run=%d threads=%d us=%.4f\n", n, run, sizes[k],
                           ms * 1000 / rounds);
            }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }

    ~Test() {
        for (auto graph : graphs)
            assert(!cudaGraphExecDestroy(graph));
        assert(!cudaFree(scores));
        assert(!cudaFree(bias));
        assert(!cudaFree(out));
        assert(!cudaFree(error));
    }
};
} // namespace

int main() {
    Test t;
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 2048, 4096}) {
        t.capture(n, n > 1 && n <= 8);
        for (int shape = 0; shape < (n <= 8 ? 9 : 2); ++shape)
            t.compare(shape);
        if (n > 8)
            t.compare(4);
        if (std::getenv("NANO_BENCH_ROUTING"))
            t.bench();
    }
    printf("Routing: %zu rows exact; top ten IDs, FP32 weights, ties and sticky errors OK\n",
           t.comparisons);
}
