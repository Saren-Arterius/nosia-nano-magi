// Real projection dimensions. Compare every W1 packed byte (including scales)
// and every W2 BF16 value for all ten routed experts.
#include "prefill.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>

#ifdef NDEBUG
#error "compile this test with assertions enabled"
#endif

namespace {
template <class T> T *allocate(size_t count) {
    T *p;
    assert(!cudaMalloc(&p, count * sizeof(T)));
    return p;
}

__global__ void init(uint8_t *weights, uint8_t *scales, int count, uint8_t *input, Route *routes,
                     int n, int experts) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        unsigned value = (i * 19778339u) ^ (i + 93221u);
        value ^= value >> 13;
        weights[i] = value;
        if (i < count / 16)
            scales[i] = 118 + value % 9;
        if (i < n * expert_pitch(768))
            input[i] = i % expert_pitch(768) < 384 ? value : 119 + value % 8;
        if (i < n * 10)
            routes[i / 10].id[i % 10] = (i % 10 * 11 + i / 10 * 13 + i / 170) % experts;
    }
}

__global__ void mismatch(const unsigned *a, const unsigned *b, int size, int *bad,
                         const Groups *order, int assignments) {
    constexpr int words = expert_pitch(4096) / 4;
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        int ref = i;
        if (order && i < assignments * words) {
            int slot = order->slots[i / words];
            assert(slot >= 0 && slot < assignments);
            ref = slot * words + i % words;
        }
        if (a[ref] != b[i])
            atomicExch(bad, 1);
    }
}

struct Test {
    size_t bytes;
    uint8_t *w, *s;
    uint8_t *x = allocate<uint8_t>(CHUNK * expert_pitch(768));
    Route *routes = allocate<Route>(CHUNK);
    Groups *groups = allocate<Groups>(1);
    static constexpr int up = 10 * expert_pitch(4096);
    static constexpr int down = 10 * 768 * sizeof(BF);
    static constexpr int span = CHUNK * (up + down);
    uint8_t *ref = allocate<uint8_t>(span), *dst = allocate<uint8_t>(span);
    int *bad = allocate<int>(1);

    Test(int experts)
        : bytes(size_t(experts) * 4096 * 768 / 2), w(allocate<uint8_t>(2 * bytes)),
          s(allocate<uint8_t>(bytes / 8)) {
        init<<<4096, 256>>>(w, s, int(2 * bytes), x, routes, CHUNK, experts);
        assert(!cudaDeviceSynchronize());
    }
    template <bool Fast, int width, bool Linear = false, bool Vector = false>
    void run(int n, uint8_t *y, int a) {
        int tiles = group_limit(n, width);
        group_routes<width><<<1, 512>>>(routes, groups, n);
        grouped_fp4<false, Fast, width, Linear>
            <<<dim3(a, tiles, 64 / a), 128>>>(w, s, x, groups, y, 4096, 768);
        grouped_fp4<true, Fast, width, Linear, Vector><<<dim3(12, tiles), 128>>>(
            w + bytes, s + bytes / 16, y, groups, reinterpret_cast<BF *>(y + n * up), 768, 4096);
    }

    static constexpr int variants = 10;
    static constexpr int width[variants] = {16, 16, 16, 32, 32, 16, 16, 16, 16, 16};
    static constexpr int grid[variants] = {4, 8, 16, 8, 16, 32, 64, 16, 16, 16};
    static constexpr bool linear(int v) { return v == 7 || v == 9; }
    static constexpr bool vector(int v) { return v == 8 || v == 9; }

    void launch(int n, uint8_t *y, int v) {
        if (v == 0)
            run<false, 16>(n, y, grid[v]);
        else if (linear(v) && vector(v))
            run<true, 16, true, true>(n, y, grid[v]);
        else if (linear(v))
            run<true, 16, true>(n, y, grid[v]);
        else if (vector(v))
            run<true, 16, false, true>(n, y, grid[v]);
        else if (width[v] == 16)
            run<true, 16>(n, y, grid[v]);
        else
            run<true, 32>(n, y, grid[v]);
    }

    void compare(int n) {
        int size = n * (up + down);
        assert(!cudaMemset(ref, 0, size));
        launch(n, ref, 0);
        for (int v = 1; v < variants; v++) {
            assert(!cudaMemset(dst, 255, size));
            launch(n, dst, v);
            assert(!cudaMemset(bad, 0, sizeof(int)));
            mismatch<<<1024, 256>>>(reinterpret_cast<unsigned *>(ref),
                                    reinterpret_cast<unsigned *>(dst), size / 4, bad,
                                    linear(v) ? groups : nullptr, n * 10);
            int differs;
            assert(!cudaMemcpy(&differs, bad, sizeof(int), cudaMemcpyDeviceToHost));
            assert(!differs);
        }
    }

    float time(int n, int v) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        assert(!cudaEventRecord(a, cudaStreamPerThread));
        launch(n, dst, v);
        assert(!cudaEventRecord(b, cudaStreamPerThread));
        assert(!cudaEventSynchronize(b));
        float ms;
        assert(!cudaEventElapsedTime(&ms, a, b));
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
        return ms;
    }

    ~Test() {
        for (auto *p : {x, w, s, dst, ref})
            cudaFree(p);
        cudaFree(routes);
        cudaFree(groups);
        cudaFree(bad);
    }
};
} // namespace

int main() {
    bool bench = std::getenv("NANO_BENCH_GROUPS");
    Test t(bench ? 512 : 32);
    for (int n : {1, 17, 33, 255, 512, 1024, WINDOW, CHUNK}) {
        t.compare(n);
        if (bench && n >= 255)
            for (int i = 0; i < 10; i++)
                for (int j = 0; j < Test::variants; j++) {
                    int v = (i + j) % Test::variants;
                    printf(
                        "rows=%d run=%d variant=%d width=%d grid=%d linear=%d vector=%d ms=%.4f\n",
                        n, i, v, Test::width[v], Test::grid[v], Test::linear(v), Test::vector(v),
                        t.time(n, v));
                }
    }
    puts("MXFP4 prefill: exact W1 bytes, scales and W2 outputs on full and partial tiles");
}
