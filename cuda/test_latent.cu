#include "latent.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
template <typename T> T *allocate(size_t count) {
    T *d;
    assert(!cudaMalloc(&d, count * sizeof(T)));
    return d;
}

template <class T> __global__ void init(T *bank, Route *route, BF *weights, int seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned v = (i + 317u * seed) * 2654435761u;
    v ^= v >> 13;
    float x = float(int(v % 8009) - 4004) / 123.f;
    if (i < 768)
        weights[i] = BF(x / 32);
    if (!(i % 768)) {
        int assignment = i / 768;
        route[assignment / 10].weight[assignment % 10] = seed == 2 ? 0.125f : (v % 127) / 419.f;
    }
    if (!seed)
        x = i & 1 ? 0.f : -0.f;
    if (seed == 2)
        x = (int(i % 256) - 127) * (i / 768 % 2 ? -1.f : 1.f);
    if (seed == 3)
        x = ldexpf(x, (i % 4 == 0 ? -130 : int(i % 91) - 45));
    bank[i] = T(bf(x));
}

template <typename T> struct Test {
    static constexpr bool prefill = std::is_same_v<T, BF>;
    static constexpr int capacity = prefill ? 4096 : 8;
    static constexpr int size = capacity * 768;
    T *bank = allocate<T>(10 * size);
    Route *route = allocate<Route>(capacity);
    BF *weight = allocate<BF>(768);
    T *dst = allocate<T>(size + 32);
    float *latent = allocate<float>(size + 32);
    cudaGraphExec_t graphs[5]{};
    cudaStream_t stream = cudaStreamPerThread;

    template <bool Trace> void launch(int mode, int n) {
        if (!mode) {
            combine<<<dim3(3, n), 256>>>(bank, route, latent);
            norm<768><<<n, 256>>>(latent, nullptr, weight, dst);
        } else
            latent_norm::launch<Trace>(mode, n, bank, route, weight, dst, latent);
    }

    void verify(int n, int seed) {
        init<<<n * 30, 256>>>(bank, route, weight, seed);
        assert(!cudaGetLastError());
        std::vector<unsigned char> original((n * 768 + 32) * sizeof(float)), tmp(original.size());
        std::vector<unsigned char> target((n * 768 + 32) * sizeof(T)), actual(target.size());
        for (int mode = 0; mode < 5; ++mode) {
            assert(!cudaMemset(latent, 0x55, tmp.size()));
            assert(!cudaMemset(dst, 0x55, actual.size()));
            launch<true>(mode, n);
            assert(!cudaGetLastError());
            assert(!cudaMemcpy(tmp.data(), latent, tmp.size(), cudaMemcpyDeviceToHost));
            assert(!cudaMemcpy(actual.data(), dst, actual.size(), cudaMemcpyDeviceToHost));
            if (!mode) {
                original = tmp;
                target = actual;
            }
            assert(tmp == original);
            if (actual != target) {
                auto at = std::mismatch(actual.begin(), actual.end(), target.begin()).first -
                          actual.begin();
                fprintf(stderr, "n=%d seed=%d mode=%d byte=%td got=%02x expected=%02x\n", n, seed,
                        mode, at, actual[at], target[at]);
                std::abort();
            }
            assert(!cudaMemset(dst, 0x55, actual.size()));
            assert(!cudaGraphLaunch(graphs[mode], stream));
            assert(!cudaMemcpy(actual.data(), dst, actual.size(), cudaMemcpyDeviceToHost));
            assert(actual == target);
        }
    }

    void run(int n, bool timed) {
        int iterations = timed ? (prefill ? 8 : 64) : 1;
        for (int mode = 0; mode < 5; ++mode) {
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int j = 0; j < iterations; ++j)
                launch<false>(mode, n);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(stream, &graph));
            assert(!cudaGraphInstantiate(&graphs[mode], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
        for (int seed = 0; seed < 4; ++seed)
            verify(n, seed);
        if (timed) {
            cudaEvent_t a, b;
            assert(!cudaEventCreate(&a));
            assert(!cudaEventCreate(&b));
            init<<<n * 30, 256>>>(bank, route, weight, 1);
            for (int run = -1; run < 10; ++run)
                for (int j = 0; j < 5; ++j) {
                    int mode = (j + run + 5) % 5;
                    assert(!cudaEventRecord(a, stream));
                    assert(!cudaGraphLaunch(graphs[mode], stream));
                    assert(!cudaEventRecord(b, stream));
                    assert(!cudaEventSynchronize(b));
                    float ms;
                    assert(!cudaEventElapsedTime(&ms, a, b));
                    if (run >= 0)
                        printf("rows=%d run=%d mode=%d us=%.5f\n", n, run, mode,
                               ms * 1000 / iterations);
                }
            assert(!cudaEventDestroy(a));
            assert(!cudaEventDestroy(b));
        }
        for (auto g : graphs)
            assert(!cudaGraphExecDestroy(g));
    }

    ~Test() {
        for (void *p : std::vector<void *>{bank, route, weight, dst, latent})
            assert(!cudaFree(p));
    }
};
} // namespace

int main() {
    bool timed = std::getenv("NANO_BENCH_LATENT");
    Test<float> decode;
    Test<BF> prefill;
    for (int n = 1; n <= 8; ++n)
        decode.run(n, timed);
    for (int n : {1, 7, 16, 33, 65, 127, 256, 1024, 2048, 4096})
        if (timed || n < 256)
            prefill.run(n, timed && n >= 256);
    printf("Latent: %d shapes, 4 inputs, 4 fused modes; combination and normalization exact\n",
           timed ? 18 : 14);
}
