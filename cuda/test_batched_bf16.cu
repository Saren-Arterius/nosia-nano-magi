#include "ops.cuh"
#include "batched_bf16.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int layers = 8, modes[] = {0, 1, 2, 4, 8};
constexpr int matrix = D * (512 + 768 + 768), results = 512 + 768 + D;

template <typename T> T *allocate(size_t n) {
    T *d;
    assert(!cudaMalloc(&d, n * sizeof(T)));
    return d;
}

__global__ void fill(BF *weights, float *input, int n, int phase) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned bits = (unsigned(i) + phase * 7891u) * 0x9e3779b9u;
    bits ^= bits >> 14;
    float x = float(int(bits % 4095) - 2047) / 257.f;
    weights[i] = BF(x / (1 + (i / 3072) % 31));
    if (i < n)
        input[i] = i % 31 ? bf(x * (1 + i % 3)) : 0.f;
}

// CPU oracle for a few boundary rows of each projection. Accumulate in
// the reference warp's exact order, rounding only the two latent outputs.
float dot(const BF *w, const float *x, int cols, bool full) {
    float acc[32] = {};
    for (int i = 0; i < cols; ++i) {
        int lane = (i / 8) % 32;
        acc[lane] = std::fma(float(w[i]), x[i], acc[lane]);
    }
    for (int d = 16; d; d >>= 1)
        for (int i = 0; i < d; ++i)
            acc[i] += acc[i + d];
    return full ? acc[0] : float(BF(acc[0]));
}

struct Test {
    BF *weights = allocate<BF>(layers * matrix);
    float *inputs = allocate<float>(layers * 8 * (D + 768));
    float *outputs = allocate<float>(layers * 8 * results);
    cudaGraphExec_t graphs[5]{};
    int checked = 0;

    template <int Batch> void run(int mode) {
        for (int i = 0; i < layers; ++i) {
            const BF *router = weights + i * matrix, *down = router + 512 * D;
            const BF *up = down + 768 * D;
            const float *shortcut = inputs + i * Batch * (D + 768);
            const float *latent = shortcut + Batch * D;
            float *score = outputs + i * Batch * results, *z = score + Batch * 512;
            float *extra = z + Batch * 768;
            if (!mode) {
                matvec<true><<<dim3(64, Batch), 256>>>(router, shortcut, score, 512, D);
                matvec<<<dim3(96, Batch), 256>>>(down, shortcut, z, 768, D);
                matvec<<<dim3(D / 8, Batch), 256>>>(up, latent, extra, D, 768);
            } else {
                batched_bf16::project<Batch>(mode, router, down, shortcut, score, z);
                batched_bf16::expand<Batch>(mode, up, latent, extra);
            }
        }
    }

    template <int Batch> void capture() {
        for (int k = 0; k < 5; ++k) {
            if (graphs[k])
                assert(!cudaGraphExecDestroy(graphs[k]));
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            run<Batch>(modes[k]);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&graphs[k], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void verify(int n, int phase) {
        int count = n * layers * (D + 768);
        fill<<<layers * matrix / 256, 256>>>(weights, inputs, count, phase);
        assert(!cudaGetLastError());
        std::vector<float> x(count), ref(layers * n * results), got(ref.size());
        std::vector<BF> w(matrix);
        assert(!cudaMemcpy(x.data(), inputs, count * sizeof(float), cudaMemcpyDeviceToHost));
        assert(!cudaMemcpy(w.data(), weights, matrix * sizeof(BF), cudaMemcpyDeviceToHost));
        for (int k = 0; k < 5; ++k) {
            size_t bytes = ref.size() * sizeof(float);
            assert(!cudaMemset(outputs, 81 + k, layers * 8 * results * sizeof(float)));
            assert(!cudaGraphLaunch(graphs[k], cudaStreamPerThread));
            assert(!cudaMemcpy(got.data(), outputs, bytes, cudaMemcpyDeviceToHost));
            if (!k) {
                ref = got;
                for (float value : ref)
                    assert(std::isfinite(value));
                for (int b = 0; b < n; ++b) {
                    for (int j : {0, 1, 511, 512, 1279, 1280, 1281, results - 1}) {
                        int start = j < 512 ? 0 : j < 1280 ? 512 : 1280;
                        int rows = j < 512 ? 512 : j < 1280 ? 768 : D;
                        int width = j < 1280 ? D : 768;
                        int index = start * n + b * rows + (j - start);
                        int offset = start * D + (j - start) * width;
                        const float *src = x.data() + (j < 1280 ? 0 : D * n) + b * width;
                        float value = dot(w.data() + offset, src, width, j < 512);
                        assert(!memcmp(&ref[index], &value, sizeof(value)));
                    }
                }
            } else {
                assert(!memcmp(ref.data(), got.data(), bytes));
                checked += int(got.size());
            }
            if (n < 8) {
                unsigned char last;
                assert(!cudaMemcpy(&last, outputs + got.size(), 1, cudaMemcpyDeviceToHost));
                assert(last == 81 + k);
            }
        }
    }

    void bench(int n) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        constexpr int rounds = 4;
        for (int run = -1; run < 10; ++run) {
            for (int i = 0; i < 5; ++i) {
                int k = (run + 5 + i) % 5;
                assert(!cudaEventRecord(a, cudaStreamPerThread));
                for (int r = 0; r < rounds; ++r)
                    assert(!cudaGraphLaunch(graphs[k], cudaStreamPerThread));
                assert(!cudaEventRecord(b, cudaStreamPerThread));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("batch=%d run=%d tile=%d us=%.4f\n", n, run, modes[k],
                           1000 * ms / (layers * rounds));
            }
        }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }

    template <int N = 1> void test() {
        capture<N>();
        verify(N, 1);
        verify(N, 2);
        if (std::getenv("NANO_BENCH_BF16"))
            bench(N);
        if constexpr (N < 8)
            test<N + 1>();
    }

    ~Test() {
        for (auto graph : graphs)
            assert(!cudaGraphExecDestroy(graph));
        assert(!cudaFree(weights));
        assert(!cudaFree(inputs));
        assert(!cudaFree(outputs));
    }
};
} // namespace

int main() {
    Test t;
    t.test();
    printf("BF16 routing and latent projections: %d values exact; CPU, graph replay, batches 1..8 "
           "OK\n",
           t.checked);
}
