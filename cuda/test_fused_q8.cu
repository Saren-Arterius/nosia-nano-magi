#include "fused_q8.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int modes = 6, rounds = 24, capacity = 8 * 12288 * rounds;
constexpr int widths[] = {4096, 12288, 4096, 3072, 6144};
constexpr const char *names[] = {"shared", "dense", "attention", "norm", "fusion"};

template <class T> T *allocate(size_t n) {
    T *d;
    assert(!cudaMalloc(&d, n * sizeof(T)));
    return d;
}

__global__ void fill(float *x, int n, int seed) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned v = unsigned(i + 319 * seed) * 0x9e3779b9u;
        v ^= v >> 15;
        float varied = float(int(v % 8191) - 4095) / 256.f;
        // Different powers of two on either side of the MX boundary.
        float value = ldexpf(varied, (i / 32 % 7 - 3) * 3);
        if (seed == 1) {
            float scale = ldexpf(1.f, (i / 32 % 15 - 7) * 13);
            value = (i % 32 == 31 ? 448.f : (i % 32 - 16) * 0.125f) * scale;
        }
        if ((i / 64) % 11 == 0)
            value = (i % 2) ? 0.f : -0.f;
        if (seed == 2 && (i / 32) % 3 == 0)
            value = ldexpf(varied, -130);
        x[i] = bf(value);
    }
}

template <class T> std::vector<T> host(T *d, size_t count) {
    std::vector<T> result(count);
    assert(!cudaMemcpy(result.data(), d, count * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}

struct Test {
    float *source = allocate<float>(capacity), *work = allocate<float>(capacity);
    int8_t *q = allocate<int8_t>(capacity + 32);
    float *s = allocate<float>(capacity / 64 + 8);
    cudaGraphExec_t graphs[modes]{};
    int checked = 0;
    cudaStream_t stream = cudaStreamPerThread;

    void capture(int width, int copies, bool activate) {
        for (int mode = 0; mode < modes; mode++) {
            if (graphs[mode])
                assert(!cudaGraphExecDestroy(graphs[mode]));
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < copies; ++r) {
                auto *x = work + r * width;
                auto *dst = q + 16 + r * width;
                auto *xs = s + 4 + r * (width / 64);
                if (mode) {
                    if (activate)
                        fused_q8::launch<true>(mode, x, dst, xs, width);
                    else
                        fused_q8::launch<false>(mode, x, dst, xs, width);
                } else {
                    if (activate)
                        relu2<false><<<width / 256, 256>>>(x);
                    dynamic_mx<<<width / 128, 128>>>(x);
                    quant_q8(x, dst, xs, width, stream);
                }
            }
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(stream, &graph));
            assert(!cudaGraphInstantiate(&graphs[mode], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void launch(int mode, int n) {
        assert(!cudaMemcpyAsync(work, source, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        assert(!cudaGraphLaunch(graphs[mode], stream));
    }

    void verify(int n, int seed) {
        fill<<<1024, 256>>>(source, n, seed);
        assert(!cudaGetLastError());
        std::vector<float> factors;
        std::vector<int8_t> bytes;
        auto original = host(source, n);
        for (int mode = 0; mode < modes; ++mode) {
            int sentinel = mode ? 0xab : 0xfe;
            assert(!cudaMemset(q, sentinel, n + 32));
            assert(!cudaMemset(s, sentinel, (n / 64 + 8) * sizeof(float)));
            launch(mode, n);
            auto got = host(q, n + 32);
            auto scale = host(s, n / 64 + 8);
            auto *raw = reinterpret_cast<unsigned char *>(scale.data());
            for (int i = 0; i < 16; ++i) {
                assert(uint8_t(got[i]) == sentinel && uint8_t(got[n + 16 + i]) == sentinel);
                assert(raw[i] == sentinel && raw[16 + n / 16 + i] == sentinel);
            }
            if (!mode) {
                for (int i = 4; i < 4 + n / 64; ++i)
                    assert(std::isfinite(scale[i]) && scale[i] >= 0);
                bytes = got;
                factors = scale;
            } else {
                assert(!memcmp(original.data(), host(work, n).data(), n * sizeof(float)));
                if (memcmp(bytes.data() + 16, got.data() + 16, n) ||
                    memcmp(factors.data() + 4, scale.data() + 4, n / 64 * sizeof(float))) {
                    fprintf(stderr, "mismatch seed=%d n=%d mode=%d\n", seed, n, mode);
                    std::abort();
                }
                checked += n;
            }
        }
    }

    void time(int batch, int kind, int n) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        for (int run = -1; run < 2 * modes; run++)
            for (int j = 0; j < modes; j++) {
                int mode = (j + run + modes) % modes;
                // Every launch has a fresh copy. Exclude the reset from timing.
                assert(!cudaMemcpyAsync(work, source, n * sizeof(float), cudaMemcpyDeviceToDevice,
                                        stream));
                assert(!cudaEventRecord(a, stream));
                assert(!cudaGraphLaunch(graphs[mode], stream));
                assert(!cudaEventRecord(b, stream));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("batch=%d case=%s run=%d mode=%d us=%.5f\n", batch, names[kind], run,
                           mode, 1000 * ms / rounds);
            }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }
    ~Test() {
        for (auto g : graphs)
            assert(!cudaGraphExecDestroy(g));
        assert(!cudaFree(source));
        assert(!cudaFree(work));
        assert(!cudaFree(q));
        assert(!cudaFree(s));
    }
};
} // namespace

int main() {
    Test t;
    bool timed = std::getenv("NANO_BENCH_FUSED_Q8");
    int copies = timed ? rounds : 2;
    for (int batch = 1; batch <= 8; ++batch)
        for (int kind = 0; kind < 5; ++kind) {
            int width = batch * widths[kind];
            t.capture(width, copies, kind < 2);
            for (int seed : {1, 2, 3})
                t.verify(width * copies, seed);
            if (timed)
                t.time(batch, kind, width * copies);
        }
    printf("Fused Q8: %d packed bytes and %d FP32 scales exact, graph replay OK\n", t.checked,
           t.checked / 64);
}
