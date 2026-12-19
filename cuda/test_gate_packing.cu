#include "prefill.cuh"
#include "gate_packing.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int width = 1536;
constexpr int sizes[] = {1, 33, 127, 129, 256, 1024, 2048, 4096};
template <class T> T *allocate(size_t n) {
    T *ptr;
    assert(!cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}

__global__ void init(float *mixed, BF *gate, BF *weight, int seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned code = i * 2654435761u + 312123u * seed;
    code ^= code >> 16;
    if (i < width)
        weight[i] = BF((int(code % 511) - 255) / 93.f);
    int exp = int(code % 31) - 16;
    mixed[i] = seed == 0 ? (i % 64 < 32 ? 0.f : -0.f)
                         : ldexpf(float(int(code % 503) - 251), seed == 1 ? -5 : exp);
    gate[i] = BF((int((code >> 9) % 511) - 255) * (seed == 2 ? 0.3f : 0.01f));
}

struct Test {
    float *mixed = allocate<float>(CHUNK * width);
    BF *gate = allocate<BF>(CHUNK * width), *weight = allocate<BF>(width);
    BF *mid = allocate<BF>(CHUNK * width), *debug = allocate<BF>(CHUNK * width);
    uint8_t *ref = allocate<uint8_t>(fp4_bytes(CHUNK, width) + 32);
    uint8_t *dst = allocate<uint8_t>(fp4_bytes(CHUNK, width) + 32);
    cudaGraphExec_t graphs[5]{};
    void capture(int n) {
        for (int mode = 0; mode < 5; ++mode) {
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            if (!mode) {
                prompt_gate<<<n * 24, 64>>>(mixed, gate, weight, mid);
                pack_fp4<4>(mid, ref, n, width);
            } else {
                auto result = gate_packing::launch(mode, n, mixed, gate, weight, dst);
                assert(result.values == dst && result.scales == fp4_layout(dst, n, width).scales);
            }
            assert(!cudaGetLastError());
            cudaGraph_t graph;
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&graphs[mode], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void compare(int n, int seed) {
        init<<<n * 6, 256>>>(mixed, gate, weight, seed);
        assert(!cudaGetLastError());
        int bytes = int(fp4_bytes(n, width));
        std::vector<uint8_t> expected(bytes + 32), actual(bytes + 32);
        std::vector<uint16_t> bf(n * width), got(n * width);
        assert(!cudaMemset(ref, 0x55, bytes + 32));
        assert(!cudaGraphLaunch(graphs[0], cudaStreamPerThread));
        assert(!cudaMemcpy(expected.data(), ref, bytes + 32, cudaMemcpyDeviceToHost));
        assert(!cudaMemcpy(bf.data(), mid, bf.size() * 2, cudaMemcpyDeviceToHost));
        for (int mode = 1; mode < 5; ++mode) {
            assert(!cudaMemset(debug, 0xff, got.size() * 2));
            assert(!cudaMemset(dst, 0xaa, bytes + 32));
            gate_packing::launch<true>(mode, n, mixed, gate, weight, dst, debug);
            assert(!cudaGetLastError());
            assert(!cudaMemcpy(got.data(), debug, got.size() * 2, cudaMemcpyDeviceToHost));
            if (bf != got) {
                auto at = std::mismatch(bf.begin(), bf.end(), got.begin()).first - bf.begin();
                fprintf(stderr, "BF16: n=%d seed=%d mode=%d at=%td %04x vs %04x\n", n, seed, mode,
                        at, bf[at], got[at]);
                std::abort();
            }
            assert(!cudaMemset(dst, 0xaa, bytes + 32));
            assert(!cudaGraphLaunch(graphs[mode], cudaStreamPerThread));
            assert(!cudaMemcpy(actual.data(), dst, bytes + 32, cudaMemcpyDeviceToHost));
            int offset = (n + 127) / 128 * 128 * (width / 2);
            for (int i = 0; i < bytes + 32; ++i) {
                bool live = i < n * (width / 2);
                if (i >= offset && i < bytes) {
                    int p = i - offset;
                    int row = p / 512 / 24 * 128 + (p / 16) % 32 + ((p / 4) % 4) * 32;
                    live = row < n;
                }
                if (live ? actual[i] != expected[i] : actual[i] != 0xaa || expected[i] != 0x55) {
                    fprintf(stderr, "NVFP4: n=%d seed=%d mode=%d byte=%d %02x vs %02x\n", n, seed,
                            mode, i, expected[i], actual[i]);
                    std::abort();
                }
            }
        }
    }

    void measure(int n) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        constexpr int rounds = 12;
        for (int run = -1; run < 10; ++run)
            for (int j = 0; j < 5; ++j) {
                int mode = (run + j + 5) % 5;
                assert(!cudaEventRecord(a, cudaStreamPerThread));
                for (int r = 0; r < rounds; ++r)
                    assert(!cudaGraphLaunch(graphs[mode], cudaStreamPerThread));
                assert(!cudaEventRecord(b, cudaStreamPerThread));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("rows=%d run=%d mode=%d us=%.4f\n", n, run, mode, ms * 1000 / rounds);
            }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }
    ~Test() {
        assert(!cudaFree(mixed));
        for (auto *p : {gate, weight, mid, debug})
            assert(!cudaFree(p));
        assert(!cudaFree(ref));
        assert(!cudaFree(dst));
    }
};
} // namespace

int main() {
    Test t;
    int count = 0;
    bool timed = std::getenv("NANO_BENCH_GATE");
    for (int n : sizes) {
        if (!timed && n > 129)
            break;
        t.capture(n);
        for (int seed = 0; seed < 3; ++seed)
            t.compare(n, seed);
        if (n >= 256)
            t.measure(n);
        for (auto g : t.graphs)
            assert(!cudaGraphExecDestroy(g));
        ++count;
    }
    printf("Mixer gate: %d shapes, 3 inputs, 4 fused modes, BF16 and NVFP4 exact\n", count);
}
