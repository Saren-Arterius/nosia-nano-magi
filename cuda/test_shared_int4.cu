#include "shared_int4.cuh"
#include "fused_q8.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int H = 4096, elements = H * D;
template <typename T> T *allocate(size_t n) {
    T *d;
    assert(!cudaMalloc(&d, n * sizeof(T)));
    return d;
}

__global__ void init(low::Matrix up, low::Matrix down, float *x, int seed) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < elements / 2;
         i += blockDim.x * gridDim.x) {
        unsigned v = unsigned(i + 8371 * seed) * 0x9e3779b9u;
        v ^= v >> 13;
        up.data[i] = v;
        down.data[i] = v >> 16;
        if (i < elements / 32) {
            up.scales[i] = BF(i % 17 ? float(int(v % 503) - 251) / 300000.f : 0.f);
            down.scales[i] = BF(i % 19 ? float(int(v % 509) - 254) / 300000.f : 0.f);
        }
        if (i < 8 * D)
            x[i] = bf(i % 137 ? float(int(v % 8191) - 4095) / 1024.f : -0.f);
    }
}

struct Test {
    low::Matrix up{allocate<uint8_t>(elements / 2), allocate<BF>(elements / 32)};
    low::Matrix down{allocate<uint8_t>(elements / 2), allocate<BF>(elements / 32)};
    float *x = allocate<float>(8 * D), *out = allocate<float>(8 * (D + H) + 8);
    int8_t *q = allocate<int8_t>(8 * H);
    float *scales = allocate<float>(8 * H / 64);
    int checked = 0;

    template <int Batch> void test() {
        static_assert(low::shared_mode<Batch>(true, 'E', 4, H, D) == (Batch < 3    ? 0
                                                                      : Batch <= 5 ? 3
                                                                                   : 2));
        static_assert(low::shared_mode<Batch>(true, 'E', 5, D, H) == (Batch < 3    ? 0
                                                                      : Batch <= 5 ? 3
                                                                                   : 2));
        static_assert(!low::shared_mode<Batch>(false, 'E', 4, H, D));
        static_assert(!low::shared_mode<Batch>(true, '*', 4, H, D));
        static_assert(!low::shared_mode<Batch>(true, 'M', 5, D, H));
        static_assert(!low::shared_mode<Batch>(true, '-', 4, 12288, D));
        static_assert(!low::shared_mode<Batch>(true, 'E', 14, D, 768));
        static_assert(!low::shared_mode<Batch>(true, 'E', 4, H - 1, D));
        static_assert(!low::shared_mode<Batch>(true, 'E', 4, D, H));
        static_assert(!low::shared_mode<Batch>(true, 'E', 5, H, D));
        auto stream = cudaStreamPerThread;
        cudaGraphExec_t exec[3];
        auto *mid = out + 4;
        auto *result = mid + Batch * H;
        for (int mode = 0; mode < 3; ++mode) {
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            quant_q8(x, q, scales, Batch * D, stream);
            if (mode)
                low::decode<Batch>(true, 'E', 4, up, q, scales, mid, H, D);
            else
                low::gemv<false, Batch>(up, q, scales, mid, H, D);
            if (mode == 2)
                fused_q8::launch<true>(3, mid, q, scales, Batch * H);
            else {
                relu2<false><<<Batch * H / 256, 256>>>(mid);
                dynamic_mx<<<Batch * H / 128, 128>>>(mid);
                quant_q8(mid, q, scales, Batch * H, stream);
            }
            if (mode)
                low::decode<Batch>(true, 'E', 5, down, q, scales, result, D, H);
            else
                low::gemv<false, Batch>(down, q, scales, result, D, H);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(stream, &graph));
            assert(!cudaGraphInstantiate(&exec[mode], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
        constexpr int count = Batch * (D + H);
        for (int seed : {73, 83, 3}) {
            init<<<2048, 256>>>(up, down, x, seed);
            assert(!cudaGetLastError());
            std::vector<float> control, got(count + 8);
            for (int mode = 0; mode < 3; ++mode) {
                unsigned sentinel = mode ? 0xfafafafa : 0xffffffff;
                assert(!cudaMemset(out, mode ? 0xfa : 0xff, (count + 8) * sizeof(float)));
                assert(!cudaGraphLaunch(exec[mode], stream));
                assert(!cudaMemcpy(got.data(), out, (count + 8) * sizeof(float),
                                   cudaMemcpyDeviceToHost));
                for (int i = 0; i < 4; i++) {
                    assert(!memcmp(&sentinel, &got[i], 4));
                    assert(!memcmp(&sentinel, &got[i + count + 4], 4));
                }
                for (int i = 4; i < count + 4; ++i)
                    assert(std::isfinite(got[i]));
                if (mode == 2) {
                    // The fused variant only materializes the quantized intermediate.
                    assert(!memcmp(control.data() + 4 + Batch * H, got.data() + 4 + Batch * H,
                                   Batch * D * sizeof(float)));
                    checked += Batch * D;
                } else if (mode) {
                    assert(!memcmp(control.data() + 4, got.data() + 4, count * sizeof(float)));
                    checked += count;
                } else
                    control = got;
            }
        }
        for (auto g : exec)
            assert(!cudaGraphExecDestroy(g));
        if constexpr (Batch < 8)
            test<Batch + 1>();
    }
    ~Test() {
        for (auto m : {up, down}) {
            assert(!cudaFree(m.data));
            assert(!cudaFree(m.scales));
        }
        assert(!cudaFree(x));
        assert(!cudaFree(out));
        assert(!cudaFree(q));
        assert(!cudaFree(scales));
    }
};
} // namespace

int main() {
    Test t;
    t.test<1>();
    assert(t.checked == 3 * 36 * (H + 2 * D));
    printf("Shared INT4: %d values exact through activation, MX rounding and Q8, graph replay OK\n",
           t.checked);
}
