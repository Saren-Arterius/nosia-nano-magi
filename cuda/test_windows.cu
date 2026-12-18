#include "prefill.cuh"
#include <cassert>
#include <cstdio>

template <typename T> T *alloc(size_t count) {
    T *p;
    assert(!cudaMallocManaged(&p, sizeof(T) * count));
    return p;
}

__global__ void randomize(BF *p, unsigned seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = i ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    p[i] = BF(ldexpf(float(int(x % 255) - 127), int(x >> 29) - 13));
}

int main() {
    auto *p = alloc<Prompt>(1);
    auto *w = alloc<BF>(12288 * D);
    auto *weight = alloc<uint8_t>(fp4_bytes(12288, D));
    auto *expected = alloc<float>(CHUNK * 12288), *actual = alloc<float>(CHUNK * 12288);
    randomize<<<CHUNK * 12288 / 256, 256>>>(p->input, 73);
    randomize<<<12288 * D / 256, 256>>>(w, 58);
    cublasHandle_t handle;
    cublasLtHandle_t lt;
    assert(!cublasCreate(&handle));
    assert(!cublasLtCreate(&lt));
    bool exact = true;
    auto check = [&](int m, int k, bool fp4, bool full = false) {
        Nvfp4 packed = fp4 ? pack_fp4<64>(w, weight, m, k) : Nvfp4{};
        auto run = [&](float *out, int n) {
            for (int i = 0; i < CHUNK; i += n) {
                Gemm gemm{handle, p, n};
                if (fp4) {
                    gemm.lt = lt;
                    gemm.low_input = pack_fp4<4>(p->input + i * k, p->low, n, k);
                    gemm.low_project(packed, out + i * m, m, k, p->result);
                } else {
                    gemm.project(w, out + i * m, m, k, full, nullptr, p->input + i * k);
                }
                assert(!gemm.status);
            }
        };
        run(expected, WINDOW);
        run(actual, CHUNK);
        assert(!cudaDeviceSynchronize());
        int diff = 0;
        if (memcmp(expected, actual, sizeof(float) * CHUNK * m)) {
            exact = false;
            for (int i = 0; i < CHUNK * m; i++)
                diff += expected[i] != actual[i];
        }
        printf("%s %d x %d : %d differences\n", fp4 ? "fp4" : full ? "router" : "bf16", m, k, diff);
    };
    for (int m : {4, 24, 72, 128, 256, 512, 768, 1536, 3072, 4096})
        check(m, D, false);
    check(512, D, false, true);
    check(D, 768, false);
    check(D, D * 2, false);
    for (int m : {1536, 3072, 4096, 4608, 9216, 12288})
        check(m, D, true);
    for (int k : {1536, 4096, 12288})
        check(D, k, true);
    assert(!cublasDestroy(handle));
    assert(!cublasLtDestroy(lt));
    assert(!cudaFree(w));
    assert(!cudaFree(weight));
    assert(!cudaFree(expected));
    assert(!cudaFree(actual));
    assert(!cudaFree(p));
    return !exact;
}
