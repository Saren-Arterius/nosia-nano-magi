#include "pack_lanes.cuh"
#include <cstdio>
#include <cstdlib>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <class T> T *allocate(size_t n) {
    T *p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

__global__ void input(BF *src, int size, int seed) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= size)
        return;
    // Include every finite BF16 pattern. Also vary peaks within a pair
    // of 16-wide blocks, across zero blocks and alternating signs.
    unsigned bits = i % 65536;
    if (!seed) {
        src[i] = __ushort_as_bfloat16((bits & 0x7f80) == 0x7f80 ? 0 : bits);
    } else {
        unsigned value = (i * 2654435761U) ^ (seed * 1000003U);
        value ^= value >> 16;
        int exponent = ((i / 16) * 13 + seed) % 24 - 16;
        float x = (i / 32) % 13 ? ldexpf(float(int(value % 255) - 127), exponent) : 0.f;
        src[i] = BF(x);
    }
}

__global__ void compare(const uint8_t *ref, const uint8_t *got, int rows, int width, int bytes,
                        unsigned *failure) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= bytes + 32)
        return;
    int padded = (rows + 127) / 128 * 128;
    int offset = i - padded * (width / 2);
    bool live = i < rows * (width / 2);
    if (offset >= 0 && i < bytes) {
        // Invert the cuBLASLt scale layout to distinguish padding bytes.
        int row = offset / 512 / (width / 64) * 128 + (offset / 16) % 32 + ((offset / 4) % 4) * 32;
        live = row < rows;
    }
    if (live ? ref[i] != got[i] : (ref[i] != 0x55 || got[i] != 0xaa))
        atomicMin(failure, unsigned(i));
}

constexpr int sizes[] = {0, 1, 2, 4, 8};
constexpr int capacity = 4096 * 12288;
struct Test {
    BF *src = allocate<BF>(capacity);
    uint8_t *ref = allocate<uint8_t>(fp4_bytes(4096, 12288) + 32);
    uint8_t *dst = allocate<uint8_t>(fp4_bytes(4096, 12288) + 32);
    unsigned *failure = allocate<unsigned>(1);
    cudaGraphExec_t exec[5] = {};
    size_t checked = 0;
    template <bool MX, bool Activate> void capture(int n, int width) {
        for (int i = 0; i < 5; ++i) {
            check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            switch (i) {
            case 0:
                pack_fp4<4, MX, Activate>(src, ref, n, width);
                break;
            case 1:
                packing::launch<1, MX, Activate>(src, dst, n, width);
                break;
            case 2:
                packing::launch<2, MX, Activate>(src, dst, n, width);
                break;
            case 3:
                packing::launch<4, MX, Activate>(src, dst, n, width);
                break;
            case 4:
                packing::launch<8, MX, Activate>(src, dst, n, width);
                break;
            }
            check(cudaGetLastError());
            cudaGraph_t graph;
            check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
            check(cudaGraphInstantiate(&exec[i], graph, 0));
            check(cudaGraphDestroy(graph));
        }
    }

    void verify(int n, int width, const char *label, int seed) {
        int bytes = int(fp4_bytes(n, width));
        input<<<(n * width + 255) / 256, 256>>>(src, n * width, seed);
        check(cudaGetLastError());
        check(cudaMemset(ref, 0x55, bytes + 32));
        check(cudaGraphLaunch(exec[0], cudaStreamPerThread));
        for (int i = 1; i < 5; ++i) {
            check(cudaMemset(dst, 0xaa, bytes + 32));
            check(cudaMemset(failure, 0xff, sizeof(unsigned)));
            check(cudaGraphLaunch(exec[i], cudaStreamPerThread));
            compare<<<(bytes + 32 + 255) / 256, 256>>>(ref, dst, n, width, bytes, failure);
            check(cudaGetLastError());
            unsigned index;
            check(cudaMemcpy(&index, failure, sizeof(index), cudaMemcpyDeviceToHost));
            if (index != ~0u) {
                fprintf(stderr, "%s rows=%d width=%d lanes=%d seed=%d mismatch at byte %u\n", label,
                        n, width, sizes[i], seed, index);
                std::exit(1);
            }
            checked += size_t(n) * (width / 2 + width / 16);
        }
    }

    void bench(int n, int width, const char *label) {
        cudaEvent_t a, b;
        check(cudaEventCreate(&a));
        check(cudaEventCreate(&b));
        constexpr int rounds = 4;
        for (int run = -1; run < 10; ++run)
            for (int j = 0; j < 5; ++j) {
                int i = (j + 5 + run) % 5;
                check(cudaEventRecord(a, cudaStreamPerThread));
                for (int r = 0; r < rounds; ++r)
                    check(cudaGraphLaunch(exec[i], cudaStreamPerThread));
                check(cudaEventRecord(b, cudaStreamPerThread));
                check(cudaEventSynchronize(b));
                float ms;
                check(cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("rows=%d width=%d case=%s run=%d lanes=%d us=%.4f\n", n, width, label,
                           run, sizes[i], ms * 1000 / rounds);
            }
        check(cudaEventDestroy(a));
        check(cudaEventDestroy(b));
    }
    template <bool MX = false, bool Activate = false>
    void test(int n, int width, const char *label) {
        capture<MX, Activate>(n, width);
        if (n < 2048) {
            verify(n, width, label, 0);
            verify(n, width, label, 7);
        }
        verify(n, width, label, 13);
        if (n >= 2048)
            bench(n, width, label);
        for (auto g : exec)
            check(cudaGraphExecDestroy(g));
    }
    void cases(int n) {
        test(n, 1536, "gate");
        test(n, D, "input");
        test<true>(n, 4096, "attention");
        test<true, true>(n, 4096, "shared");
        test<true, true>(n, 12288, "dense");
    }
    ~Test() {
        check(cudaFree(src));
        check(cudaFree(ref));
        check(cudaFree(dst));
        check(cudaFree(failure));
    }
};
} // namespace

int main() {
    Test t;
    for (int n : {1, 3, 33, 127, 128, 129})
        t.cases(n);
    if (std::getenv("NANO_BENCH_PACK"))
        for (int n : {2048, 4096})
            t.cases(n);
    printf("NVFP4: %zu packed bytes exact; BF16, MXFP8, activation, scale padding and CUDA graphs "
           "OK\n",
           t.checked);
}
