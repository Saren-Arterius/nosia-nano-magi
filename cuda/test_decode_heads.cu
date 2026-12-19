#include "decode_heads.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int modes = 10;
constexpr int lengths[] = {48, 192, 512, 1024, WINDOW, 4096, 32768, 262144};
static_assert(WINDOW == 2048 && SLOTS == 8);
constexpr bool check_modes() {
    constexpr int dense[] = {8, 6, 1, 1, 1, 1, 1, 1};
    constexpr int mixed[] = {7, 7, 7, 7, 7, 1, 2, 1};
    for (int i = 0; i < SLOTS; ++i)
        if (decode_heads::mode(true, i + 1) != dense[i] ||
            decode_heads::mode(false, i + 1) != mixed[i])
            return false;
    return true;
}
static_assert(check_modes());

template <class T> T *allocate(size_t count) {
    T *addr;
    assert(!cudaMalloc(&addr, count * sizeof(T)));
    return addr;
}

__global__ void init(BF *kv, float *query, int capacity) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < capacity * 512;
         i += gridDim.x * blockDim.x) {
        unsigned value = (i + 1u) * 2654435761u;
        value ^= value >> 13;
        kv[i] = BF((int(value % 4001) - 2000) / 911.f);
        if (i < SLOTS * 4096)
            query[i] = bf((int(value % 997) - 498) / 129.f);
    }
}

__global__ void positions(BF *kv, int *ids, int *position, Lane *lanes, int n, int width,
                          int capacity, bool ragged) {
    int row = blockIdx.x;
    int length = n - (width - 1 - row);
    if (ragged && row + 1 != width) {
        constexpr int edges[] = {1, 31, 256, 511, 2047, 2048, 2049};
        length = min(n, edges[row]);
    }
    if (!threadIdx.x) {
        if (!row)
            *position = n - width;
        lanes[row] = {nullptr, nullptr, kv, nullptr, nullptr, capacity, length - 1, 0};
    }
    for (int j = threadIdx.x; j < WINDOW; j += blockDim.x) {
        int a = j * length / WINDOW, b = (j + 1) * length / WINDOW;
        int d = (row * 73 + j * 31 + j / 3) % max(b - a, 1);
        ids[row * WINDOW + j] = length <= WINDOW ? -1 : j == WINDOW - 1 ? length - 1 : a + d;
    }
}

struct Test {
    int capacity;
    BF *kv;
    float *q = allocate<float>(SLOTS * 4096);
    float *y = allocate<float>(SLOTS * 4096);
    float *scores = allocate<float>(SLOTS * 16 * WINDOW);
    int *ids = allocate<int>(SLOTS * WINDOW);
    int *position = allocate<int>(1);
    Lane *lanes = allocate<Lane>(SLOTS);
    cudaGraphExec_t graphs[modes]{};

    explicit Test(int count) : capacity(count), kv(allocate<BF>(size_t(count) * 512)) {
        init<<<2048, 256>>>(kv, q, count);
        assert(!cudaDeviceSynchronize());
    }

    void capture(int width, bool dense, bool multi) {
        for (int m = 0; m < modes; ++m) {
            if (graphs[m])
                assert(!cudaGraphExecDestroy(graphs[m]));
            cudaGraph_t graph;
            auto *pos = multi ? nullptr : position;
            auto *batch = multi ? lanes : nullptr;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            if (!m)
                decode_attention(q, kv, y, scores, width, 1, pos, ids, batch);
            else
                decode_heads::launch(m, dense, q, kv, y, scores, width, pos, ids, batch, 0);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&graphs[m], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void check(int width, int length, bool ragged) {
        positions<<<width, 128>>>(kv, ids, position, lanes, length, width, capacity, ragged);
        assert(!cudaGetLastError());
        std::vector<float> truth(width * 4096), actual(truth.size());
        std::vector<float> logits(width * 16 * WINDOW), scratch(logits.size());
        for (int mode = 0; mode < modes; ++mode) {
            auto &a = mode ? actual : truth;
            auto &b = mode ? scratch : logits;
            size_t bytes = a.size() * sizeof(float), total = b.size() * sizeof(float);
            assert(!cudaMemset(y, 255 - mode, bytes));
            // Unused score rows must remain untouched, including after graph replay.
            assert(!cudaMemset(scores, 255, total));
            assert(!cudaGraphLaunch(graphs[mode], cudaStreamPerThread));
            assert(!cudaMemcpy(a.data(), y, bytes, cudaMemcpyDeviceToHost));
            assert(!cudaMemcpy(b.data(), scores, total, cudaMemcpyDeviceToHost));
            if (mode) {
                assert(!memcmp(truth.data(), a.data(), bytes));
                assert(!memcmp(logits.data(), b.data(), total));
            } else {
                for (auto v : a)
                    assert(std::isfinite(v));
            }
        }
    }

    void time(int width, int n) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        const int repeats = n < 512 ? 64 : n <= WINDOW ? 24 : 12;
        for (int run = -1; run < 10; ++run) {
            for (int j = 0; j < modes; ++j) {
                int m = (j + run + modes) % modes;
                assert(!cudaEventRecord(a, cudaStreamPerThread));
                for (int k = 0; k < repeats; ++k)
                    assert(!cudaGraphLaunch(graphs[m], cudaStreamPerThread));
                assert(!cudaEventRecord(b, cudaStreamPerThread));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("width=%d keys=%d run=%d mode=%d us=%.4f\n", width, n, run, m,
                           ms * 1000 / repeats);
            }
        }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }

    ~Test() {
        for (auto graph : graphs)
            assert(!cudaGraphExecDestroy(graph));
        for (void *p : std::vector<void *>{kv, q, y, scores, ids, position, lanes})
            assert(!cudaFree(p));
    }
};
} // namespace

int main() {
    bool timed = std::getenv("NANO_BENCH_HEADS");
    Test t(timed ? lengths[7] : 4096);
    for (int width = 1; width <= SLOTS; ++width) {
        if (!timed && width != 1 && width != 8)
            continue;
        for (bool dense : {true, false}) {
            t.capture(width, dense, false);
            t.check(width, dense ? width : WINDOW + 1, false);
            t.check(width, dense ? WINDOW : t.capacity, false);
            t.capture(width, dense, true);
            t.check(width, dense ? WINDOW : t.capacity, true);
            if (timed) {
                // Reuse a captured graph at several live device positions.
                t.capture(width, dense, width > 3);
                for (int n : lengths) {
                    if ((n <= WINDOW) == dense) {
                        t.check(width, n, false);
                        t.time(width, n);
                    }
                }
            }
        }
    }
    printf("Decode heads: %d widths, %d lengths, 10 modes; scores and outputs exact\n",
           timed ? 8 : 2, timed ? 8 : 3);
}
