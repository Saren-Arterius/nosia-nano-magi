#include "mixer_decode.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
static_assert(mixer_decode::mode(1) == 3 && mixer_decode::mode(7) == 3);
static_assert(mixer_decode::mode(2) == 4 && mixer_decode::mode(3) == 4 &&
              mixer_decode::mode(4) == 4);
static_assert(mixer_decode::mode(5) == 4 && mixer_decode::mode(6) == 4 &&
              mixer_decode::mode(8) == 4);
template <class T> T *allocate(size_t count) {
    T *d;
    assert(!cudaMalloc(&d, count * sizeof(T)));
    return d;
}

constexpr int channels = CONV + 1536;
constexpr int layer_words = channels * D;
constexpr int extra = 96 * D + 4 * CONV;
constexpr int slot = 13;
constexpr int history_count = SLOTS * TAP_BANK;

__global__ void init(uint8_t *packed, BF *scales, BF *other, float *x, int seed) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < layer_words / 2;
         i += blockDim.x * gridDim.x) {
        unsigned word = (i + 1u + seed * 1107u) * 2654435761u;
        word ^= word >> 13;
        packed[i] = word & 255;
        if (i < layer_words / 32)
            scales[i] = BF(i % 31 ? float(int(word % 503) - 251) / 300000.f : 0.f);
        if (i < extra)
            other[i] = BF(float(int(word % 607) - 303) / 4096.f);
        if (i < SLOTS * D)
            x[i] = bf(i % 137 ? (int(word % 997) - 498) / 505.f : -0.f);
    }
}

__global__ void reset(float *state, int seed) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < history_count;
         i += blockDim.x * gridDim.x)
        state[i] = bf(float(int((i + seed) * 1000013u % 503) - 251) / 300.f);
}

struct Test {
    int rounds;
    uint8_t *packed;
    BF *scales, *other;
    float *x, *xs, *results;
    int8_t *q;
    float *history = allocate<float>(history_count);
    Lane *lanes = allocate<Lane>(SLOTS);
    cudaGraphExec_t graphs[5]{};
    cudaStream_t stream = cudaStreamPerThread;
    static constexpr int pitch = SLOTS * (channels + 96);

    Test(int layers) : rounds(layers) {
        packed = allocate<uint8_t>(layers * layer_words / 2);
        scales = allocate<BF>(layers * layer_words / 32);
        other = allocate<BF>(layers * extra);
        x = allocate<float>(layers * SLOTS * D);
        q = allocate<int8_t>(layers * SLOTS * D);
        xs = allocate<float>(layers * SLOTS * D / 64);
        results = allocate<float>(layers * pitch + 8);
        for (int i = 0; i < layers; ++i) {
            init<<<2048, 256>>>(packed + i * layer_words / 2, scales + i * layer_words / 32,
                                other + i * extra, x + i * SLOTS * D, 3 + 13 * i);
        }
        quant_q8(x, q, xs, layers * SLOTS * D, stream);
        assert(!cudaGetLastError());
    }

    template <int B> void capture(int span) {
        std::vector<Lane> mapping(B);
        int n = span ? span : B;
        for (int r = 0; r < B; ++r)
            mapping[r].history = history + ((B / n - 1 - r / n) * n) * TAP_BANK;
        assert(!cudaMemcpy(lanes, mapping.data(), B * sizeof(Lane), cudaMemcpyHostToDevice));
        for (int m = 0; m < 5; ++m) {
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < rounds; ++i) {
                auto matrix = [&](int offset) {
                    int start = i * layer_words + offset * D;
                    return low::Matrix{packed + start / 2, scales + start / 32};
                };
                auto *x0 = x + i * SLOTS * D;
                auto *in = q + i * SLOTS * D;
                auto *gain = xs + i * SLOTS * D / 64;
                auto *a = other + i * extra;
                auto *b = a + 72 * D;
                auto *c = b + 24 * D;
                auto *y = results + 4 + i * pitch;
                auto *h = history + slot * TAPS;
                auto *l = span ? lanes : nullptr;
                if (m) {
                    mixer_decode::launch<B>(m, {matrix(0), matrix(Q), matrix(Q + K), matrix(CONV)},
                                            {a, b, c, c + 4 * Q, c + 4 * (Q + K)}, x0, in, gain,
                                            {y, y + B * Q, y + B * (Q + K), y + B * CONV,
                                             y + B * channels, y + B * (channels + 72)},
                                            h, l, n, slot * TAPS);
                } else {
                    matvec<<<dim3(9, B), 256>>>(a, x0, y + B * channels, 72, D);
                    matvec<<<dim3(3, B), 256>>>(b, x0, y + B * (channels + 72), 24, D);
                    for (int offset : {0, Q, Q + K}) {
                        int size = offset == 0 ? Q : offset == Q ? K : V;
                        low::gemv<false, B>(matrix(offset), in, gain, y + B * offset, size, D);
                        conv<<<dim3(size / 256, B / n), 256>>>(
                            y + B * offset, h + offset, c + 4 * offset, CONV, n, size,
                            !span && B > 1 ? h + offset + TAP_BANK : nullptr, TAP_BANK, l,
                            slot * TAPS + offset);
                    }
                    low::gemv<false, B>(matrix(CONV), in, gain, y + B * CONV, 1536, D);
                }
            }
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(stream, &graph));
            assert(!cudaGraphInstantiate(&graphs[m], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }

    void check(int batch, int span) {
        std::vector<unsigned> previous, got(history_count + pitch * rounds + 8);
        for (int m = 0; m < 5; ++m) {
            reset<<<1024, 256>>>(history, 17 + batch * 3 + span);
            assert(!cudaMemset(results, 0xff, (pitch * rounds + 8) * sizeof(float)));
            assert(!cudaGraphLaunch(graphs[m], stream));
            assert(!cudaMemcpy(got.data(), history, history_count * sizeof(float),
                               cudaMemcpyDeviceToHost));
            assert(!cudaMemcpy(got.data() + history_count, results,
                               (pitch * rounds + 8) * sizeof(float), cudaMemcpyDeviceToHost));
            if (!m) {
                for (int r = 0; r < rounds; ++r)
                    for (int i = 0; i < pitch; ++i) {
                        unsigned bits = got[history_count + 4 + r * pitch + i];
                        if (i < batch * (channels + 96))
                            assert((bits & 0x7f800000u) != 0x7f800000u);
                        else
                            assert(bits == 0xffffffffu);
                    }
                previous = got;
            } else if (previous != got) {
                auto at = std::mismatch(previous.begin(), previous.end(), got.begin()).first -
                          previous.begin();
                fprintf(stderr, "mixer mismatch: batch=%d span=%d mode=%d at=%td %x != %x\n", batch,
                        span, m, at, previous[at], got[at]);
                std::abort();
            }
        }
    }

    void bench(int batch, int span) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        for (int run = -1; run < 10; ++run)
            for (int step = 0; step < 5; ++step) {
                int m = (run + step + 5) % 5;
                assert(!cudaEventRecord(a, stream));
                assert(!cudaGraphLaunch(graphs[m], stream));
                assert(!cudaEventRecord(b, stream));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("batch=%d span=%d run=%d mode=%d us=%.4f\n", batch, span, run, m,
                           ms * 1000 / rounds);
            }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }

    template <int B = 1> int run() {
        int checks = 0;
        if (rounds > 1 || B == 1 || B == 2 || B == 4 || B == 7 || B == 8)
            for (int span : {0, 1, 2}) {
                if (span && B % span)
                    continue;
                capture<B>(span);
                check(B, span);
                if (rounds > 1)
                    bench(B, span);
                for (auto g : graphs)
                    assert(!cudaGraphExecDestroy(g));
                ++checks;
            }
        if constexpr (B < 8)
            checks += run<B + 1>();
        return checks;
    }
    ~Test() {
        for (void *p :
             std::vector<void *>{packed, scales, other, x, q, xs, results, history, lanes})
            assert(!cudaFree(p));
    }
};
} // namespace

int main() {
    Test t(std::getenv("NANO_BENCH_MIXER_DECODE") ? 4 : 1);
    int checks = t.run();
    printf("Mixer: %d batch layouts, %d layers; exact QKV, gate, dt, beta, history and snapshots\n",
           checks, t.rounds);
}
