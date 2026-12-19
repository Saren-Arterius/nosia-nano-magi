#include "head_projection.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
static_assert(head_projection::mode(1) == 5);
static_assert(head_projection::mode(2) == 2 && head_projection::mode(3) == 2);
static_assert(head_projection::mode(4) == 2 && head_projection::mode(5) == 2);
static_assert(!head_projection::mode(6) && !head_projection::mode(7) && !head_projection::mode(8));
template <class T> T *allocate(size_t count) {
    T *d;
    assert(!cudaMalloc(&d, count * sizeof(T)));
    return d;
}

__global__ void init(BF *weights, float *hidden) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < VOCAB * D;
         i += blockDim.x * gridDim.x) {
        unsigned word = (i + 1u) * 2654435761u;
        word ^= word >> 13;
        weights[i] = BF((int(word % 701) - 350) / 801.f);
        if (i < SLOTS * D)
            hidden[i] = bf((int(word % 997) - 498) / 505.f);
    }
}

struct Test {
    static constexpr int rounds = 4;
    BF *weight = allocate<BF>(size_t(VOCAB) * D);
    float *hidden = allocate<float>(SLOTS * D);
    float *scores = allocate<float>(SLOTS * VOCAB + 8);
    int *ids = allocate<int>(rounds * SLOTS * head::count);
    int *bad = allocate<int>(SLOTS);
    int *out = allocate<int>(rounds * SLOTS);
    int *pos = allocate<int>(2);
    Lane *lanes = allocate<Lane>(SLOTS);
    sampling::Candidate *scratch = allocate<sampling::Candidate>(SLOTS * 256);
    cudaGraphExec_t graphs[6]{};
    cudaStream_t stream = cudaStreamPerThread;

    Test() {
        init<<<4096, 256>>>(weight, hidden);
        assert(!cudaGetLastError());
        int bounds[2] = {31, 32};
        assert(!cudaMemcpy(pos, bounds, sizeof(bounds), cudaMemcpyHostToDevice));
    }
    void capture(int n, bool multi) {
        for (int mode = 0; mode < 6; ++mode) {
            cudaGraph_t graph;
            assert(!cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < rounds; ++i) {
                auto *list = ids + i * n * head::count;
                auto *dst = out + i * n;
                auto *rows = multi ? lanes : nullptr;
                if (mode) {
                    head_projection::launch(mode, n, weight, hidden, scores + 4, list, bad, dst,
                                            pos, pos + 1, rows, scratch);
                } else {
                    head::rescore<<<dim3(head::count / 8, n), 256>>>(weight, hidden, scores + 4,
                                                                     list);
                    head::choose<<<n, 256>>>(scores + 4, list, bad, dst, pos, pos + 1, rows);
                }
            }
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(stream, &graph));
            assert(!cudaGraphInstantiate(&graphs[mode], graph, 0));
            assert(!cudaGraphDestroy(graph));
        }
    }
    void check(int n, int overlap, bool special) {
        std::vector<Lane> lane(n);
        std::vector<int> list(rounds * n * head::count), errors(n);
        for (int r = 0; r < n; ++r) {
            lane[r].position = 32 + r;
            lane[r].allow_eos = 32 + r + (r % 2 == 0);
            errors[r] = special && (r == n - 1 && n > 1);
            for (int b = 0; b < head::buckets; ++b) {
                unsigned x = (b + 1u) * 2654435761u;
                x ^= x >> 13;
                int shift = (x % 100 < unsigned(overlap)) ? 0 : r;
                for (int i = 0; i < rounds; ++i)
                    for (int j = 0; j < 2; ++j) {
                        // Each row has distinct IDs, also across the four passes.
                        // Rotate groups of 8 within each 128-entry bucket.
                        int stripe = (x + shift * 8 + i * 2 + j) % 128;
                        if (special)
                            stripe = i * 2 + j;
                        list[(i * n + r) * head::count + j * head::buckets + b] =
                            b + stripe * head::buckets;
                    }
            }
        }
        if (special) {
            // EOS outranks IDs 0 and 1, which tie. Inject NaN in the second
            // list and infinity in the last, including the masked row.
            std::vector<float> h(n * D);
            for (int r = 0; r < n; ++r)
                h[r * D] = 1;
            assert(!cudaMemcpy(hidden, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
            auto seed = [&](int id, float x) {
                BF value(x);
                assert(!cudaMemcpy(weight + id * D, &value, sizeof(value), cudaMemcpyHostToDevice));
            };
            seed(2, 10);
            seed(0, 9);
            seed(1, 9);
            seed(2 * head::buckets + 42, NAN);
            seed(7 * head::buckets + 11, INFINITY);
        }
        assert(!cudaMemcpy(ids, list.data(), list.size() * sizeof(int), cudaMemcpyHostToDevice));
        assert(!cudaMemcpy(bad, errors.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        assert(!cudaMemcpy(lanes, lane.data(), n * sizeof(Lane), cudaMemcpyHostToDevice));
        std::vector<unsigned> reference, got(n * VOCAB + 8);
        std::vector<int> expected, winners(n * rounds);
        for (int mode = 0; mode < 6; ++mode) {
            assert(!cudaMemset(scores, 0x33, got.size() * sizeof(unsigned)));
            assert(!cudaMemset(out, 0xff, winners.size() * sizeof(int)));
            assert(!cudaGraphLaunch(graphs[mode], stream));
            assert(!cudaMemcpy(got.data(), scores, got.size() * sizeof(unsigned),
                               cudaMemcpyDeviceToHost));
            assert(!cudaMemcpy(winners.data(), out, winners.size() * sizeof(int),
                               cudaMemcpyDeviceToHost));
            for (int i = 0; i < 4; i++)
                assert(got[i] == 0x33333333 && got[n * VOCAB + 4 + i] == 0x33333333);
            if (!mode) {
                reference = got;
                expected = winners;
            }
            assert(reference == got && expected == winners);
            for (int r = 0; r < n; ++r) {
                if (special) {
                    assert(winners[r] == (errors[r] ? -2 : r % 2 ? 2 : 0));
                    for (int k : {1, 3})
                        assert(winners[n * k + r] == (errors[r] ? -2 : -1));
                } else
                    for (int i = 0; i < rounds; ++i) {
                        int win = winners[i * n + r];
                        assert(win >= 0 && win < VOCAB && (r || win != 2));
                    }
            }
        }
    }
    void bench(int n, int overlap) {
        cudaEvent_t a, b;
        assert(!cudaEventCreate(&a));
        assert(!cudaEventCreate(&b));
        for (int run = -1; run < 12; ++run)
            for (int step = 0; step < 6; ++step) {
                int mode = (step + run + 6) % 6;
                assert(!cudaEventRecord(a, stream));
                assert(!cudaGraphLaunch(graphs[mode], stream));
                assert(!cudaEventRecord(b, stream));
                assert(!cudaEventSynchronize(b));
                float ms;
                assert(!cudaEventElapsedTime(&ms, a, b));
                if (run >= 0)
                    printf("n=%d overlap=%d run=%d mode=%d us=%.4f\n", n, overlap, run, mode,
                           ms * 1000 / rounds);
            }
        assert(!cudaEventDestroy(a));
        assert(!cudaEventDestroy(b));
    }
    void run(bool timed) {
        for (bool special : {false, true})
            for (int n = 1; n <= 8; ++n) {
                if (!timed && n != 1 && n != 2 && n != 3 && n != 5 && n != 6 && n != 8)
                    continue;
                capture(n, special);
                if (special)
                    check(n, 100, true);
                else
                    for (int overlap : {0, 50, 100}) {
                        check(n, overlap, false);
                        if (timed)
                            bench(n, overlap);
                    }
                for (auto g : graphs)
                    assert(!cudaGraphExecDestroy(g));
            }
    }
    ~Test() {
        for (void *p :
             std::vector<void *>{weight, hidden, scores, ids, bad, out, pos, lanes, scratch})
            assert(!cudaFree(p));
    }
};
} // namespace

int main() {
    Test t;
    bool timed = std::getenv("NANO_BENCH_HEAD_PROJECTION");
    t.run(timed);
    printf(
        "Rescore: %d widths, 4 lists, 3 overlaps; exact logits, ties, EOS, invalid and nonfinite\n",
        timed ? 8 : 6);
}
