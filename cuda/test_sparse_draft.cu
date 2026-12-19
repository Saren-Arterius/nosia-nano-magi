// A draft may disagree with the target. For identical scores and no
// filtering, it should choose the same original vocabulary ID.
#include "advanced.cuh"
#include "sparse_draft.cuh"
#include <cassert>
#include <cstdio>
#include <vector>

#ifdef NDEBUG
#error "compile the draft checks with assertions"
#endif

int main() {
    constexpr size_t bytes = 64u << 20;
    void *scratch;
    float *scores, *gathered;
    uint32_t *out;
    SparseDraft *d;
    assert(!cudaMalloc(&scratch, bytes));
    assert(!cudaMallocManaged(&scores, VOCAB * sizeof(float)));
    assert(!cudaMallocManaged(&gathered, 256 * sizeof(float)));
    assert(!cudaMallocManaged(&d, sizeof(*d)));
    assert(!cudaMallocManaged(&out, sizeof(*out)));
    *d = {};
    assert(valid_draft(*d));
    d->count = 257;
    assert(!valid_draft(*d));
    d->count = 1;
    d->ids[0] = VOCAB;
    assert(!valid_draft(*d));
    d->ids[0] = 2;
    d->ids[255] = VOCAB;
    assert(!valid_draft(*d)); // The gather also reads the padding rows.
    *d = {};
    std::vector<uint32_t> mask(VOCAB / 32);
    std::fill_n(scores, VOCAB, 1000.f);
    std::fill_n(gathered, 256, 1000.f);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    sparse_proposal<<<1, 256>>>(d, gathered, out);
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
    assert(!cudaGraphInstantiate(&exec, graph, 0));
    auto run = [&] {
        *out = VOCAB;
        assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
        assert(!cudaStreamSynchronize(cudaStreamPerThread));
        assert(*out < VOCAB);
    };
    bool seen[4]{};
    for (int n : {1, 2, 4, 17, 231, 256}) {
        std::fill(mask.begin(), mask.end(), 0);
        *d = {};
        d->count = n;
        for (int i = 0; i < n; ++i) {
            int id = i == n - 1 ? VOCAB - 1 : i * (VOCAB / n);
            d->ids[i] = id;
            mask[id / 32] |= 1u << (id % 32);
            scores[id] = gathered[i] = i % 2 ? -0.f : 0.f;
        }
        for (int j = 0; j < 32; ++j) {
            d->position = 200000 + j % 8;
            d->seed = 0xfffffffffffffffdULL + j / 8;
            d->temperature = j % 3 == 0 ? 0.f : j % 3 == 1 ? 1.e-10f : .7f;
            assert(valid_draft(*d));
            advanced::Options opt{d->seed, d->position, d->temperature, VOCAB, 1, 0, 1, 0, 0, 0,
                                  -1,      -1};
            advanced::Result ref{};
            assert(!advanced::select(scratch, bytes, scores, opt, mask.data(), nullptr, nullptr,
                                     &ref));
            run();
            assert(int(*out) == ref.token);
            assert(d->temperature > 0 || *out == d->ids[0]);
            seen[*out / 65536] = true;
        }
    }
    assert(std::all_of(seen, seen + 4, [](bool hit) { return hit; }));
    std::fill_n(gathered, 256, NAN);
    run();
    assert(*out == d->ids[0]);
    assert(!cudaGraphExecDestroy(exec));
    assert(!cudaGraphDestroy(graph));
    for (void *p : std::vector<void *>{scratch, scores, gathered, d, out})
        assert(!cudaFree(p));
    puts("Sparse MTP: 1..256 candidates, ties, four Philox lanes, graph replay and fallback OK");
}
