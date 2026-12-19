// Exercise the real GB10 DSA selector on an entire 1M plane. The first and last
// K/V tiles alone are readable: any spurious index in the middle must fault.
// The shorter cases also check the GB10 fast paths after mapping and trimming.
#include "pages.cuh"
#include "select.cuh"
#include "sparse.cuh"
#include "decode_heads.cuh"
#include <cassert>
#include <cstdio>

#ifdef NDEBUG
#error "requires assertions"
#endif

namespace {
constexpr int clients = 2, queries = 17;
static_assert(CONTEXT == 1048576 && queries > 8 && WINDOW == 2048);

template <typename T> T *alloc(size_t count) {
    T *p;
    assert(!cudaMallocManaged(&p, sizeof(T) * count));
    return p;
}

// Supplement the candidate's last-tile test mapping with a complete DSA
// history and one early K/V tile per session. Release before closing it.
struct Extra {
    CUdeviceptr location;
    size_t bytes;
    void map(BF *p, size_t count) {
        location = reinterpret_cast<CUdeviceptr>(p);
        bytes = count * sizeof(BF);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        assert(!cuCtxGetDevice(&prop.location.id));
        CUmemGenericAllocationHandle handle;
        assert(!cuMemCreate(&handle, bytes, &prop, 0));
        assert(!cuMemMap(location, bytes, 0, handle, 0));
        assert(!cuMemRelease(handle));
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        assert(!cuMemSetAccess(location, bytes, &access, 1));
        assert(!cudaMemset(p, 0, bytes));
    }
    void release() { assert(!cuMemUnmap(location, bytes)); }
};

// Decode scores are uniform within each client and differ between clients.
// The prefill query is zero. Only the indexer's first component
// discriminates: score 2 for the recent suffix, 1 for tied old keys, and
// 8 beyond the causal boundary. Early ties must be resolved by ascending ID.
__global__ void prepare(BF *kv, BF *keys, int tile, int last, int recent, int client) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    int late = CONTEXT - tile + row;
    if (!col) {
        keys[row * 128] = BF(row < WINDOW ? 1.f : 0.f);
        keys[late * 128] = BF(late > last ? 8.f : late >= recent ? 2.f : 0.f);
    }
    kv[row * 512 + col] = BF(col ? 0.f : 16.f * (client + 1));
    kv[late * 512 + col] = BF(col ? 0.f : 16.f * (client + 1));
    kv[row * 512 + 256 + col] = BF(1.f + client);
    kv[late * 512 + 256 + col] = BF(3.f + client);
}

// All old keys tie at one. Give the last 16..32 valid keys a better score,
// then make the first excluded key higher still to catch look-ahead.
__global__ void prefix_rows(BF *kv, BF *keys, int last, int recent, int client) {
    int row = blockIdx.x, col = threadIdx.x;
    if (col < 128)
        keys[row * 128 + col] = BF(col ? 0.f : row > last ? 8.f : row >= recent ? 2.f : 1.f);
    kv[row * 512 + col] = BF(0.f);
    kv[row * 512 + 256 + col] = BF((row >= recent ? 3.f : 1.f) + client);
}

void prefill(const BF *query, const BF *weights, const BF *qb, BF *keys, BF *kv, int *ids,
             void *scratch, float *scores, BF *probs, float *out, int start) {
    select_dsa(query, keys, weights, ids, scratch, queries, start, nullptr, nullptr, 0, true);
    assert(!cudaGetLastError());
    if (stage_queries(true, start + queries))
        prefill_qk::score<<<dim3(WINDOW / 32, queries), 128>>>(qb, kv, ids, scores);
    else
        sparse_qk<<<dim3(WINDOW / 32, queries), 128>>>(qb, kv, ids, scores);
    assert(!cudaGetLastError());
    causal_softmax<<<queries * 16, 256>>>(scores, probs, WINDOW, WINDOW);
    assert(!cudaGetLastError());
    prefill_pv::launch(4, queries, probs, kv, ids, out);
    assert(!cudaGetLastError());
}

void verify(const int *ids, const float *out, int last, int recent, int client, bool decode) {
    int tail = last + 1 - recent;
    int early = WINDOW - tail;
    assert(early > 0 && early < WINDOW);
    for (int j = 0; j < WINDOW; ++j) {
        int expected = j < early ? j : recent + j - early;
        if (ids[j] != expected) {
            fprintf(stderr, "client=%d last=%d j=%d expected=%d got=%d\n", client, last, j,
                    expected, ids[j]);
            std::abort();
        }
    }
    float mean = (1.f + client) + 2.f * tail / WINDOW;
    float expected = decode ? float(BF(mean)) : mean;
    for (int j = 0; j < 4096; ++j) {
        if (out[j] != expected) {
            fprintf(stderr, "client=%d last=%d j=%d expected=%g got=%g\n", client, last, j,
                    expected, out[j]);
            std::abort();
        }
    }
}
} // namespace

int main() {
    assert(!cudaSetDevice(0));
    assert(!cudaFree(nullptr));
    PagedCache cache[clients];
    Extra prefix[clients], history[clients];
    auto lanes = alloc<Lane>(clients);
    auto position = alloc<int>(clients);
    auto query = alloc<BF>(queries * 512);
    auto weights = alloc<BF>(queries * 4);
    auto q = alloc<float>(queries * 4096);
    auto qb = alloc<BF>(queries * 4096);
    auto ids = alloc<int>(queries * WINDOW);
    auto scores = alloc<float>(queries * WINDOW * 16);
    auto probs = alloc<BF>(queries * WINDOW * 16);
    auto out = alloc<float>(queries * 4096);
    auto tuned = alloc<float>(clients * 4096);
    auto tuned_scores = alloc<float>(clients * 16 * WINDOW);
    void *scratch;
    assert(!cudaMalloc(&scratch, SELECT_BYTES));
    for (int i = 0; i < queries * 512; ++i)
        query[i] = BF(i % 512 == 0 ? 1.f : 0.f);
    for (int i = 0; i < queries * 4; ++i)
        weights[i] = BF(i % 4 == 0 ? 1.f : 0.f);
    for (int i = 0; i < queries * 4096; ++i) {
        q[i] = i % 256 == 0 ? 1.f : 0.f;
        qb[i] = BF(0.f);
    }
    for (auto &session : cache)
        assert(!session.open());
    int tile = cache[0].tile();
    assert(tile == cache[1].tile() && tile >= 4096 && tile * 2 < CONTEXT);
    // Straddle all four register-cached threshold sizes, including the
    // transition to the normal threshold and the separate pruning path.
    constexpr int ends[] = {WINDOW + queries, 4096, 4097, 8192, 8193, 16384, 16385, 32768, 32769,
                            32768 + queries};
    for (int end : ends) {
        int start = end - queries;
        auto *kv = cache[0].data() + kv_offset(7, CONTEXT);
        auto *keys = cache[0].data() + kv_offset(9, CONTEXT) + 7ULL * CONTEXT * 128;
        cudaGraphExec_t replay;
        for (int pass = 0; pass < 2; ++pass) {
            assert(!cache[0].grow(end + 1));
            int recent = start - 15 - pass;
            prefix_rows<<<end + 1, 256>>>(kv, keys, end - 1, recent, pass);
            assert(!cudaGetLastError());
            assert(!cudaMemset(ids, 255, queries * WINDOW * sizeof(int)));
            assert(!cudaMemset(out, 255, queries * 4096 * sizeof(float)));
            if (!pass) {
                cudaGraph_t graph;
                assert(
                    !cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                prefill(query, weights, qb, keys, kv, ids, scratch, scores, probs, out, start);
                assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
                assert(!cudaGraphInstantiate(&replay, graph, 0));
                assert(!cudaGraphDestroy(graph));
            }
            assert(!cudaGraphLaunch(replay, cudaStreamPerThread));
            assert(!cudaDeviceSynchronize());
            for (int r = 0; r < queries; ++r)
                verify(ids + r * WINDOW, out + r * 4096, start + r, recent, pass, false);
            assert(!cache[0].trim(0));
            assert(!PagedCache::total_bytes());
        }
        assert(!cudaGraphExecDestroy(replay));
    }
    for (int layer : {7, 8}) {
        cudaGraphExec_t exec{};
        BF *kv[clients], *keys[clients];
        int recent[clients], last[clients];
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < clients; ++i) {
                assert(!cache[i].test_tail(true));
                BF *base = cache[i].data();
                int pos = CONTEXT - 1 - 107 * i - 33 * pass;
                lanes[i] = {nullptr, nullptr, base, base + 9ULL * CONTEXT * 512,
                            nullptr, CONTEXT, pos,  0};
                last[i] = position[i] = pos - (layer == 8);
                recent[i] = last[i] - WINDOW + 1 + 127 + 353 * i + 257 * pass;
                kv[i] = base + size_t(layer) * CONTEXT * 512;
                keys[i] = lanes[i].keys + size_t(layer) * CONTEXT * 128;
                prefix[i].map(kv[i], tile * 512);
                history[i].map(keys[i], (CONTEXT - tile) * 128);
                assert(!cudaMemset(keys[i] + (CONTEXT - tile) * 128, 0, tile * 128 * sizeof(BF)));
                prepare<<<tile, 256>>>(kv[i], keys[i], tile, last[i], recent[i], i);
                assert(!cudaGetLastError());
            }
            assert(!cudaDeviceSynchronize());
            if (!pass) {
                cudaGraph_t graph;
                assert(
                    !cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                if (layer == 7) {
                    // The target groups independent histories in a single launch.
                    select_dsa(query, nullptr, weights, ids, scratch, clients, 0, nullptr, lanes,
                               layer, true);
                    assert(!cudaGetLastError());
                    decode_attention(q, nullptr, out, scores, clients, 0, nullptr, ids, lanes,
                                     layer);
                    assert(!cudaGetLastError());
                    decode_heads::launch(decode_heads::mode(false, clients), false, q, nullptr,
                                         tuned, tuned_scores, clients, nullptr, ids, lanes, layer);
                    assert(!cudaGetLastError());
                } else {
                    // Proposals use each client's own device-side draft position.
                    for (int i = 0; i < clients; ++i) {
                        select_dsa(query, keys[i], weights, ids + i * WINDOW, scratch, 1, 0,
                                   position + i, nullptr, 0, true);
                        assert(!cudaGetLastError());
                        decode_attention(q, kv[i], out + i * 4096, scores + i * 16 * WINDOW, 1, 0,
                                         position + i, ids + i * WINDOW);
                        assert(!cudaGetLastError());
                        decode_heads::launch(decode_heads::mode(false, 1), false, q, kv[i],
                                             tuned + i * 4096, tuned_scores + i * 16 * WINDOW, 1,
                                             position + i, ids + i * WINDOW, nullptr, 0);
                        assert(!cudaGetLastError());
                    }
                }
                assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
                assert(!cudaGraphInstantiate(&exec, graph, 0));
                assert(!cudaGraphDestroy(graph));
            }
            auto reset = [&]() {
                assert(!cudaMemset(ids, 255, queries * WINDOW * sizeof(int)));
                assert(!cudaMemset(out, 255, queries * 4096 * sizeof(float)));
                assert(!cudaMemset(scores, 255, queries * WINDOW * 16 * sizeof(float)));
                assert(!cudaMemset(probs, 255, queries * WINDOW * 16 * sizeof(BF)));
            };
            reset();
            assert(!cudaMemset(tuned, 255, clients * 4096 * sizeof(float)));
            assert(!cudaMemset(tuned_scores, 255, clients * 16 * WINDOW * sizeof(float)));
            assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
            assert(!cudaDeviceSynchronize());
            for (int i = 0; i < clients; ++i) {
                verify(ids + i * WINDOW, out + i * 4096, last[i], recent[i], i, true);
                verify(ids + i * WINDOW, tuned + i * 4096, last[i], recent[i], i, true);
                for (int j = i * 16 * WINDOW; j < (i + 1) * 16 * WINDOW; ++j) {
                    assert(scores[j] == float(i + 1));
                    assert(tuned_scores[j] == scores[j]);
                }
            }
            if (layer == 7) {
                for (int i = 0; i < clients; ++i) {
                    reset();
                    int start = last[i] - queries + 1;
                    prefill(query, weights, qb, keys[i], kv[i], ids, scratch, scores, probs, out,
                            start);
                    assert(!cudaDeviceSynchronize());
                    for (int r = 0; r < queries; ++r)
                        verify(ids + r * WINDOW, out + r * 4096, start + r, recent[i], i, false);
                }
            }
            for (int i = 0; i < clients; ++i) {
                history[i].release();
                prefix[i].release();
                assert(!cache[i].test_tail(false));
            }
            assert(!PagedCache::total_bytes());
        }
        assert(!cudaGraphExecDestroy(exec));
    }
    void *buffers[] = {lanes,  position, query, weights, q,     qb,          ids,
                       scores, probs,    out,   scratch, tuned, tuned_scores};
    for (void *buf : buffers)
        assert(!cudaFree(buf));
    constexpr int rows = queries * (std::size(ends) * 2 + 4) + 8;
    printf("Tuned decode: %d scores and %d values exact at the 1M boundary\n", 8 * 16 * WINDOW,
           8 * 4096);
    printf("Paged DSA: %d rows, %d IDs and %d attention values exact; ties, causal bounds, "
           "remapping and graph replay through 1M OK\n",
           rows, rows * WINDOW, rows * 4096);
}
