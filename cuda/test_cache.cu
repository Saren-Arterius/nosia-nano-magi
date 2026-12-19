// Standalone GB10 test, no weights required. Add -DNANO_LONG_CONTEXT for 512K.
// nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17
//      --default-stream=per-thread cuda/test_cache.cu -lcublas -lcublasLt -o target/cache-test
#include "engine.cu"
#include <cassert>

static void check_byte(const void *p, unsigned char expected) {
    unsigned char b;
    assert(!cudaMemcpy(&b, p, 1, cudaMemcpyDeviceToHost));
    assert(b == expected);
}

int main() {
    size_t plan[SNAPSHOTS]{};
    assert(plan_checkpoints(plan, SNAPSHOTS, 0, 500000, 2));
    assert(plan[0] == 500000 && plan[1] == 499712);
    for (int i = 2; i < SNAPSHOTS; ++i)
        assert(!plan[i]);
    assert(plan_checkpoints(plan, SNAPSHOTS, 499712, 501760, 2));
    assert(plan[0] == 0 && plan[1] == 501760);
    assert(plan_checkpoints(plan, SNAPSHOTS, 0, 500000, 6));
    assert(std::count_if(plan, plan + SNAPSHOTS, [](size_t v) { return v > 0; }) == 6);
    auto *e = new Engine;
    Session &src = e->sessions[0], &dst = e->sessions[1];
    constexpr int n = 3 * WINDOW + 5;
    src.capacity = 6 * WINDOW;
    dst.capacity = 5 * WINDOW;
    for (auto *s : {&src, &dst}) {
        assert(!cudaMalloc(&s->data, cache_bytes(s->capacity)));
        assert(!reserve(*s, n, 0));
        assert(!cudaMemset(s->data, 22, cache_bytes(s->capacity)));
    }
    for (int layer = 0; layer < 9; ++layer) {
        assert(!cudaMemset(src.data + kv_offset(layer, src.capacity), 1 + layer,
                           src.capacity * 512 * sizeof(BF)));
        assert(!cudaMemset(src.keys() + layer * src.capacity * 128, 11 + layer,
                           src.capacity * 128 * sizeof(BF)));
    }
    // Leave the live state and generated suffix different from the immutable prompt.
    uint32_t ids[n]{};
    assert(!cudaMemset(src.ws, 33, sizeof(Workspace)));
    std::memcpy(src.ids.get(), ids, sizeof(ids));
    src.exact = n;
    src.pos = n + 4;
    assert(nc_plan_checkpoints(src.lengths, SNAPSHOTS, 0, n));
    for (int i = 0; i < SNAPSHOTS; ++i)
        assert(!cudaMemset(src.saved + i, 1 + i, sizeof(Snapshot)));
    assert(nc_clone_prefix(e, 0, 1, n, n)); // unfinished
    src.ready = true;
    assert(nc_clone_prefix(e, 0, 1, 2 * WINDOW, n)); // skipped by prefill_span
    float ms = -1;
    assert(!nc_clone_prefix(e, 0, 1, n, n, &ms));
    assert(ms >= 0);
    assert(!dst.ready);
    size_t saved[SNAPSHOTS];
    assert(nc_checkpoints(e, 1, saved, SNAPSHOTS));
    for (int layer = 0; layer < 9; ++layer) {
        int kept = n - (layer == 8); // last draft pair depends on the next token
        auto *kv = dst.data + kv_offset(layer, dst.capacity);
        auto *keys = dst.keys() + layer * dst.capacity * 128;
        check_byte(kv + kept * 512 - 1, 1 + layer);
        check_byte(kv + kept * 512, 22);
        check_byte(keys + kept * 128 - 1, 11 + layer);
        check_byte(keys + kept * 128, 22);
    }
    // Exact replay takes the normal first-token path, without any weight access.
    int out;
    ids[3] = 9;
    assert(nc_part(e, 1, ids, n, 0, n, 1, nullptr, &out, 0, 0, VOCAB, 1, n));
    ids[3] = 0;
    for (size_t stop : {size_t(0), size_t(n - 1), size_t(n + 1)}) {
        auto *error = nc_part(e, 1, ids, n, 0, n, 1, nullptr, &out, 0, 0, VOCAB, 1, stop);
        assert(error && !std::strcmp(error, "invalid prefix boundary"));
    }
    assert(!nc_part(e, 1, ids, n, 0, n, 1, nullptr, &out, 0, 0, VOCAB, 1, n));
    assert(out == 0 && dst.ready && dst.pos == n);
    assert(!nc_checkpoints(e, 1, saved, SNAPSHOTS));
    assert(!std::memcmp(src.lengths, saved, sizeof(saved)));
    int tag = 1 + src.bank(n);
    check_byte(dst.ws->recurrent_state, tag);
    check_byte(dst.ws->history, tag);
    check_byte(dst.ws->last, tag);
    check_byte(dst.ws->logits, tag);
    check_byte(src.ws->recurrent_state, 33);
    assert(src.ready && src.pos == n + 4);
    // A shorter fork must discard stale exact and aligned snapshots.
    assert(!nc_clone_prefix(e, 0, 1, WINDOW, n));
    assert(dst.bank(n) < 0 && dst.bank(3 * WINDOW) < 0);
    assert(!snapshot(dst, WINDOW, true, false));
    check_byte(dst.ws->last, 1 + src.bank(WINDOW));
    nc_close(e);
    puts("Prefix copies and exact replay passed");
}
