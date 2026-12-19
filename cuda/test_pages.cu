// Standalone VMM test on GB10; the largest allocation here covers three tiles.
#include "ops.cuh"
#include "pages.cuh"
#include <cassert>
#include <cstdio>

static void check(const char *error) {
    if (error) {
        fprintf(stderr, "%s\n", error);
        std::abort();
    }
}

__global__ void store_last(BF *input, int row, uint16_t tag) {
    int layer = threadIdx.x;
    reinterpret_cast<uint16_t *>(input)[kv_offset(layer, CONTEXT, row) + 511] = tag + layer;
    auto *keys = input + kv_offset(9, CONTEXT);
    reinterpret_cast<uint16_t *>(keys)[(size_t(layer) * CONTEXT + row) * 128 + 127] =
        tag + 10 + layer;
}

static void verify(BF *base, int row, uint16_t tag) {
    BF *keys = base + kv_offset(9, CONTEXT);
    for (int layer = 0; layer < 9; ++layer) {
        uint16_t value = 0;
        assert(!cudaMemcpy(&value, base + kv_offset(layer, CONTEXT, row) + 511, sizeof(value),
                           cudaMemcpyDeviceToHost));
        assert(value == tag + layer);
        auto *key = keys + (size_t(layer) * CONTEXT + row) * 128;
        assert(!cudaMemcpy(&value, key + 127, sizeof(value), cudaMemcpyDeviceToHost));
        assert(value == tag + 10 + layer);
    }
}

int main() {
    static_assert(CONTEXT == 1048576);
    static_assert(kv_offset(8, CONTEXT) == (1ULL << 32));
    static_assert(PagedCache::bytes == 12079595520ULL);
    assert(!cudaSetDevice(0));
    assert(!cudaFree(nullptr));
    PagedCache a, b;
    check(a.open());
    check(b.open());
    auto *base = a.data();
    const int tile = a.tile();
    assert(base && base != b.data() && CONTEXT % tile == 0);
    assert(a.mapped() == 0 && a.grow(CONTEXT + 1) && a.grow(-1));
    check(a.grow(1));
    check(b.grow(tile));
    assert(a.mapped() == tile && b.mapped() == tile);
    store_last<<<1, 9>>>(base, tile - 1, 51);
    store_last<<<1, 9>>>(b.data(), tile - 1, 99);
    verify(base, tile - 1, 51);
    verify(b.data(), tile - 1, 99);
    // Fail after one completely new tile and seven individual planes.
    a.fail_create_at = 18 + 25;
    assert(a.grow(2 * tile + 1));
    assert(a.data() == base && a.mapped() == tile);
    verify(base, tile - 1, 51);
    check(a.grow(2 * tile + 1));
    assert(a.data() == base && a.mapped() == 3 * tile);
    verify(base, tile - 1, 51);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    store_last<<<1, 9>>>(base, 2 * tile, 42);
    assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
    assert(!cudaGraphInstantiate(&exec, graph, 0));
    assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
    verify(base, 2 * tile, 42);
    check(a.trim(1));
    assert(a.mapped() == tile && a.data() == base);
    check(a.grow(3 * tile));
    assert(!cudaGraphLaunch(exec, cudaStreamPerThread));
    verify(base, 2 * tile, 42);
    assert(!cudaGraphExecDestroy(exec));
    assert(!cudaGraphDestroy(graph));
    check(a.trim(0));
    assert(a.data() == base && !a.mapped());
    // Exercise the final row of every plane without committing the middle 11 GiB.
    check(a.test_tail(true));
    store_last<<<1, 9>>>(base, CONTEXT - 1, 125);
    verify(base, CONTEXT - 1, 125);
    check(a.test_tail(false));
    check(a.grow(1));
    store_last<<<1, 9>>>(base, 0, 7);
    verify(base, 0, 7);
    verify(b.data(), tile - 1, 99);
    check(a.trim(0));
    check(b.trim(0));
    // Both the access grant and the rollback fail. The new plane still
    // owns memory until a full reset retries the unmap.
    check(a.grow(1));
    const size_t tile_bytes = size_t(tile) * 9 * 640 * sizeof(BF);
    a.fail_access = true;
    a.fail_unmap_at = 18;
    assert(a.grow(2 * tile));
    assert(a.mapped_bytes() == tile_bytes + size_t(tile) * 512 * sizeof(BF));
    assert(a.grow(1));
    check(a.trim(0));
    assert(!a.mapped_bytes());
    check(a.grow(2 * tile));
    a.fail_unmap_at = 34;
    assert(a.trim(tile));
    assert(a.mapped_bytes() == 2 * tile_bytes - size_t(tile) * 128 * sizeof(BF));
    assert(a.grow(tile));
    check(a.trim(0));
    check(a.grow(1));
    assert(a.data() == base && a.mapped_bytes() == tile_bytes);
    check(a.trim(0));
    printf("VMM: %d rows per tile, %zu bytes virtual per session; rollback, isolation, "
           "graph replay, trim and position %d OK\n",
           tile, PagedCache::bytes, CONTEXT - 1);
}
