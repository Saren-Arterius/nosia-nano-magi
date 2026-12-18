#include "ops.cuh"
#include <cassert>
#include <cstdio>

static_assert(kv_offset(8, 524288) == (size_t(1) << 31));
static_assert(kv_offset(8, 524288, 524287) + 512 == 9ULL * 524288 * 512);

template <class T> T *alloc(size_t count) {
    T *ptr;
    assert(!cudaMallocManaged(&ptr, count * sizeof(T)));
    return ptr;
}

template <class Fn> double time_us(Fn launch) {
    cudaEvent_t a, b;
    assert(!cudaEventCreate(&a));
    assert(!cudaEventCreate(&b));
    launch();
    assert(!cudaEventRecord(a));
    for (int i = 0; i < 100; i++)
        launch();
    assert(!cudaEventRecord(b));
    assert(!cudaEventSynchronize(b));
    float ms;
    assert(!cudaEventElapsedTime(&ms, a, b));
    assert(!cudaEventDestroy(a));
    assert(!cudaEventDestroy(b));
    return ms * 10;
}

int main() {
    constexpr int n = SLOTS, length = 16384;
    auto *kv = alloc<BF>(n * length * 512);
    auto *q = alloc<float>(n * 4096);
    auto *ref = alloc<float>(n * 4096), *got = alloc<float>(n * 4096);
    auto *idx = alloc<int>(n * WINDOW), *position = alloc<int>(1);
    auto *scores = alloc<float>(n * 16 * WINDOW);
    auto *lanes = alloc<Lane>(n);
    for (int i = 0; i < n * length * 512; i++)
        kv[i] = BF(((i * 19 + i / 31) % 239 - 119) * 0.0071f);
    for (int i = 0; i < n * WINDOW; i++)
        idx[i] = (i % WINDOW) * 8 + (i / 53 + i / WINDOW) % 8;
    for (int i = 0; i < n * 4096; i++)
        q[i] = float(BF(((i * 17 + i / 23) % 79 - 39) * 0.0167f));
    for (int i = 0; i < n; i++)
        lanes[i] = {nullptr,    nullptr, kv + i * length * 512, nullptr, nullptr, length,
                    length - 1, 0};
    for (int width : {1, 2, 4, 8}) {
        auto base = time_us(
            [&] { attention<<<dim3(16, width), 256>>>(q, kv, ref, 1, nullptr, idx, lanes); });
        auto next =
            time_us([&] { decode_attention(q, kv, got, scores, width, 1, nullptr, idx, lanes); });
        assert(!memcmp(ref, got, width * 4096 * sizeof(float)));
        printf("width %d bitwise equal: v7 %.1f us vs %.1f us\n", width, base, next);
    }
    // The device-side position changes during speculation. Include steps
    // crossing the dense/sparse boundary and independent ragged sessions.
    for (int pos : {0, 29, 249, WINDOW - 3, length - n}) {
        *position = pos;
        attention<<<dim3(16, n), 256>>>(q, kv, ref, 1, position, idx);
        decode_attention(q, kv, got, scores, n, 1, position, idx);
        assert(!cudaDeviceSynchronize());
        assert(!memcmp(ref, got, n * 4096 * sizeof(float)));
    }
    int positions[n] = {0, 255, 256, WINDOW - 2, WINDOW - 1, WINDOW, length - 1, 31};
    for (int i = 0; i < n; i++) {
        lanes[i].position = positions[i];
        if (positions[i] == WINDOW)
            for (int j = 0; j < WINDOW; j++)
                idx[i * WINDOW + j] = j + 1;
    }
    attention<<<dim3(16, n), 256>>>(q, kv, ref, 1, nullptr, idx, lanes);
    decode_attention(q, kv, got, scores, n, 1, nullptr, idx, lanes);
    assert(!cudaDeviceSynchronize());
    assert(!memcmp(ref, got, n * 4096 * sizeof(float)));
    assert(!cudaFree(scores));
    assert(!cudaFree(q));
    assert(!cudaFree(kv));
    assert(!cudaFree(idx));
    assert(!cudaFree(position));
    assert(!cudaFree(ref));
    assert(!cudaFree(got));
    assert(!cudaFree(lanes));
}
