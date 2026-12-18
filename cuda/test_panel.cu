#include "prefill.cuh"
#include <cassert>
#include <cstdio>

// Each lane of a tensor core reads four words, one per 32-column MX group.
template <int Cols> void check_panel() {
    uint8_t *weights, *scales;
    constexpr int rows = 24, size = rows * Cols / 2;
    assert(!cudaMallocManaged(&weights, size));
    assert(!cudaMallocManaged(&scales, size / 16));
    auto byte = [](int i) { return uint8_t(i * 43 + i / 17); };
    for (int i = 0; i < size; i++)
        weights[i] = byte(i);
    for (int i = 0; i < size / 16; i++)
        scales[i] = byte(i);
    pack_experts<Cols><<<rows / 8, 256>>>(weights, scales);
    assert(!cudaDeviceSynchronize());
    for (int r = 0; r < rows; r++)
        for (int k = 0; k < Cols / 2; k++) {
            int stripe = (r / 8 * (Cols / 128) + k / 64) * 8 + r % 8;
            int word = k / 4 % 16;
            int mma = (word % 4) * 4 + word / 4;
            assert(weights[stripe * 64 + mma * 4 + k % 4] == byte(r * (Cols / 2) + k));
            assert(scales[stripe * 4 + word / 4] == byte(r * (Cols / 32) + k / 16));
        }
    assert(!cudaFree(weights));
    assert(!cudaFree(scales));
}

int main() {
    check_panel<768>();
    check_panel<4096>();
    puts("Expert panels OK: exact word and scale placement for W1 and W2");
}
