#include "route_tiles.cuh"
#include "gate_packing.cuh"
#include <cassert>
#include <cstdio>

#ifdef NDEBUG
#error "requires assertions"
#endif

static_assert(route_tiles::mode(1023) == 0 && route_tiles::mode(1024) == 1);
static_assert(route_tiles::mode(2047) == 1 && route_tiles::mode(2048) == 2);
static_assert(route_tiles::mode(4096) == 2);
static_assert(gate_packing::mode(255) == 0 && gate_packing::mode(256) == 3);
static_assert(gate_packing::mode(1024) == 4);
static_assert(gate_packing::mode(2048) == 3 && gate_packing::mode(4096) == 2);

template <typename T> T *allocate(int count) {
    T *d;
    assert(!cudaMallocManaged(&d, sizeof(T) * count));
    return d;
}

int main() {
    auto *streams = allocate<float>(8 * 3 * D);
    auto *ref = allocate<float>(8 * 2 * D);
    auto *out = allocate<float>(8 * 2 * D);
    auto *weights = allocate<BF>(2 * D + 6);
    auto *read = weights + 2 * D;
    for (int i = 0; i < 2 * D + 6; ++i)
        weights[i] = BF((i % 73 - 36) * 0.071f);
    for (int n = 1; n <= 8; ++n) {
        for (bool mx : {false, true}) {
            cudaGraph_t graph;
            cudaGraphExec_t replay;
            assert(!cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            norm_pair<<<dim3(n, 2), 256>>>(streams, read, weights, out, mx, read + 3, weights + D,
                                           out + n * D);
            assert(!cudaGetLastError());
            assert(!cudaStreamEndCapture(cudaStreamPerThread, &graph));
            assert(!cudaGraphInstantiate(&replay, graph, 0));
            assert(!cudaGraphDestroy(graph));
            for (int pass = 0; pass < 3; ++pass) {
                for (int i = 0; i < 3 * n * D; ++i) {
                    unsigned word = (i + 731u * pass) * 2654435761u;
                    word ^= word >> 13;
                    float x = pass ? (int(word % 7103) - 3551) / 123.f : (i % 2 ? 0.f : -0.f);
                    if (pass == 2)
                        x = ldexpf(x, i / 32 % 31 - 15);
                    streams[i] = float(BF(x));
                }
                assert(!cudaMemset(ref, 0xa5, 16 * D * sizeof(float)));
                assert(!cudaMemset(out, 0xa5, 16 * D * sizeof(float)));
                if (mx)
                    norm<D, true><<<n, 256>>>(streams, read, weights, ref);
                else
                    norm<D><<<n, 256>>>(streams, read, weights, ref);
                norm<D><<<n, 256>>>(streams, read + 3, weights + D, ref + n * D);
                assert(!cudaGraphLaunch(replay, cudaStreamPerThread));
                assert(!cudaDeviceSynchronize());
                assert(!memcmp(ref, out, 16 * D * sizeof(float)));
            }
            assert(!cudaGraphExecDestroy(replay));
        }
    }
    assert(!cudaFree(ref));
    assert(!cudaFree(out));
    assert(!cudaFree(weights));
    assert(!cudaFree(streams));
    puts("Dual normalization: 48 graph replays exact including BF16 shortcut and guards");
}
