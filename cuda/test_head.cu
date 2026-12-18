#include "head.cuh"
#include <cassert>
#include <cstdio>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        auto rc = (expr);                                                                          \
        if (rc) {                                                                                  \
            std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));                                  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

int main() {
    float *scores, *hidden;
    BF *weight;
    int *ids, *bad, *winner;
    constexpr int n = 3;
    CHECK(cudaMallocManaged(&scores, n * VOCAB * sizeof(float)));
    CHECK(cudaMallocManaged(&hidden, n * D * sizeof(float)));
    CHECK(cudaMallocManaged(&weight, size_t(VOCAB) * D * sizeof(BF)));
    CHECK(cudaMallocManaged(&ids, n * head::count * sizeof(int)));
    CHECK(cudaMallocManaged(&winner, n * sizeof(int)));
    CHECK(cudaMallocManaged(&bad, n * sizeof(int)));
    CHECK(cudaMemset(weight, 0, size_t(VOCAB) * D * sizeof(BF)));
    CHECK(cudaMemset(hidden, 0, n * D * sizeof(float)));
    CHECK(cudaMemset(bad, 0, n * sizeof(int)));
    CHECK(cudaMemset(scores, 0, n * VOCAB * sizeof(float)));
    CHECK(cudaDeviceSynchronize());
    // The highest approximate candidate loses to the runner-up from the same
    // bucket. A third, excluded one cannot win on its approximate score.
    for (int i = 0; i < n; ++i) {
        int token = i == 0 ? 2 : 130 + i;
        hidden[i * D + i] = 1.f;
        for (int j = 0; j < 3; j++) {
            int id = token + j * head::buckets;
            scores[i * VOCAB + id] = 15.f - j;
            weight[id * D + i] = BF((i == 0 ? 4.f : 0.f) + (j == 0 ? 1.f : 2.f));
        }
    }
    head::select<<<dim3(head::buckets / 128, n), 128>>>(scores, ids, bad);
    head::rescore<<<dim3(head::count / 8, n), 256>>>(weight, hidden, scores, ids);
    head::choose<<<n, 256>>>(scores, ids, bad, winner, nullptr, nullptr, nullptr);
    CHECK(cudaDeviceSynchronize());
    assert(winner[0] == 2 + head::buckets && winner[1] == 131 + head::buckets &&
           winner[2] == 132 + head::buckets);
    int *start, *allow;
    CHECK(cudaMallocManaged(&start, sizeof(int)));
    CHECK(cudaMallocManaged(&allow, sizeof(int)));
    *start = 18;
    *allow = 20;
    scores[2] = 30;
    bad[2] = 1;
    head::choose<<<n, 256>>>(scores, ids, bad, winner, start, allow, nullptr);
    CHECK(cudaDeviceSynchronize());
    assert(winner[0] == 2 + head::buckets && winner[2] == -2);
    *start = 20;
    scores[130 + 1 + VOCAB] = NAN;
    head::choose<<<n, 256>>>(scores, ids, bad, winner, start, allow, nullptr);
    CHECK(cudaDeviceSynchronize());
    assert(winner[0] == 2 && winner[1] == -1);
    for (void *p : std::vector<void *>{scores, hidden, weight, ids, bad, winner, start, allow})
        CHECK(cudaFree(p));
    std::puts("Head OK: BF16 rescoring, causal EOS, collision, non-finite and routing errors");
}
