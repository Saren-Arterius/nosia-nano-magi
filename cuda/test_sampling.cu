#include "sampling.cuh"
#include <cassert>
#include <cstdio>

// Each block row uses the same logits with an independent sample position.
template <bool Last>
__global__ void choose(const float *logits, sampling::Candidate *scratch, int *out,
                       sampling::Options options, int offset, bool mask) {
    int row = blockIdx.y;
    sampling::draw<Last>(options, offset + row, mask, logits,
                         scratch + row * sampling::blocks, out + row);
}

int main() {
    constexpr int n = 2048;
    float *scores;
    sampling::Candidate *scratch;
    int *out;
    assert(cudaMallocManaged(&scores, VOCAB * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&scratch, n * sampling::blocks * sizeof(*scratch)) == cudaSuccess);
    assert(cudaMallocManaged(&out, n * sizeof(int)) == cudaSuccess);
    std::fill_n(scores, VOCAB, -200.f);
    scores[2] = logf(3.f);
    scores[VOCAB - 1] = 0.f;
    auto run = [&](float t, uint64_t seed, int start, bool mask = false, int initial = 2) {
        std::fill_n(out, n, initial);
        sampling::Options options{seed, t, 100};
        choose<false><<<dim3(sampling::blocks, n), 256>>>(scores, scratch, out, options, start, mask);
        choose<true><<<dim3(1, n), 256>>>(scores, scratch, out, options, start, mask);
        assert(cudaDeviceSynchronize() == cudaSuccess);
    };
    for (float t : {0.5f, 0.7f, 1.f, 2.f}) {
        run(t, 123, 100);
        int hits = std::count(out, out + n, 2);
        assert(hits + std::count(out, out + n, VOCAB - 1) == n);
        float expected = 1.f / (1.f + expf(-scores[2] / t));
        std::printf("temperature %.1f: %.4f, expected %.4f\n", t, float(hits) / n, expected);
        assert(fabsf(float(hits) / n - expected) < 0.04f);
    }
    int replay[n];
    std::copy_n(out, n, replay);
    run(2, 123, 101);
    assert(std::equal(out, out + n - 1, replay + 1));
    run(2, 124, 100);
    assert(!std::equal(out, out + n, replay));
    run(2, 124, 100, true);
    assert(std::count(out, out + n, VOCAB - 1) == n);
    run(0, 123, 100, false, 77);
    assert(std::count(out, out + n, 77) == n);
    run(1, 123, 100, false, -2);
    assert(std::count(out, out + n, -2) == n);
    scores[300] = NAN;
    run(1, 123, 100);
    assert(std::count(out, out + n, -1) == n);
    assert(scores[2] == logf(3.f) && scores[VOCAB - 1] == 0.f);
    // At very low temperatures equal top logits must still split evenly.
    scores[300] = -200.f;
    scores[2] = scores[VOCAB - 1] = 1.f;
    run(1e-10f, 123, 100);
    float fraction = float(std::count(out, out + n, 2)) / n;
    std::printf("Equal logits, temperature 1e-10: %.4f, expected 0.5000\n", fraction);
    assert(fabsf(fraction - 0.5f) < 0.04f);
    cudaFree(out);
    cudaFree(scratch);
    cudaFree(scores);
    std::puts("Temperature, seeded replay, EOS mask, greedy and error handling passed");
}
