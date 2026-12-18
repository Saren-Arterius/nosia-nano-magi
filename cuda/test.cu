#include "ops.cuh"
#include <cassert>
#include <cstdio>

// Small, model-free fixtures. Build separately so no 60 GB allocation is
// required to check the recurrent update, routing, and the packed layout.
template <class T> T *buffer(size_t n) {
    T *p;
    assert(cudaMallocManaged(&p, n * sizeof(T)) == cudaSuccess);
    std::fill_n(p, n, T{});
    return p;
}
void sync_gpu() { assert(cudaDeviceSynchronize() == cudaSuccess); }

// Replicate the warp's FMA order and reduction tree for four independent inputs.
void check_matvec(int cols) {
    constexpr int rows = 8;
    auto w = buffer<BF>(rows * cols);
    auto x = buffer<float>(4 * cols), y = buffer<float>(4 * rows);
    for (int i = 0; i < rows * cols; i++)
        w[i] = BF((i % 113 - 56) * 0.016f);
    for (int i = 0; i < 4 * cols; i++)
        x[i] = (i % 239 - 119) * 0.027f;
    matvec<true><<<dim3(1, 4), 256>>>(w, x, y, rows, cols);
    sync_gpu();
    for (int r = 0; r < 4 * rows; r++) {
        float lanes[32] = {};
        for (int i = 0; i < cols; i++) {
            auto &acc = lanes[i / 8 % 32];
            acc = fmaf(float(w[r % rows * cols + i]), x[r / rows * cols + i], acc);
        }
        for (int d = 16; d; d /= 2)
            for (int i = 0; i < d; i++)
                lanes[i] += lanes[i + d];
        assert(y[r] == lanes[0]);
    }
}

void checkpoint_rows() {
    // The test driver supplies actual checkpoint rows and an input embedding.
    auto weights = buffer<BF>(8 * 3072), input = buffer<BF>(3072);
    auto packed = buffer<uint8_t>(8 * 384), scales = buffer<uint8_t>(8 * 24);
    assert(fread(weights, sizeof(BF), 8 * 3072, stdin) == 8 * 3072);
    assert(fread(input, sizeof(BF), 3072, stdin) == 3072);
    assert(fread(packed, 1, 8 * 384, stdin) == 8 * 384);
    assert(fread(scales, 1, 8 * 24, stdin) == 8 * 24);
    auto x = buffer<float>(3072), y = buffer<float>(8);
    for (int i = 0; i < 3072; i++)
        x[i] = float(input[i]);
    matvec<true><<<1, 256>>>(weights, x, y, 8, 3072);
    sync_gpu();
    for (int r = 0; r < 8; r++) {
        double ref = 0;
        for (int i = 0; i < 3072; i++)
            ref += double(float(weights[r * 3072 + i])) * x[i];
        assert(fabs(ref - y[r]) < 1e-8 + 1e-4 * fabs(ref));
    }
    auto route = buffer<Route>(1);
    auto panel = buffer<uint8_t>(8 * 384), factors = buffer<uint8_t>(8 * 24);
    memcpy(panel, packed, 8 * 384);
    memcpy(factors, scales, 8 * 24);
    pack_experts<768><<<1, 256>>>(panel, factors);
    expert_mv<false><<<1, 256>>>(panel, factors, x, route, y, 8, 768);
    sync_gpu();
    const double lut[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    for (int r = 0; r < 8; r++) {
        double ref = 0;
        for (int i = 0; i < 768; i++) {
            int code = packed[r * 384 + i / 2] >> (4 * (i % 2));
            double w = ldexp(lut[code & 7], int(scales[r * 24 + i / 32]) - 127);
            ref += (code & 8 ? -w : w) * x[i];
        }
        assert(fabs(ref - y[r]) < 1e-9 + 0.004 * fabs(ref));
    }
    puts("Checkpoint OK: 8 BF16 + 8 MXFP4 rows vs CPU FP64");
}

int main(int argc, char **) {
    for (int cols : {768, 1536, 3072, 4096, 12288})
        check_matvec(cols);
    auto scores = buffer<float>(512), bias = buffer<float>(512);
    auto route = buffer<Route>(1);
    bias[42] = 2;
    scores[16] = logf(3);
    auto invalid = buffer<int>(1);
    top10<<<1, 512>>>(scores, bias, route, invalid);
    sync_gpu();
    assert(route->id[0] == 42 && route->id[1] == 16 && route->id[9] == 7);
    assert(fabsf(route->weight[0] - 3.16f * 0.5f / 5.25f) < 1e-5f);
    assert(!*invalid);
    std::fill_n(scores, 512, NAN);
    std::fill_n(route->id, 10, -1);
    top10<<<1, 512>>>(scores, bias, route, invalid);
    sync_gpu();
    assert(*invalid);
    for (int id : route->id)
        assert(id >= 0 && id < 512);
    *invalid = 0;
    std::fill_n(scores, 512, -1000.f);
    top10<<<1, 512>>>(scores, bias, route, invalid);
    sync_gpu();
    assert(*invalid);
    auto verify_scores = buffer<float>(4 * 512);
    auto verify_routes = buffer<Route>(4);
    auto errors = buffer<int>(4);
    verify_scores[2 * 512 + 17] = NAN;
    top10<<<4, 512>>>(verify_scores, bias, verify_routes, errors, true);
    sync_gpu();
    assert(!errors[0] && !errors[1] && errors[2] && !errors[3]);
    auto packed = buffer<unsigned char>(10 * 8 * 384), scales = buffer<unsigned char>(10 * 8 * 24);
    auto x = buffer<float>(768), y = buffer<float>(80);
    for (int i = 0; i < 10; i++)
        route->id[i] = 9 - i;
    std::fill_n(scales, 10 * 8 * 24, 127);
    packed[9 * 8 * 384] = 0xb7; // [+6, -1.5], low nibble first
    packed[9 * 8 * 384 + 16] = 0x21;
    scales[9 * 8 * 24 + 1] = 128;
    x[0] = 1;
    x[1] = 2;
    x[32] = 3;
    x[33] = 4;
    pack_experts<768><<<10, 256>>>(packed, scales);
    expert_mv<false><<<dim3(1, 10), 256>>>(packed, scales, x, route, y, 8, 768);
    sync_gpu();
    assert(y[0] == 14 && y[1] == 0 && y[8] == 0);

    auto q = buffer<float>(3072), k = buffer<float>(9216), v = buffer<float>(4608);
    auto dt = buffer<float>(24), beta = buffer<float>(72);
    auto a = buffer<BF>(24), b = buffer<BF>(24);
    auto state = buffer<float>(24 * 64 * 128), out = buffer<float>(1536);
    q[0] = k[0] = k[128] = k[256] = 1;
    v[0] = 2;
    v[64] = 4;
    v[128] = 6;
    state[0] = 8;
    // decay .5 then 3 updates towards 2, 4 and 6: 4 -> 3 -> 3.5 -> 4.75
    recurrent<<<dim3(8, 24), 256>>>(q, k, v, dt, beta, a, b, state, out);
    sync_gpu();
    assert(fabsf(state[0] - 4.75f) < 1e-4f && fabsf(out[0] - 4.75f / sqrtf(128.f)) < 0.002f);
    auto kv = buffer<float>(2 * 512), att = buffer<float>(4096), query = buffer<float>(4096);
    kv[256] = 3;
    kv[512 + 256] = 7;
    attention<<<16, 256>>>(query, kv, att, 2);
    sync_gpu();
    assert(att[0] == 5 && att[256] == 5 && att[1] == 0);
    puts("CUDA OK: top10, MXFP4, GDP, MQA");
    if (argc == 2)
        checkpoint_rows();
}
