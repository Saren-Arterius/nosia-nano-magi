#include "prefill.cuh"
#include <cassert>
#include <cstdio>

template <class T> T *allocate(size_t count) {
    T *ptr;
    assert(cudaMallocManaged(&ptr, count * sizeof(T)) == cudaSuccess);
    assert(cudaMemset(ptr, 0, count * sizeof(T)) == cudaSuccess);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    return ptr;
}

void check_fp4(int n) {
    constexpr int m = 256, k = 768;
    auto weights = allocate<BF>(m * k);
    auto inputs = allocate<BF>(n * k);
    auto output = allocate<BF>(n * m);
    auto data = allocate<uint8_t>(fp4_bytes(m, k) + fp4_bytes(n, k));
    auto tmp = allocate<uint8_t>(LT_WORKSPACE);
    // Exactly representable scales and products, including different scales
    // on either side of all 16-element, 64-element and 128-row boundaries.
    for (int i = 0; i < m; i++) {
        int c = (i * 43) % k;
        weights[i * k + c] = BF((i % 2 ? -6 : 6) * ldexpf(1.f, i % 7 - 8));
    }
    for (int t = 0; t < n; t++)
        for (int c = 0; c < k; c++)
            inputs[t * k + c] =
                BF((c % 16 == 0 ? 6 : (c % 7 - 3)) * ldexpf(1.f, (t * 13 + c / 16) % 8 - 3));
    auto a = pack_fp4<64>(weights, data, m, k);
    auto b = pack_fp4<4>(inputs, data + fp4_bytes(m, k), n, k);
    cublasLtHandle_t handle;
    assert(cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    assert(fp4_gemm(handle, tmp, a, b, output, m, n, k) == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < m; i++) {
        int c = (i * 43) % k;
        for (int t = 0; t < n; t++)
            assert(float(output[t * m + i]) ==
                   float(weights[i * k + c]) * float(inputs[t * k + c]));
    }
    assert(cublasLtDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    for (auto ptr : {weights, inputs, output})
        cudaFree(ptr);
    cudaFree(data);
    cudaFree(tmp);
}

template <bool Activate> void check_packing(int n, int k) {
    auto x = allocate<BF>(n * k), tmp = allocate<BF>(n * k);
    auto ref = allocate<uint8_t>(fp4_bytes(n, k));
    auto dst = allocate<uint8_t>(fp4_bytes(n, k));
    for (int i = 0; i < n * k; ++i) {
        int exponent = (i / 16 * 11 + i / 1024) % 18 - 14;
        x[i] = BF(i / 32 % 9 ? ldexpf(float((i * 13 + i / 11) % 127 - 63), exponent) : 0.f);
    }
    if constexpr (Activate)
        prompt_activation<<<n * k / 128, 128>>>(x, tmp);
    else {
        auto f = allocate<float>(n * k);
        cast_rows<<<n * k / 256, 256>>>(x, f, n * k);
        dynamic_mx<<<n * k / 128, 128>>>(f);
        cast_rows<<<n * k / 256, 256>>>(f, tmp, n * k);
        cudaFree(f);
    }
    pack_fp4<4>(tmp, ref, n, k);
    pack_fp4<4, true, Activate>(x, dst, n, k);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(ref, dst, fp4_bytes(n, k)));
    cudaFree(x);
    cudaFree(tmp);
    cudaFree(ref);
    cudaFree(dst);
}

void check_attention(int n) {
    auto kv = allocate<float>(n * 512), q = allocate<float>(n * 4096);
    auto ref = allocate<float>(n * 4096), actual = allocate<float>(n * 4096);
    auto p = allocate<Prompt>(1);
    for (int i = 0; i < n * 512; i++)
        kv[i] = float(BF(((i * 13 + i / 31) % 97 - 48) * 0.03125f));
    for (int i = 0; i < n * 4096; i++)
        q[i] = float(BF(((i * 23 + i / 71) % 73 - 36) * 0.03125f));
    attention<4><<<dim3(4, n), 256>>>(q, kv, ref, 1);
    cublasHandle_t handle;
    assert(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    Gemm gemm{handle, p, n};
    auto run = [&] {
        auto *query = p->result;
        cast_rows<<<n * 16, 256>>>(q, query, n * 4096);
        gemm.attend(query, kv, p->input);
        cast_rows<<<n * 16, 256>>>(p->input, actual, n * 4096);
    };
    run();
    assert(gemm.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < n * 4096; i++)
        assert(fabsf(actual[i] - ref[i]) <= 0.01f);
    // Future values must have no effect, even inside a score tile.
    int start = n / 2;
    for (int i = start * 512; i < n * 512; i++)
        kv[i] = 128.f;
    memcpy(ref, actual, sizeof(float) * 4096 * start);
    assert(cudaMemset(p->input, 0xff, sizeof(BF) * 4096 * n) == cudaSuccess);
    run();
    assert(gemm.status == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(ref, actual, sizeof(float) * 4096 * start));
    assert(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    for (auto ptr : {kv, q, ref, actual})
        cudaFree(ptr);
    cudaFree(p);
}

// Compare all scale selectors, adjacent nibbles and odd-sized groups against
// the original BF16 products on exactly representable inputs.
template <bool Second> void check_mxfp4() {
    constexpr int n = 21, rows = 128, cols = Second ? 4096 : 768;
    constexpr int inputs = Second ? 10 * n : n;
    auto routes = allocate<Route>(n);
    auto groups = allocate<Groups>(1);
    auto x = allocate<BF>(inputs * cols);
    auto data = allocate<uint8_t>(inputs * expert_pitch(cols));
    auto w = allocate<uint8_t>(10 * rows * cols / 2);
    auto scales = allocate<uint8_t>(10 * rows * cols / 32);
    auto expected = allocate<BF>(10 * n * rows);
    for (int i = 0; i < 10 * n; i++)
        routes[i / 10].id[i % 10] = (i + i / 10) % 10;
    for (int i = 0; i < inputs * cols; i++) {
        float factor = ldexpf(1, (i / 32 + i / cols) % 4 - 5);
        x[i] = BF((i % 32 == 0 ? 6 : (i * 13 + i / 11) % 7 - 3) * factor);
    }
    for (int i = 0; i < 10 * rows * cols / 2; i++)
        w[i] = uint8_t(i * 177 + i / 13);
    for (int i = 0; i < 10 * rows * cols / 32; i++)
        scales[i] = 119 + (i + i / 7) % 4;
    pack_experts<cols><<<10 * rows / 8, 256>>>(w, scales);
    group_routes<<<1, 512>>>(routes, groups, n);
    grouped_mv<Second>
        <<<dim3(2, group_limit(n)), 128>>>(w, scales, x, groups, expected, rows, cols);
    quant_expert<cols><<<inputs * cols / 256, 128>>>(x, data);
    if constexpr (Second) {
        auto compact = allocate<BF>(10 * n * rows);
        grouped_fp4<true>
            <<<dim3(2, group_limit(n)), 128>>>(w, scales, data, groups, compact, rows, cols);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(!memcmp(compact, expected, 10 * n * rows * sizeof(BF)));
    } else {
        auto ref = allocate<uint8_t>(10 * n * expert_pitch(rows));
        auto packed = allocate<uint8_t>(10 * n * expert_pitch(rows));
        quant_expert<rows><<<10 * n * rows / 256, 128>>>(expected, ref);
        grouped_fp4<false>
            <<<dim3(1, group_limit(n), 2), 128>>>(w, scales, data, groups, packed, rows, cols);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(!memcmp(packed, ref, 10 * n * expert_pitch(rows)));
    }
}

int main() {
    for (int n : {1, 129, 2016, 2047}) {
        check_packing<true>(n, 4096);
        check_packing<true>(n, 12288);
        check_packing<false>(n, 4096);
    }
    check_mxfp4<false>();
    check_mxfp4<true>();
    for (int n : {1, 31, 129, 2016, 2047})
        check_fp4(n);
    for (int n : {1, 133, 2047})
        check_attention(n);
    puts("Prompt OK: NVFP4 scales and cuBLASLt");
}
