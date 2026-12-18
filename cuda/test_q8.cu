#include "q8.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

constexpr int max_batch = 8;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <class T> T *buffer(int n) {
    T *p;
    check(cudaMallocManaged(&p, size_t(n) * sizeof(T)));
    return p;
}

void expect(const char *name, int i, double got, double ref, double tolerance = 0) {
    if (!(std::abs(got - ref) <= tolerance)) {
        fprintf(stderr, "%s[%d]: got %.10g, expected %.10g +/- %.3g\n", name, i, got, ref,
                tolerance);
        std::exit(1);
    }
}

// Reproduce the verifier's original FP32 scale and order of operations.
// The FP64 oracle below permits small differences; this test permits none.
float ordered_dot(const int8_t *w, const float *ws, const int8_t *x, const float *xs, int cols) {
    float lanes[32] = {};
    for (int i = 0; i < cols; i += 16) {
        int dot = 0;
        for (int j = 0; j < 16; j++)
            dot += int(w[i + j]) * int(x[i + j]);
        float &acc = lanes[(i / 16) % 32];
        acc = fmaf(float(dot), ws[i / 64] * xs[i / 64], acc);
    }
    for (int d = 16; d; d /= 2)
        for (int i = 0; i < d; i++)
            lanes[i] += lanes[i + d];
    return lanes[0];
}

template <class T>
void check_quant(const char *name, const T *src, const int8_t *q, const float *scales, int n) {
    for (int i = 0; i < n; i += 64) {
        float peak = 0;
        for (int j = i; j < i + 64; j++)
            peak = std::max(peak, std::abs(float(src[j])));
        float scale = peak / 127.f;
        expect("scale", i / 64, scales[i / 64], scale);
        for (int j = i; j < i + 64; j++) {
            float value = scale ? std::nearbyint(float(src[j]) / scale) : 0.f;
            expect(name, j, q[j], std::clamp(value, -127.f, 127.f));
        }
    }
}

template <int Batch>
void check_batch(const int8_t *qw, const BF *peaks, const int8_t *qx, const float *xs,
                 const float *full, const float *rounded, int rows, int cols, cudaStream_t stream) {
    float *fp32 = buffer<float>(Batch * rows), *bf16 = buffer<float>(Batch * rows);
    std::fill_n(fp32, Batch * rows, NAN);
    std::fill_n(bf16, Batch * rows, NAN);
    gemv_q8<true, Batch>(qw, peaks, qx, xs, fp32, rows, cols, stream);
    gemv_q8<false, Batch>(qw, peaks, qx, xs, bf16, rows, cols, stream);
    check(cudaStreamSynchronize(stream));
    for (int i = 0; i < Batch * rows; i++) {
        if (std::memcmp(fp32 + i, full + i, sizeof(float)) ||
            std::memcmp(bf16 + i, rounded + i, sizeof(float))) {
            fprintf(stderr, "width %d batch %d input %d row %d: FP32 %a vs %a, BF16 %a vs %a\n",
                    cols, Batch, i / rows, i % rows, fp32[i], full[i], bf16[i], rounded[i]);
            std::exit(1);
        }
    }
    if (cols == D) {
        // The drafter gathers discontiguous vocabulary rows with repeated padding.
        const int count = std::min(rows, 128);
        auto ids = buffer<uint32_t>(count);
        for (int i = 0; i < count; i++)
            ids[i] = i % 5 ? (i * 769) % rows : 0;
        ids[1] = rows - 1;
        std::fill_n(fp32, Batch * count, NAN);
        std::fill_n(bf16, Batch * count, NAN);
        q8::gemv<true, D, Batch, true>
            <<<count / 4, 128, 0, stream>>>(qw, peaks, qx, xs, fp32, count, cols, ids);
        q8::gemv<false, D, Batch, true>
            <<<count / 4, 128, 0, stream>>>(qw, peaks, qx, xs, bf16, count, cols, ids);
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < Batch * count; i++) {
            int ref = i / count * rows + ids[i % count];
            if (std::memcmp(fp32 + i, full + ref, sizeof(float)) ||
                std::memcmp(bf16 + i, rounded + ref, sizeof(float))) {
                fprintf(stderr, "gather batch %d input %d row %d mismatch\n", Batch, i / count,
                        i % count);
                std::exit(1);
            }
        }
        check(cudaFree(ids));
    }
    check(cudaFree(fp32));
    check(cudaFree(bf16));
    if constexpr (Batch < max_batch)
        check_batch<Batch + 1>(qw, peaks, qx, xs, full, rounded, rows, cols, stream);
}

void test_width(int cols, cudaStream_t stream) {
    // Exercise the 32-, 128- and 256-thread paths, including a full GDP key matrix.
    int rows = cols == D ? K : cols == 768 ? 512 : 24;
    int n = rows * cols, inputs = max_batch * cols;
    BF *w = buffer<BF>(n);
    float *x = buffer<float>(inputs);
    int8_t *qw = buffer<int8_t>(n), *qx = buffer<int8_t>(inputs);
    auto peaks = buffer<BF>(n / 64);
    float *ws = buffer<float>(n / 64), *xs = buffer<float>(inputs / 64);
    float *full = buffer<float>(max_batch * rows), *rounded = buffer<float>(max_batch * rows);
    // Missing writes must be visible even for all-zero blocks.
    std::fill_n(qw, n, -128);
    std::fill_n(qx, inputs, -128);
    std::fill_n(peaks, n / 64, BF(-1.f));
    std::fill_n(xs, inputs / 64, -1.f);

    std::mt19937 rng(42);
    auto sample = [&]() { return (int(rng() % 20001) - 10000) / 10000.f; };
    for (int i = 0; i < cols; i++) {
        int b = i / 64;
        x[i] = b < 2 ? 0.f : sample() * (1 + b % 5);
        for (int r = 0; r < rows; r++)
            w[r * cols + i] = BF(r < 2 || (b + r) % 7 == 0 ? 0.f : sample() * (1 + r % 3));
    }
    // Row 0 is zero. Row 1 isolates signed halfway cases with exact power-of-two scales.
    x[0] = -127.f / 128;
    x[1] = 2.5f / 128;
    x[2] = -3.5f / 128;
    w[cols] = BF(127.f / 64);
    w[cols + 1] = BF(-2.5f / 64);
    w[cols + 2] = BF(3.5f / 64);
    // A subnormal scale can round down enough to push a quotient past 127.
    std::fill_n(x + 128, 64, 0.f);
    x[128] = 0x1.4p-142f;
    x[129] = -x[128];
    // Distinct values and scale ranges expose incorrect strides in either packed buffer.
    for (int i = 0; i < cols; i++) {
        x[cols + i] = sample() / 16;
        x[2 * cols + i] = (i / 64) % 2 ? 0.f : sample();
        x[3 * cols + i] = sample() * 16;
    }
    for (int b = 4; b < max_batch; b++)
        for (int i = 0; i < cols; i++)
            x[b * cols + i] = sample() * (1 << (b - 4));

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    pack_q8(w, qw, peaks, n, stream);
    quant_q8(x, qx, xs, inputs, stream);
    for (int b = 0; b < max_batch; b++) {
        int offset = b * cols;
        gemv_q8<true>(qw, peaks, qx + offset, xs + offset / 64, full + b * rows, rows, cols,
                      stream);
        gemv_q8(qw, peaks, qx + offset, xs + offset / 64, rounded + b * rows, rows, cols, stream);
    }
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));

    for (int i = 0; i < n / 64; i++)
        ws[i] = float(peaks[i]) / 127.f;
    check_quant("weight", w, qw, ws, n);
    check_quant("activation", x, qx, xs, inputs);
    for (int b = 0; b < max_batch; b++) {
        for (int r = 0; r < rows; r++) {
            float ref = ordered_dot(qw + r * cols, ws + r * cols / 64, qx + b * cols,
                                    xs + b * cols / 64, cols);
            expect("ordered FP32", b * rows + r, full[b * rows + r], ref);
            expect("ordered BF16", b * rows + r, rounded[b * rows + r], float(BF(ref)));
        }
    }
    check_batch<1>(qw, peaks, qx, xs, full, rounded, rows, cols, stream);
    // Use the independently verified bytes and scales for a scalar CPU dot per block.
    for (int r = 0; r < rows; r++) {
        double ref = 0, magnitude = 0;
        for (int i = 0; i < cols; i += 64) {
            int offset = r * cols + i, dot = 0;
            for (int j = 0; j < 64; j++)
                dot += int(qw[offset + j]) * int(qx[i + j]);
            double term = dot * double(ws[offset / 64]) * xs[i / 64];
            ref += term;
            magnitude += std::abs(term);
        }
        expect("FP32", r, full[r], ref, r < 2 ? 0 : 2e-6 * magnitude);
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    void *buffers[] = {w, x, qw, qx, peaks, ws, xs, full, rounded};
    for (void *p : buffers)
        check(cudaFree(p));
}

int main() {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int cols : {768, 1536, 3072, 4096, 6144, 12288})
        test_width(cols, stream);
    check(cudaStreamDestroy(stream));
    puts("CUDA OK: Q8 weights, activations, FP32 and BF16 GEMV vs CPU, bitwise batches 1-8 "
         "at all six widths and gathered rows at width 3072");
}
