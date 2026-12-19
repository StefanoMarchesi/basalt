// src/models/mistral5/kernels/dense_parity.cpp - a decode window's projections in the forms a Mistral 5 pack stores them
// (MXFP8, and a requantized pack's Q6_K and IQ4_NL) at the model's shapes, through the call the session makes
// (kernels::native_mmvq against q8_1 activations):
//   - each form against the FP64 product of its dequantized rows and the dequantized q8_1 activations;
//   - chunk MMQ against the window and FP64, with a row moved across widths and positions;
//   - a row's bits the same alone and in a window of 2, 4 or 16 rows;
//   - Q6_K and MXFP8 of one float matrix against that matrix's FP64 product (what each form's rounding costs);
//   - one microbench line a form and shape: the time a call over copies the cache does not hold, and the weights' GB/s.
// And a requantized pack's token embedding: Q6_K rows gathered by kernels::iq_embed_rows at the model's width against the
// reference dequantizer's rows, then replicated to the residual streams as a window's first step does.
// Exit 77 without a GPU.
#include "models/mistral5/prompt_products.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace bk = basalt::kernels;

int failures = 0;

void expect(bool ok, const char* what, const char* form, int rows, int K) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s (%s [%d][%d])\n", what, form, rows, K);
    ++failures;
}

struct Shape {
    const char* name;
    int rows, K;
};
// the DeltaProduct's in and out, the shared expert's up and down, the dense MLP's, the attention's qkv and out, the
// indexer's queries, the MTP block's input
constexpr Shape kShapes[] = {{"gdp_in", 18432, 3072},  {"gdp_out", 3072, 1536},  {"shexp_up", 4096, 3072}, {"shexp_down", 3072, 4096},
                             {"ffn_up", 12288, 3072},  {"ffn_down", 3072, 12288}, {"attn_qkv", 4608, 3072}, {"attn_out", 3072, 4096},
                             {"idx_q", 512, 3072},     {"mtp_eh", 3072, 6144}};
constexpr int kForms[] = {GGML_TYPE_MXFP8, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL};
constexpr int kT = 16;

// The rows of `w` in `type`'s blocks: the reference quantizer's, or for a form it does not write (IQ4_NL) blocks of
// random codes under a scale of the same size.
std::vector<uint8_t> blocks_of(int type, const std::vector<float>& w, int rows, int K, std::mt19937& rng) {
    const size_t row_b = ggml_row_size((ggml_type) type, K);
    std::vector<uint8_t> out(row_b * (size_t) rows);
    if (ggml_quantize_chunk((ggml_type) type, w.data(), out.data(), 0, rows, K) != 0) return out;
    for (size_t b = 0; b < out.size(); b += 18) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.05f / 127.f * (0.5f + (float) (rng() % 1024) / 1024.f));
        std::memcpy(&out[b], &d, 2);
        for (int i = 2; i < 18; ++i) out[b + (size_t) i] = (uint8_t) rng();
    }
    return out;
}

// Random q8_1 rows with exactly representable scales isolate the reduction from the two quantizers' scale rounding.
void chunk(const Shape& sh, int type, const uint8_t* w, const std::vector<float>& deq, cudaStream_t s) {
    std::mt19937 rng(37);
    namespace mmq = basalt::prefill::mmq;
    const int N = sh.rows, K = sh.K, R = 321;
    const char* form = ggml_type_name((ggml_type) type);
    std::vector<float> x((size_t) R * K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (i % 32 ? (int) (rng() % 255) - 127 : 127) / 64.f;
    float *dx = nullptr, *dy = nullptr;
    void* q = nullptr;
    int32_t *ids = nullptr, *bounds = nullptr;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dy, (size_t) R * N * 4);
    cudaMalloc(&q, mmq::q8_bytes(R, K));
    cudaMalloc(&ids, R * 4);
    cudaMalloc(&bounds, 8);
    mmq::Context ctx;
    mmq::iota(ids, R, s);
    std::vector<float> old(N), got(N), first(N);
    std::vector<double> ref(N);
    for (int r = 0; r < N; ++r)
        for (int k = 0; k < K; ++k) ref[r] += (double) deq[(size_t) r * K + k] * x[k];
    cudaMemcpyAsync(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice, s);
    bk::native_quantize_q8_1(dx, q, K, 1, s);
    bk::native_mmvq(type, w, q, dy, K, N, 1, s);
    cudaMemcpyAsync(old.data(), dy, N * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    double cpu = 0, window = 0, scale = 0, width = 0, cpu_rel = 0, window_rel = 0;
    for (double v : ref) scale += v * v;
    scale = std::sqrt(scale / N);
    for (int n : {33, R}) {
        const int32_t b[] = {0, n};
        cudaMemcpyAsync(bounds, b, 8, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(dx + (size_t) (n - 1) * K, dx, K * 4, cudaMemcpyDeviceToDevice, s);
        auto product = [&] { basalt::models::mistral5::prompt_mmq(ctx, type, w, N, K, dx, n, q, bounds, ids, dy, s); };
        product();
        for (int t : {0, n - 1}) {
            cudaMemcpyAsync(got.data(), dy + (size_t) t * N, N * 4, cudaMemcpyDeviceToHost, s);
            expect(cudaStreamSynchronize(s) == cudaSuccess, "chunk launch", form, N, K);
            if (n == 33 && t == 0) first = got;
            for (int r = 0; r < N; ++r) {
                if (!std::isfinite(got[r])) { cpu = INFINITY; break; }
                cpu = std::max(cpu, std::abs(got[r] - ref[r]));
                window = std::max(window, std::abs((double) got[r] - old[r]));
                width = std::max(width, std::abs((double) got[r] - first[r]));
                cpu_rel = std::max(cpu_rel, std::abs(got[r] - ref[r]) / std::max(std::abs(ref[r]), 0.05 * scale));
                window_rel = std::max(window_rel, std::abs((double) got[r] - old[r]) / std::max(std::abs((double) old[r]), 0.05 * scale));
            }
        }
        if (n == R) {
            cudaEvent_t a, z;
            cudaEventCreate(&a);
            cudaEventCreate(&z);
            cudaEventRecord(a, s);
            for (int i = 0; i < 10; ++i) product();
            cudaEventRecord(z, s);
            cudaEventSynchronize(z);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, z);
            cudaEventDestroy(a);
            cudaEventDestroy(z);
            std::printf("%s %s chunk vs double max abs %.3e rel %.3e, window %.3e rel %.3e, width %.3e, "
                        "%d rows %.2f us %.2f TFLOP/s\n", sh.name, form, cpu, cpu_rel, window, window_rel,
                        width, n, ms * 100., 2. * N * K * n / (ms * 1e8));
        }
    }
    expect(std::max({cpu, window, width}) < 1e-4 * scale, "chunk vs double, window and shifted row", form, N, K);
    cudaFree(dx), cudaFree(dy), cudaFree(q), cudaFree(ids), cudaFree(bounds);
}

void run(const Shape& sh, cudaStream_t s, std::mt19937& rng) {
    const int rows = sh.rows, K = sh.K;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w((size_t) rows * K), x((size_t) kT * K);
    for (float& v : w) v = 0.05f * nd(rng);
    for (float& v : x) v = nd(rng);
    const size_t qb = bk::native_q8_1_bytes(K, kT);
    float *d_x = nullptr, *d_y = nullptr, *d_y1 = nullptr;
    void* d_q = nullptr;
    cudaMalloc(&d_x, x.size() * 4);
    cudaMalloc(&d_q, qb);
    cudaMalloc(&d_y, (size_t) kT * rows * 4);
    cudaMalloc(&d_y1, (size_t) kT * rows * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    bk::native_quantize_q8_1(d_x, d_q, K, kT, s);
    cudaStreamSynchronize(s);
    // the activations as the products read them: each 32 values' fp16 scale times its int8 codes
    std::vector<uint8_t> q(qb);
    cudaMemcpy(q.data(), d_q, qb, cudaMemcpyDeviceToHost);
    std::vector<double> xd((size_t) kT * K);
    for (size_t b = 0; b < xd.size() / 32; ++b) {
        ggml_fp16_t d;
        std::memcpy(&d, &q[b * 36], 2);
        for (int i = 0; i < 32; ++i) xd[b * 32 + (size_t) i] = (double) ggml_fp16_to_fp32(d) * (int8_t) q[b * 36 + 4 + (size_t) i];
    }
    // the float matrix's own product, for what a form's rounding costs
    std::vector<double> exact((size_t) rows);
    for (int r = 0; r < rows; ++r) {
        double a = 0;
        for (int k = 0; k < K; ++k) a += (double) w[(size_t) r * K + k] * xd[(size_t) k];
        exact[(size_t) r] = a;
    }
    double exact_rms = 0;
    for (double v : exact) exact_rms += v * v;
    exact_rms = std::sqrt(exact_rms / rows);
    for (int type : kForms) {
        const char* form = ggml_type_name((ggml_type) type);
        const std::vector<uint8_t> blk = blocks_of(type, w, rows, K, rng);
        const size_t row_b = blk.size() / (size_t) rows;
        expect(blk.size() == bk::native_mmvq_weight_bytes(type, K, rows), "the form's bytes are native_mmvq_weight_bytes", form, rows, K);
        std::vector<float> deq((size_t) rows * K);
        for (int r = 0; r < rows; ++r)
            ggml_get_type_traits((ggml_type) type)->to_float(blk.data() + (size_t) r * row_b, deq.data() + (size_t) r * K, K);
        const int copies = (int) std::max<size_t>(2, ((size_t) 192 << 20) / blk.size());
        uint8_t* d_w = nullptr;
        cudaMalloc(&d_w, blk.size() * (size_t) copies);
        for (int c = 0; c < copies; ++c) cudaMemcpy(d_w + blk.size() * (size_t) c, blk.data(), blk.size(), cudaMemcpyHostToDevice);
        // a window of kT rows, and each of its rows alone
        bk::native_mmvq(type, d_w, d_q, d_y, K, rows, kT, s);
        for (int t = 0; t < kT; ++t)
            bk::native_mmvq(type, d_w, (const uint8_t*) d_q + (size_t) t * (qb / kT), d_y1 + (size_t) t * rows, K, rows, 1, s);
        cudaStreamSynchronize(s);
        std::vector<float> y((size_t) kT * rows), y1(y.size()), yn(y.size());
        cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(y1.data(), d_y1, y1.size() * 4, cudaMemcpyDeviceToHost);
        expect(std::memcmp(y.data(), y1.data(), y.size() * 4) == 0, "a window of 16 rows gives each row's own bits", form, rows, K);
        for (int n : {2, 4}) {
            bk::native_mmvq(type, d_w, d_q, d_y, K, rows, n, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(yn.data(), d_y, (size_t) n * rows * 4, cudaMemcpyDeviceToHost);
            expect(std::memcmp(yn.data(), y1.data(), (size_t) n * rows * 4) == 0, "a window of 2 or 4 rows gives each row's own bits", form,
                   rows, K);
        }
        // against the FP64 product of the dequantized rows (two of the window's rows), and of the float matrix (row 0)
        double max_abs = 0, max_rel = 0, ref_rms = 0, fmt_err = 0;
        for (int t : {0, kT - 1})
            for (int r = 0; r < rows; ++r) {
                double a = 0;
                const float* wr = deq.data() + (size_t) r * K;
                const double* xr = xd.data() + (size_t) t * K;
                for (int k = 0; k < K; ++k) a += (double) wr[k] * xr[k];
                const double e = std::fabs((double) y[(size_t) t * rows + r] - a);
                max_abs = std::max(max_abs, e);
                ref_rms += a * a;
                if (t == 0) fmt_err += (a - exact[(size_t) r]) * (a - exact[(size_t) r]);
            }
        ref_rms = std::sqrt(ref_rms / (2.0 * rows));
        max_rel = max_abs / ref_rms;
        fmt_err = std::sqrt(fmt_err / rows) / exact_rms;
        expect(max_rel < 1e-4, "the product is the FP64 product of the dequantized rows", form, rows, K);
        // the time of a call over the copies, the first pass left out
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        double us[2] = {0, 0};
        int at = 0;
        for (int n : {1, 4}) {
            for (int c = 0; c < copies; ++c) bk::native_mmvq(type, d_w + blk.size() * (size_t) c, d_q, d_y, K, rows, n, s);
            cudaEventRecord(a, s);
            constexpr int kPasses = 4;
            for (int i = 0; i < kPasses; ++i)
                for (int c = 0; c < copies; ++c) bk::native_mmvq(type, d_w + blk.size() * (size_t) c, d_q, d_y, K, rows, n, s);
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            us[at++] = (double) ms * 1e3 / (kPasses * copies);
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        char cost[48] = "random codes";
        if (type != GGML_TYPE_IQ4_NL) std::snprintf(cost, sizeof cost, "rounding %.2e", fmt_err);
        std::printf("%-10s [%5d][%5d] %-6s %6.2f MiB  max abs %.2e  max rel %.2e  %s  1 row %7.1f us %6.1f GB/s  4 rows %7.1f us "
                    "%6.1f GB/s\n",
                    sh.name, rows, K, form, (double) blk.size() / 1048576.0, max_abs, max_rel, cost, us[0], (double) blk.size() / us[0] / 1e3,
                    us[1], (double) blk.size() / us[1] / 1e3);
        if (type != GGML_TYPE_MXFP8) chunk(sh, type, d_w, deq, s);
        cudaFree(d_w);
    }
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_y);
    cudaFree(d_y1);
}

// A Q6_K embedding table's rows for a window's tokens (repeats and the table's ends among them).
void run_embedding(cudaStream_t s, std::mt19937& rng) {
    using namespace basalt::models::mistral5;
    const int E = 3072, V = 512, R = kRows;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> table((size_t) V * E);
    for (float& v : table) v = 0.02f * nd(rng);
    const size_t row_b = bk::iq_row_bytes(GGML_TYPE_Q6_K, E);
    std::vector<uint8_t> blk(row_b * V);
    expect(row_b == ggml_row_size(GGML_TYPE_Q6_K, E) && ggml_quantize_chunk(GGML_TYPE_Q6_K, table.data(), blk.data(), 0, V, E) == blk.size(),
           "a Q6_K row's bytes", "q6_K", V, E);
    std::vector<int32_t> tok((size_t) R);
    for (int32_t& t : tok) t = (int32_t) (rng() % V);
    tok[0] = 0, tok[1] = V - 1, tok[2] = tok[3];
    uint8_t* d_t = nullptr;
    int32_t* d_tok = nullptr;
    float *d_x = nullptr, *d_s = nullptr;
    cudaMalloc(&d_t, blk.size());
    cudaMalloc(&d_tok, (size_t) R * 4);
    cudaMalloc(&d_x, (size_t) R * E * 4);
    cudaMalloc(&d_s, (size_t) R * kStreams * E * 4);
    cudaMemcpy(d_t, blk.data(), blk.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, tok.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
    bk::iq_embed_rows(GGML_TYPE_Q6_K, d_t, row_b, d_tok, R, E, d_x, s);
    replicate_streams(d_x, R, E, d_s, s);
    cudaStreamSynchronize(s);
    std::vector<float> x((size_t) R * E), st((size_t) R * kStreams * E), ref((size_t) E);
    cudaMemcpy(x.data(), d_x, x.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(st.data(), d_s, st.size() * 4, cudaMemcpyDeviceToHost);
    double max_abs = 0, max_fmt = 0;
    bool same = true;
    for (int r = 0; r < R; ++r) {
        ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(blk.data() + (size_t) tok[(size_t) r] * row_b, ref.data(), E);
        for (int i = 0; i < E; ++i) {
            max_abs = std::max(max_abs, (double) std::fabs(x[(size_t) r * E + i] - ref[(size_t) i]));
            max_fmt = std::max(max_fmt, (double) std::fabs(ref[(size_t) i] - table[(size_t) tok[(size_t) r] * E + i]));
        }
        for (int k = 0; k < kStreams; ++k)
            same = same && std::memcmp(&st[((size_t) r * kStreams + k) * E], &x[(size_t) r * E], (size_t) E * 4) == 0;
    }
    expect(max_abs == 0, "iq_embed_rows gives the reference dequantizer's rows", "q6_K", V, E);
    expect(same, "every stream holds the token's row", "q6_K", V, E);
    std::printf("embedding  [%5d][%5d] q6_K   %d tokens: max abs %.2e against the dequantized rows, %.2e against the float table "
                "(values of 0.02 RMS)\n", V, E, R, max_abs, max_fmt);
    cudaFree(d_t);
    cudaFree(d_tok);
    cudaFree(d_x);
    cudaFree(d_s);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    cudaStream_t s = nullptr;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    std::mt19937 rng(11);
    for (const Shape& sh : kShapes) run(sh, s, rng);
    run_embedding(s, rng);
    cudaStreamDestroy(s);
    std::printf("mistral5_dense_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
