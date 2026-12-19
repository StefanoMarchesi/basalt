#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "parity_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace mistral5_parity {

// The head's 2-bit screen (mx_screen_top1) and its exact rows (native_mxfp8_mmvq_rows) against the full MXFP8 head.
void test_head_screen(void (*expect)(bool, const char*)) {
    constexpr int K = 3072, N = 32768, kBlk = 132;
    std::mt19937 g(77);
    std::vector<uint8_t> head((size_t) N * (K / 128) * kBlk);
    std::vector<float> deq((size_t) N * K);
    auto e4m3 = [](uint8_t c) {
        const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
        const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
        return s ? -v : v;
    };
    for (int r = 0; r < N; ++r)
        for (int b = 0; b < K / 128; ++b) {
            uint8_t* blk = head.data() + ((size_t) r * (K / 128) + b) * kBlk;
            for (int j = 0; j < 4; ++j) blk[j] = (uint8_t) (118 + g() % 4);
            for (int i = 0; i < 128; ++i) {
                uint8_t c;
                do c = (uint8_t) (g() & 0xff); while ((c & 0x7f) == 0x7f || ((c >> 3) & 15) > 9);
                blk[4 + i] = c;
                deq[(size_t) r * K + b * 128 + i] = std::ldexp(1.0f, blk[i / 32] - 127) * e4m3(c);
            }
        }
    cudaStream_t st;
    cudaStreamCreate(&st);
    uint8_t* d_head = dev(head);
    const size_t sb = basalt::kernels::mx_screen_bytes(K, N), scr = basalt::kernels::mx_screen_scratch_bytes(N);
    uint8_t *d_screen = zeros<uint8_t>(sb), *d_scr = zeros<uint8_t>(scr);
    basalt::kernels::mx_screen_pack(d_head, K, N, d_screen, st);
    float* d_y = zeros<float>(N);
    uint8_t* d_xq = zeros<uint8_t>((size_t) K / 32 * 36);
    int32_t* d_id = zeros<int32_t>(1);
    float* d_lp = zeros<float>(1);
    int* d_list = zeros<int>(64);
    int* d_cnt = zeros<int>(1);
    float* d_ex = zeros<float>(64);
    int found = 0, trials = 0, rows_same = 1;
    double worst_lp = 0;
    for (int t = 0; t < 24; ++t) {
        // an activation near row `plant` (a confident pick) or, every fourth, a random one
        const int plant = (int) (g() % N);
        auto x = rnd(K, -1, 1, 900 + t);
        if (t % 4) for (int i = 0; i < K; ++i) x[i] = 0.3f * x[i] + deq[(size_t) plant * K + i] * 40.0f;
        float* d_x = dev(x);
        basalt::kernels::native_quantize_q8_1(d_x, d_xq, K, 1, st);
        basalt::kernels::native_mxfp8_mmvq(d_head, d_xq, d_y, K, N, 1, st);
        cudaStreamSynchronize(st);
        const auto y = host(d_y, N);
        int best = 0;
        for (int r = 1; r < N; ++r) if (y[r] > y[best]) best = r;
        double mx = y[best], sum = 0;
        for (int r = 0; r < N; ++r) sum += std::exp((double) y[r] - mx);
        std::vector<int> list(64);
        for (int& v : list) v = (int) (g() % N);
        const int cnt = 40;
        cudaMemcpy(d_list, list.data(), 64 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_cnt, &cnt, 4, cudaMemcpyHostToDevice);
        basalt::kernels::native_mxfp8_mmvq_rows(d_head, d_xq, K, d_list, d_cnt, 64, 1, d_ex, st);
        cudaStreamSynchronize(st);
        const auto ex = host(d_ex, 64);
        for (int i = 0; i < cnt; ++i) rows_same &= std::memcmp(&ex[i], &y[list[i]], 4) == 0;
        basalt::kernels::mx_screen_top1(d_screen, d_head, d_xq, K, N, nullptr, d_scr, d_id, nullptr, d_lp, st);
        cudaStreamSynchronize(st);
        const int id = host(d_id, 1)[0];
        const float lp = host(d_lp, 1)[0];
        ++trials;
        found += id == best;
        if (id == best) worst_lp = std::max(worst_lp, std::fabs(lp - (-std::log(sum))));
        if (t % 4) expect(id == best, "mx_screen_top1: a confident pick is the head's argmax");
        cudaFree(d_x);
    }
    std::printf("head screen: %d/%d picks the full head's, log prob within %.2e; listed rows %s\n", found, trials, worst_lp,
                rows_same ? "the bits of the head" : "DIFFER");
    expect(rows_same, "native_mxfp8_mmvq_rows: the bits of native_mxfp8_mmvq");
    {   // rows rewritten in place and repacked: the copy a whole pack of the new head makes
        std::vector<uint8_t> h2(head.rbegin(), head.rend());   // another head of the same size
        const int64_t rb = K / 128 * kBlk, row0 = 1000, n = 37;
        uint8_t* d_h2 = dev(h2);
        uint8_t *d_s2 = zeros<uint8_t>(sb), *d_s3 = zeros<uint8_t>(sb);
        basalt::kernels::mx_screen_pack(d_h2, K, N, d_s2, st);
        std::copy(head.begin() + row0 * rb, head.begin() + (row0 + n) * rb, h2.begin() + row0 * rb);
        cudaMemcpyAsync(d_h2 + row0 * rb, d_head + row0 * rb, (size_t) (n * rb), cudaMemcpyDeviceToDevice, st);
        basalt::kernels::mx_screen_pack_rows(d_h2, K, N, row0, n, d_s2, st);
        basalt::kernels::mx_screen_pack(d_h2, K, N, d_s3, st);
        cudaStreamSynchronize(st);
        const auto a = host(d_s2, sb), b = host(d_s3, sb);
        const bool same = std::memcmp(a.data(), b.data(), sb) == 0;
        std::printf("head screen: rows repacked in place %s\n", same ? "the whole pack's bytes" : "DIFFER");
        expect(same, "mx_screen_pack_rows: the bytes of a whole pack");
        for (void* p : {(void*) d_h2, (void*) d_s2, (void*) d_s3}) cudaFree(p);
    }
    for (void* p : {(void*) d_head, (void*) d_screen, (void*) d_scr, (void*) d_y, (void*) d_xq, (void*) d_id, (void*) d_lp,
                    (void*) d_list, (void*) d_cnt, (void*) d_ex})
        cudaFree(p);
    cudaStreamDestroy(st);
}

}  // namespace mistral5_parity
