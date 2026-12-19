// tests/kernels/exl3_gateless_gpu_parity.cpp - gateless EXL3 experts (mistral5's routed experts: blob [up | down |
// suh_u svh_u suh_d svh_d], h = relu(16 tanh(u / 16))^2) through native_expert_grouped on the GPU, at a 768-wide latent
// and 4096 inner values.
//
//     build/exl3_gateless_gpu_parity            random blobs, every bitrate
//     build/exl3_gateless_gpu_parity --bench    a decode window's call: us per call and GB/s of weights
//
// (a) native_expert_act_rows + native_expert_grouped against the expert in double over exl3_dequant_inner's values and
// against the CPU kernels (exl3_gateless_cpu_parity's); (b) an entry's result is bit for bit the same alone, in an
// expert's pass of any width 1 .. 8 at any position, in a call of several groups and with one block row striding over
// them; (c) native_expert_gateless's layout agrees with native_fmt_gateless's.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "exl3_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
using namespace exl3_reference;

namespace {

constexpr int kMaxWidth = 8;
constexpr double kRelTol = 1e-4;      // aggregate, against the double reference
constexpr double kMaxRelTol = 2e-3;   // per element, the reference floored at 5% of its mean magnitude

#define CK(x) do { if ((x) != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(cudaGetLastError())); std::exit(1); } } while (0)

struct Err { double max_abs = 0, rel = 0, max_rel = 0; size_t nonfinite = 0; };
template<class T>
Err err_of(const std::vector<float>& a, const std::vector<T>& b) {
    Err e;
    double n = 0, d = 0;
    for (size_t i = 0; i < b.size(); ++i) d += std::fabs((double) b[i]);
    const double floor_ = 0.05 * d / (double) b.size() + 1e-30;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) { ++e.nonfinite; continue; }
        const double x = std::fabs((double) a[i] - (double) b[i]);
        e.max_abs = std::max(e.max_abs, x);
        e.max_rel = std::max(e.max_rel, x / std::max(std::fabs((double) b[i]), floor_));
        n += x;
    }
    e.rel = n / (d + 1e-30);
    return e;
}

using Plan = std::vector<std::pair<int, std::vector<int>>>;   // (blob index, its entries' tokens); entry i writes row i
constexpr int kMaxGroups = 16;   // a plan's groups at most

struct Gpu {
    cpu::NativeFmt f;
    k::NativeExpertLayout L;
    int groups = 0, cap = 0;
    uint8_t* blobs = nullptr;
    void *act = nullptr, *scr = nullptr;
    float *x = nullptr, *out = nullptr;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *count = nullptr, *dst = nullptr, *tok = nullptr;
    Gpu(const cpu::NativeFmt& fmt, int groups_, int cap_, int nt) : f(fmt), groups(groups_), cap(cap_) {
        L = k::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        k::native_expert_gateless(L, kCap);
        CK(cudaMalloc(&blobs, f.bytes * groups));
        CK(cudaMalloc(&x, (size_t) nt * GH * 4));
        CK(cudaMalloc(&act, (size_t) nt * k::native_expert_act_bytes(f)));
        CK(cudaMalloc(&scr, k::native_expert_scratch_bytes(L, cap)));
        CK(cudaMalloc(&out, (size_t) cap * GH * 4));
        CK(cudaMalloc(&ptr, (size_t) kMaxGroups * 8));
        CK(cudaMalloc(&start, (size_t) (kMaxGroups + 1) * 4));
        CK(cudaMalloc(&count, 4));
        CK(cudaMalloc(&dst, (size_t) cap * 4));
        CK(cudaMalloc(&tok, (size_t) cap * 4));
    }
    ~Gpu() {
        for (void* p : {(void*) blobs, act, scr, (void*) x, (void*) out, (void*) ptr, (void*) start, (void*) count,
                        (void*) dst, (void*) tok})
            cudaFree(p);
    }
    void plan(const Plan& g) {
        std::vector<unsigned long long> hp;
        std::vector<int32_t> hs, hd, ht;
        for (const auto& [b, toks] : g) {
            hp.push_back((unsigned long long) (blobs + f.bytes * b));
            hs.push_back((int32_t) ht.size());
            for (const int t : toks) { hd.push_back((int32_t) ht.size()); ht.push_back(t); }
        }
        hs.push_back((int32_t) ht.size());
        const int32_t ng = (int32_t) g.size();
        CK(cudaMemcpy(ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(start, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(count, &ng, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dst, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(tok, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
    }
    void run(const Plan& g, const float* xh, int nt, std::vector<float>& res, int64_t grid_groups, cudaStream_t s) {
        plan(g);
        size_t n = 0;
        for (const auto& b : g) n += b.second.size();
        CK(cudaMemcpy(x, xh, (size_t) nt * GH * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(out, 0, (size_t) cap * GH * 4));
        k::native_expert_act_rows(f, x, nt, act, s);
        k::native_expert_grouped(L, ptr, start, count, dst, tok, (int64_t) g.size(), cap, act, scr, out, s, grid_groups);
        res.resize(n * GH);
        CK(cudaMemcpyAsync(res.data(), out, res.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }
};

int layout_checks() {
    int failures = 0;
    for (const auto& [u, d] : {std::pair<int, int>{6, 6}, {6, 8}, {3, 16}}) {
        cpu::NativeFmt f;
        std::string err;
        if (!gateless_fmt(u, d, f, err)) {
            std::printf("layout %d/%d: %s\n", u, d, err.c_str());
            ++failures;
            continue;
        }
        k::NativeExpertLayout L = k::native_expert_layout(f.gu_type, f.d_type, GH, GF);
        k::native_expert_gateless(L, kCap);
        if (L.bytes != f.bytes || L.up_off != f.up_off || L.down_off != f.down_off || L.up_row != f.up_row ||
            L.d_row != f.d_row || k::native_expert_act_bytes(f) != (size_t) GH * 4) {
            std::printf("layout %s/%s bpw: the GPU's (%zu bytes, down at %zu) and the CPU's (%zu, %zu) disagree\n",
                        bpw(u).c_str(), bpw(d).c_str(), L.bytes, L.down_off, f.bytes, f.down_off);
            ++failures;
        }
    }
    std::printf("native_expert_gateless vs native_fmt_gateless (3 rate pairs): %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

int parity(int k2u, int k2d, cudaStream_t s) {
    cpu::NativeFmt f;
    std::string err;
    const std::string rate = bpw(k2u) + "/" + bpw(k2d);
    if (!gateless_fmt(k2u, k2d, f, err)) {
        std::printf("%s bpw: %s\n", rate.c_str(), err.c_str());
        return 1;
    }
    int failures = 0;
    constexpr int kBlobs = 3;
    std::mt19937 rng(500 + (unsigned) (k2u * 17 + k2d));
    std::vector<uint8_t> blobs(f.bytes * kBlobs);
    for (int b = 0; b < kBlobs; ++b) random_gateless_blob(f, blobs.data() + f.bytes * b, rng);
    std::vector<float> x;
    gateless_inputs(x, kMaxWidth, rng);
    Gpu g(f, kBlobs, 2 * kMaxWidth + 4, kMaxWidth);
    CK(cudaMemcpy(g.blobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    // (a) blob 0 on tokens 0 .. NT-1 against the double reference and the CPU kernels
    GatelessRef ref;
    ref.decode(f, blobs.data());
    std::vector<double> want((size_t) NT * GH);
    int capped = 0;
    for (int t = 0; t < NT; ++t) ref.run(f, blobs.data(), x.data() + (size_t) t * GH, want.data() + (size_t) t * GH, &capped);
    std::vector<float> got, c_out((size_t) NT * GH);
    {
        std::vector<std::vector<float>> ff(NT, std::vector<float>((size_t) GF));
        const float* xp[NT];
        const float* hp[NT];
        float* fp[NT];
        float* op[NT];
        for (int t = 0; t < NT; ++t) {
            xp[t] = x.data() + (size_t) t * GH;
            fp[t] = ff[(size_t) t].data();
            hp[t] = fp[t];
            op[t] = c_out.data() + (size_t) t * GH;
        }
        cpu::exl3_gu_rows(cpu::Exl3Isa::scalar, f, blobs.data(), xp, NT, fp, 0, GF);
        cpu::exl3_down_rows(cpu::Exl3Isa::scalar, f, blobs.data(), hp, NT, op, 0, GH);
    }
    g.run({{0, {0, 1, 2}}}, x.data(), kMaxWidth, got, 0, s);
    const Err e = err_of(got, want), ec = err_of(got, c_out), cc = err_of(c_out, want);
    const bool ok = e.nonfinite == 0 && e.rel < kRelTol && e.max_rel < kMaxRelTol;
    std::printf("%s bpw gpu vs double reference: max abs %.3e rel %.3e max rel %.3e; vs the CPU: rel %.3e (the CPU vs "
                "double: %.3e); %d of %d up values past the cap %s\n", rate.c_str(), e.max_abs, e.rel, e.max_rel, ec.rel,
                cc.rel, capped, NT * GF, ok ? "ok" : "FAIL");
    failures += !ok;
    // (b) token 0 alone, then in passes of every width at every position, the rest of the pass other tokens
    std::vector<float> alone;
    g.run({{0, {0}}}, x.data(), kMaxWidth, alone, 0, s);
    if (std::memcmp(alone.data(), got.data(), (size_t) GH * 4) != 0) {
        std::printf("  %s bpw: token 0 alone vs first of 3: DIFFER\n", rate.c_str());
        ++failures;
    }
    for (int w = 1; w <= kMaxWidth; ++w)
        for (int p = 0; p < w; ++p) {
            std::vector<int> toks;
            for (int i = 0; i < w; ++i) toks.push_back(i == p ? 0 : (i < p ? i + 1 : i));
            std::vector<float> r;
            g.run({{0, toks}}, x.data(), kMaxWidth, r, 0, s);
            if (std::memcmp(r.data() + (size_t) p * GH, alone.data(), (size_t) GH * 4) != 0) {
                std::printf("  %s bpw: token 0 at %d of %d: DIFFER\n", rate.c_str(), p, w);
                ++failures;
            }
        }
    // several groups, all side by side and with one block row striding over them
    const Plan many{{1, {3, 4}}, {0, {0}}, {2, {5, 6, 7, 1}}, {0, {2, 1}}};
    std::vector<float> wide, strided;
    g.run(many, x.data(), kMaxWidth, wide, 0, s);
    g.run(many, x.data(), kMaxWidth, strided, 1, s);
    if (std::memcmp(wide.data(), strided.data(), wide.size() * 4) != 0 ||
        std::memcmp(wide.data() + (size_t) 2 * GH, alone.data(), (size_t) GH * 4) != 0) {
        std::printf("  %s bpw: a call of several groups (side by side / strided / token 0 alone): DIFFER\n", rate.c_str());
        ++failures;
    }
    for (const auto& [b, toks] : many)   // each group's entries as their own call
        for (size_t i = 0; i < toks.size(); ++i) {
            std::vector<float> r;
            g.run({{b, {toks[i]}}}, x.data(), kMaxWidth, r, 0, s);
            size_t row = 0;
            for (const auto& [bb, tt] : many) {
                if (bb == b && &tt == &toks) break;
                row += tt.size();
            }
            if (std::memcmp(r.data(), wide.data() + (row + i) * GH, (size_t) GH * 4) != 0) {
                std::printf("  %s bpw: blob %d token %d alone vs in the call: DIFFER\n", rate.c_str(), b, toks[i]);
                ++failures;
            }
        }
    if (cudaGetLastError() != cudaSuccess) ++failures;
    return failures;
}

void bench(int k2, cudaStream_t s) {
    constexpr int kExperts = 10;   // a decode token's routed experts
    cpu::NativeFmt f;
    std::string err;
    if (!gateless_fmt(k2, k2, f, err)) return;
    std::mt19937 rng(1);
    std::vector<uint8_t> blobs(f.bytes * kExperts);
    for (int b = 0; b < kExperts; ++b) random_gateless_blob(f, blobs.data() + f.bytes * b, rng);
    std::vector<float> x;
    gateless_inputs(x, 1, rng);
    Gpu g(f, kExperts, kExperts, 1);
    CK(cudaMemcpy(g.blobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    Plan p;
    for (int b = 0; b < kExperts; ++b) p.push_back({b, {0}});
    std::vector<float> r;
    g.run(p, x.data(), 1, r, 0, s);
    constexpr int it = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < it; ++i)
        k::native_expert_grouped(g.L, g.ptr, g.start, g.count, g.dst, g.tok, kExperts, kExperts, g.act, g.scr, g.out, s);
    CK(cudaStreamSynchronize(s));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
    std::printf("bench gateless %s bpw, %d experts x 1 token (768 x 4096): %.1f us per call, %.0f GB/s of weights\n",
                bpw(k2).c_str(), kExperts, us, (double) f.bytes * kExperts / (us * 1e3));
}

}  // namespace

int main(int argc, char** argv) {
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        for (const int k2 : {6, 8}) bench(k2, s);
        return 0;
    }
    int failures = layout_checks();
    for (const int k2 : kRates) failures += parity(k2, k2, s);
    failures += parity(6, 8, s);
    std::printf("exl3_gateless_gpu_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
