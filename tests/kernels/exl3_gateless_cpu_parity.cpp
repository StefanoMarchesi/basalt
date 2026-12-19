// tests/kernels/exl3_gateless_cpu_parity.cpp - gateless EXL3 experts (mistral5's routed experts: blob [up | down |
// suh_u svh_u suh_d svh_d], h = relu(16 tanh(u / 16))^2) on the CPU, every ISA this CPU has, at a 768-wide latent and
// 4096 inner values.
//
//     build/exl3_gateless_cpu_parity            random blobs, every bitrate
//     build/exl3_gateless_cpu_parity --bench    one expert per ISA: us per call and GB/s of weights
//
// (a) each ISA's expert (exl3_gu_rows / exl3_down_rows) against the expert in double over exl3_dequant_inner's values,
// every ISA bit for bit equal to the scalar one, row ranges against the whole, a token's output independent of its
// group's width and of its position in it; (b) the pool's entry points (native_quant_act / native_gu_rows /
// native_quant_h / native_down_rows) and ExpertPool's split batch give the kernels' bits; (c) the format: the blob's
// size and offsets, and native_fmt_gateless refusing the STQ-Trellis types.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "exl3_reference.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;
using namespace exl3_reference;

namespace {

constexpr double kRelTol = 1e-3;
constexpr double kRowTol = 1e-2;   // per output, against the larger of its magnitude and its token's mean magnitude
constexpr cpu::Exl3Isa kIsas[] = {cpu::Exl3Isa::scalar, cpu::Exl3Isa::avx2, cpu::Exl3Isa::avx512, cpu::Exl3Isa::neon};

struct Err { double max_abs = 0, rel = 0, row = 0; };
Err err_of(const std::vector<float>& a, const std::vector<double>& b) {
    Err e;
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = std::fabs((double) a[i] - b[i]);
        e.max_abs = std::max(e.max_abs, x);
        n += x;
        d += std::fabs(b[i]);
    }
    e.rel = n / (d + 1e-30);
    for (size_t t0 = 0; t0 < a.size(); t0 += GH) {
        double mean = 0;
        for (size_t i = t0; i < t0 + GH; ++i) mean += std::fabs(b[i]) / GH;
        for (size_t i = t0; i < t0 + GH; ++i)
            e.row = std::max(e.row, std::fabs((double) a[i] - b[i]) / std::fmax(std::fabs(b[i]), mean + 1e-30));
    }
    return e;
}

// the expert on `nt` tokens, up rows in `parts` ranges and down rows in parts + 1
void cpu_expert(const cpu::NativeFmt& f, cpu::Exl3Isa isa, const uint8_t* blob, const float* x, int nt, int parts,
                std::vector<float>& out) {
    std::vector<std::vector<float>> ff((size_t) nt, std::vector<float>((size_t) GF));
    const float* xp[cpu::kExl3MaxTokens];
    const float* hp[cpu::kExl3MaxTokens];
    float* fp[cpu::kExl3MaxTokens];
    float* op[cpu::kExl3MaxTokens];
    out.assign((size_t) nt * GH, 0.f);
    for (int t = 0; t < nt; ++t) {
        xp[t] = x + (size_t) t * GH;
        fp[t] = ff[(size_t) t].data();
        hp[t] = fp[t];
        op[t] = out.data() + (size_t) t * GH;
    }
    for (int p = 0; p < parts; ++p) cpu::exl3_gu_rows(isa, f, blob, xp, nt, fp, GF * p / parts, GF * (p + 1) / parts);
    for (int p = 0; p <= parts; ++p)
        cpu::exl3_down_rows(isa, f, blob, hp, nt, op, GH * p / (parts + 1), GH * (p + 1) / (parts + 1));
}

int fmt_checks() {
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    if (!gateless_fmt(6, 8, f, err)) {
        std::printf("format: %s\n", err.c_str());
        return 1;
    }
    const size_t up = (size_t) GH * GF * 6 / 16, dn = (size_t) GH * GF * 8 / 16, vec = 4 * (size_t) (GH + GF);
    if (f.up_off != 0 || f.down_off != up || f.tail != vec || f.bytes != up + dn + vec) {
        std::printf("format: up at %zu, down at %zu, tail %zu, %zu bytes; expected 0, %zu, %zu, %zu\n", f.up_off,
                    f.down_off, f.tail, f.bytes, up, vec, up + dn + vec);
        ++failures;
    }
    cpu::NativeFmt s;
    if (!cpu::native_fmt(cpu::kStqPairTypeBase + 4, cpu::kStqPairTypeBase + 4, GH, GF, s, err) ||
        cpu::native_fmt_gateless(s, kCap)) {
        std::printf("format: native_fmt_gateless took an STQ-Trellis layer\n");
        ++failures;
    }
    std::printf("gateless format (blob size and offsets, STQ refused): %s\n", failures ? "FAIL" : "ok");
    return failures;
}

int parity(int k2u, int k2d, cpu::ExpertPool& pool) {
    cpu::NativeFmt f;
    std::string err;
    const std::string rate = bpw(k2u) + "/" + bpw(k2d);
    if (!gateless_fmt(k2u, k2d, f, err)) {
        std::printf("%s bpw: %s\n", rate.c_str(), err.c_str());
        return 1;
    }
    int failures = 0;
    std::mt19937 rng(300 + (unsigned) (k2u * 17 + k2d));
    std::vector<uint8_t> blob(f.bytes);
    random_gateless_blob(f, blob.data(), rng);
    std::vector<float> x;
    gateless_inputs(x, NT, rng);
    GatelessRef ref;
    ref.decode(f, blob.data());
    std::vector<double> want((size_t) NT * GH);
    int capped = 0;
    for (int t = 0; t < NT; ++t) ref.run(f, blob.data(), x.data() + (size_t) t * GH, want.data() + (size_t) t * GH, &capped);
    std::vector<float> sc, got;
    cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), x.data(), NT, 1, sc);
    auto same = [&](const std::string& what, const std::vector<float>& a, const float* b) {
        if (std::memcmp(a.data(), b, a.size() * sizeof(float)) != 0) {
            std::printf("  %s bpw %s: DIFFER\n", rate.c_str(), what.c_str());
            ++failures;
        }
    };
    std::vector<float> group;
    gateless_inputs(group, cpu::kExl3MaxTokens, rng);
    std::memcpy(group.data(), x.data(), (size_t) GH * sizeof(float));
    std::vector<float> alone;
    cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), group.data(), 1, 1, alone);
    for (const cpu::Exl3Isa isa : kIsas) {
        const std::string n = cpu::exl3_isa_name(isa);
        if (!cpu::exl3_isa_ok(isa)) continue;
        cpu_expert(f, isa, blob.data(), x.data(), NT, 1, got);
        const Err e = err_of(got, want);
        const bool ok = e.rel < kRelTol && e.row < kRowTol;
        std::printf("%s bpw %-6s vs double reference: max abs %.3e rel %.3e worst row %.3e (%d of %d up values past "
                    "the cap) %s\n", rate.c_str(), n.c_str(), e.max_abs, e.rel, e.row, capped, NT * GF, ok ? "ok" : "FAIL");
        failures += !ok;
        same(n + " vs scalar", got, sc.data());
        cpu_expert(f, isa, blob.data(), x.data(), NT, 4, got);
        same(n + " in row ranges vs whole", got, sc.data());
        for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt)
            for (int p = 0; p < nt; ++p) {
                std::vector<float> grp((size_t) nt * GH);
                for (int t = 0; t < nt; ++t)
                    std::memcpy(grp.data() + (size_t) t * GH, group.data() + (size_t) (t == p ? 0 : (t < p ? t + 1 : t)) * GH,
                                (size_t) GH * sizeof(float));
                cpu_expert(f, isa, blob.data(), grp.data(), nt, 1, got);
                if (std::memcmp(got.data() + (size_t) p * GH, alone.data(), (size_t) GH * sizeof(float)) != 0) {
                    std::printf("  %s bpw %s token alone vs at %d of %d: DIFFER\n", rate.c_str(), n.c_str(), p, nt);
                    ++failures;
                }
            }
    }
    // the pool's entry points and its split batch take the top ISA's path
    std::vector<float> top;
    cpu_expert(f, cpu::exl3_isa(), blob.data(), x.data(), NT, 1, top);
    std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(f.act_bytes)), hq(NT, std::vector<uint8_t>(f.h_bytes));
    std::vector<std::vector<float>> ff(NT, std::vector<float>((size_t) GF));
    const void* a[NT];
    const void* hp[NT];
    float* fp[NT];
    float* op[NT];
    got.assign((size_t) NT * GH, 0.f);
    for (int t = 0; t < NT; ++t) {
        cpu::native_quant_act(f, x.data() + (size_t) t * GH, act[(size_t) t].data());
        a[t] = act[(size_t) t].data();
        fp[t] = ff[(size_t) t].data();
        op[t] = got.data() + (size_t) t * GH;
    }
    cpu::native_gu_rows(f, blob.data(), a, NT, fp, 0, GF);
    for (int t = 0; t < NT; ++t) {
        cpu::native_quant_h(f, fp[t], hq[(size_t) t].data());
        hp[t] = hq[(size_t) t].data();
    }
    cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, GH);
    same("native_gu_rows / native_down_rows vs the kernels", got, top.data());
    // two experts of the layer in one batch, the second one this expert again on the tokens in reverse order
    std::vector<float> pout((size_t) 2 * NT * GH, -1.f);
    cpu::ExpertJobMulti jobs[2];
    for (int j = 0; j < 2; ++j) {
        jobs[j].blob = blob.data();
        jobs[j].nt = NT;
        for (int t = 0; t < NT; ++t) {
            const int src = j ? NT - 1 - t : t;
            jobs[j].nact[t] = act[(size_t) src].data();
            jobs[j].out[t] = pout.data() + ((size_t) j * NT + (size_t) src) * GH;
        }
    }
    pool.run_split_multi_native(f, jobs, 2);
    same("ExpertPool batch vs the kernels", std::vector<float>(pout.begin(), pout.begin() + NT * GH), top.data());
    same("ExpertPool batch, tokens reversed, vs the kernels", std::vector<float>(pout.begin() + NT * GH, pout.end()),
         top.data());
    return failures;
}

void bench(int k2, cpu::Exl3Isa isa, int nt) {
    constexpr int ne = 8;
    cpu::NativeFmt f;
    std::string err;
    if (!gateless_fmt(k2, k2, f, err)) return;
    std::vector<uint8_t> w(f.bytes * ne);
    std::mt19937 rng(1);
    for (int e = 0; e < ne; ++e) random_gateless_blob(f, w.data() + f.bytes * e, rng);
    std::vector<float> x, out;
    gateless_inputs(x, nt, rng);
    const int it = isa == cpu::Exl3Isa::scalar ? 1 : 4;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < it; ++i)
        for (int e = 0; e < ne; ++e) cpu_expert(f, isa, w.data() + f.bytes * e, x.data(), nt, 1, out);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (it * ne);
    std::printf("bench gateless %s bpw %-6s %d token%s: %.1f us per expert, %.2f GB/s of weights (one thread)\n",
                bpw(k2).c_str(), cpu::exl3_isa_name(isa), nt, nt > 1 ? "s" : " ", us, (double) f.bytes / (us * 1e3));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        for (const int k2 : {6, 8})
            for (const cpu::Exl3Isa isa : kIsas)
                if (cpu::exl3_isa_ok(isa))
                    for (const int nt : {1, 4}) bench(k2, isa, nt);
        return 0;
    }
    cpu::ExpertPool pool(std::max(2, std::min(7, (int) std::thread::hardware_concurrency() - 1)));
    int failures = fmt_checks();
    for (const int k2 : kRates) failures += parity(k2, k2, pool);
    failures += parity(6, 8, pool);   // up and down at two bitrates
    std::printf("exl3_gateless_cpu_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
