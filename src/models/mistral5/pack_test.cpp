// src/models/mistral5/pack_test.cpp - the experts.layout section's parse (MXFP4 and EXL3 layers, mixed, and the lines it
// refuses) and the per-layer layout the grouped kernels and the CPU tier read: the same blob bytes, offsets and tail for an
// EXL3 layer as the converter writes, and a window's scratch that one EXL3 layer of any bitrate fits.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/prompt_products.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
namespace bk = basalt::kernels;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

int exl3(int k2) { return bk::cpu::kExl3TypeBase + k2; }

std::string line(int l, int gu, int d) {
    return std::to_string(l) + " " + std::to_string(gu) + " " + std::to_string(d) + " " + std::to_string(1000 * l) + " 7\n";
}

bool parses(const std::string& text, int n_layers) {
    std::vector<ExpertLayer> ex;
    std::string err;
    return parse_expert_layout(text, n_layers, ex, err);
}

Geometry geometry() {
    Geometry g;
    g.n_latent = 768;
    g.n_ff_exp = 4096;
    g.n_used = 4;
    g.clamp = 16.f;
    return g;
}

void test_parse() {
    std::vector<ExpertLayer> ex;
    std::string err;
    const std::string mixed = "# layer gu d offset bytes\n" + line(0, 39, 39) + line(2, exl3(6), exl3(8)) + "\n" +
                              line(1, exl3(4), exl3(4));
    expect(parse_expert_layout(mixed, 3, ex, err), "a mixed MXFP4 / EXL3 layout parses");
    expect(ex.size() == 3 && !expert_layer_exl3(ex[0]) && expert_layer_exl3(ex[1]) && expert_layer_exl3(ex[2]),
           "each layer keeps its own kind");
    expect(ex.size() == 3 && ex[2].gu_type == exl3(6) && ex[2].d_type == exl3(8) && ex[2].offset == 2000 &&
               ex[2].blob_bytes == 7,
           "a layer's types, offset and bytes");
    expect(parses(line(0, 39, 39) + line(1, 39, 39), 2), "an all-MXFP4 layout parses");
    expect(!parses(line(0, 39, exl3(6)), 1), "MXFP4 up with EXL3 down is refused");
    expect(!parses(line(0, exl3(6), 39), 1), "EXL3 up with MXFP4 down is refused");
    expect(!parses(line(0, 8, 8), 1), "another ggml type is refused");
    expect(!parses(line(0, exl3(0), exl3(0)), 1), "an EXL3 type with no bitrate is refused");
    expect(!parses(line(0, exl3(17), exl3(17)), 1), "an EXL3 type past 8 bits is refused");
    expect(!parses(line(0, 39, 39), 2), "a missing layer is refused");
    expect(!parses(line(0, 39, 39) + line(0, 39, 39), 1), "a layer listed twice is refused");
    expect(!parses(line(1, 39, 39), 1), "a layer past the last is refused");
    expect(!parses("0 4294967462 166 0 7", 1), "an oversized type cannot wrap to EXL3");
    expect(!parses("0 166 166 0 7x", 1), "trailing junk in the blob size is refused");
    const ExpertLayer mtp{166, 166, 34101788672ULL, 2378752};
    expect(mtp.fits(35319709696ULL, 512), "the last expert ends at the section boundary");
    expect(!mtp.fits(35319709695ULL, 512), "a truncated MTP layer is refused");
    expect(!ExpertLayer{166, 166, UINT64_MAX, 7}.fits(100, 512), "the offset cannot wrap");
    expect(!ExpertLayer{166, 166, 0, UINT64_MAX}.fits(100, 512), "the layer size cannot wrap");
    expect(!parses("0 39 39 0\n", 1), "a short line is refused");
}

void test_layout() {
    const Geometry g = geometry();
    const int64_t lat = g.n_latent, ff = g.n_ff_exp;
    for (int ku : {2, 3, 4, 6, 8, 16})
        for (int kd : {4, 6}) {
            const ExpertLayer el{exl3(ku), exl3(kd), 0, 0};
            const bk::NativeExpertLayout L = expert_layout(g, el);
            // the converter's blob: up (lat in, ff out), down (ff in, lat out), then suh_u svh_u suh_d svh_d in fp16
            const size_t up = (size_t) (lat * ff * ku / 16), dn = (size_t) (ff * lat * kd / 16);
            const size_t want = up + dn + bk::cpu::exl3_gateless_vec_bytes(lat, ff);
            char what[96];
            std::snprintf(what, sizeof what, "EXL3 %d/%d half-bits: blob bytes, offsets and the relu2 cap", ku, kd);
            expect(L.bytes == want && L.up_off == 0 && L.down_off == up && L.relu2_cap == g.clamp, what);
            bk::cpu::NativeFmt f;
            std::string err;
            const bool ok = bk::cpu::native_fmt(el.gu_type, el.d_type, lat, ff, f, err) && bk::cpu::native_fmt_gateless(f, g.clamp);
            std::snprintf(what, sizeof what, "EXL3 %d/%d half-bits: the CPU tier reads the blob the card reads", ku, kd);
            expect(ok && f.bytes == L.bytes && f.up_off == L.up_off && f.down_off == L.down_off, what);
        }
    const bk::NativeExpertLayout m = expert_layout(g, ExpertLayer{39, 39, 0, 0});
    expect(m.relu2_cap == g.clamp && !expert_layer_exl3(ExpertLayer{39, 39, 0, 0}), "an MXFP4 layer stays gateless MXFP4");
}

void test_prompt_planes() {
    for (size_t rows : {512, 768, 1024, 2048, 4096, 16384}) {
        const size_t proj = rows * 18432, conv = rows * 16896, qkv = rows * 4608;
        const size_t att = rows * 4096, hidden = rows * 3072, scores = 1u << 24;
        const auto p = prompt_planes(proj, conv, qkv, att, hidden, scores);
        expect(p.conv >= proj && p.conv + conv <= p.count, "DeltaProduct planes fit");
        expect(p.conv >= 2 * hidden && p.conv + hidden <= p.count, "MTP retains the hidden rows");
        expect(p.att >= qkv && p.scores >= p.att + att && p.scores + scores <= p.count, "attention planes fit");
        expect(p.count < proj + conv + scores, "attention reuses the mixer scratch");
    }
    const auto p = prompt_planes(130, 32, 65, 16, 48, 1);
    expect(p.conv == 192 && p.att == 128 && p.scores == 192 && p.count == 240,
           "aligned planes hold a wider hidden row");
}

void test_scratch() {
    const Geometry g = geometry();
    const int64_t entries = 16 * g.n_used;
    const size_t at6 = bk::native_expert_scratch_bytes(expert_layout(g, ExpertLayer{exl3(6), exl3(6), 0, 0}), entries);
    for (int k2 : {2, 3, 4, 5, 8, 10, 16}) {
        const size_t s = bk::native_expert_scratch_bytes(expert_layout(g, ExpertLayer{exl3(k2), exl3(k2), 0, 0}), entries);
        char what[80];
        std::snprintf(what, sizeof what, "EXL3 %d half-bits needs no more scratch than the session sizes", k2);
        expect(s <= at6, what);
    }
}

}  // namespace

int main() {
    for (int width : {512, 768, 16384})
        for (int tail : {32, 320}) {
            expect(pass_chunks(width, width, 3, tail) == 1, "one full chunk");
            expect(pass_chunks(width + 1, width, 3, tail) == 1, "one-row tail");
            expect(pass_chunks(2 * width + tail, width, 3, tail) == 2, "short tail stays in windows");
            expect(pass_chunks(2 * width + tail + 1, width, 3, tail) == 3, "long tail joins the pass");
            expect(pass_chunks(4 * width + tail, width, 3, tail) == 3, "only the final pass leaves a tail");
        }
    for (int used = 1; used <= 16; ++used) {
        const int limit = bk::kPlanMaxPairs / used;
        for (int rows : {17, limit - 1, limit, limit + 1, 16384}) {
            int left = rows;
            while (left > 0) {
                const int n = expert_plan_rows(left, used);
                expect(n > 0 && n <= left && n * used <= bk::kPlanMaxPairs, "bounded EXL3 plan");
                if (n <= 0) break;
                left -= n;
            }
            expect(left == 0, "plans cover the chunk");
        }
    }
    test_parse();
    test_layout();
    test_scratch();
    test_prompt_planes();
    std::printf("mistral5 pack test: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
