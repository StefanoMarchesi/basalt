// src/models/mistral5/prompt_products.hpp - chunk projections and the row limit of a grouped EXL3 plan.
#pragma once

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {

// Offsets in floats. DeltaProduct and the MLP each use two planes. Sparse attention only
// needs QKV, then the indexer's normalized input (later the attention output) and the scores.
// The final hidden rows survive the MTP key update beside its projection in the first plane.
struct PromptPlanes {
    size_t conv, att, scores, count;
};

inline PromptPlanes prompt_planes(size_t proj, size_t conv, size_t qkv, size_t att, size_t hidden, size_t scores) {
    const auto aligned = [](size_t n) { return (n + 63) / 64 * 64; };
    const size_t second = aligned(proj);
    const size_t output = aligned(qkv);
    const size_t index = output + aligned(std::max(att, hidden));
    return {second, output, index, std::max(second + std::max(conv, hidden), index + scores)};
}

// A pass keeps the same window tail even when the memory budget reduces its chunk width.
inline int pass_chunks(int rows, int width, int capacity, int tail) {
    const int count = std::min(capacity, (rows + width - 1) / width);
    return count > 1 && rows - (count - 1) * width <= tail ? count - 1 : count;
}

inline int expert_plan_rows(int rows, int used) {
    return std::min(rows, kernels::kPlanMaxPairs / used);
}

// Only the plan is sliced. Token and destination indices are relative to the start of each slice.
inline void prompt_exl3(const kernels::NativeExpertLayout& layout, int experts, int used,
                        const unsigned long long* blobs, const int32_t* ids, const float* lat, int rows,
                        unsigned long long* ptr, int32_t* start, int32_t* ng, int32_t* dst, int32_t* tok,
                        void* scratch, float* out, void* stream) {
    for (int r = 0; r < rows;) {
        const int n = expert_plan_rows(rows - r, used), pairs = n * used;
        kernels::moe_plan(ids + r * used, n, used, experts, blobs, ptr, start, ng, dst, tok, stream);
        const size_t offset = (size_t) r * layout.n_embd;
        kernels::native_expert_grouped(layout, ptr, start, ng, dst, tok, std::min(pairs, experts), pairs,
                                       lat + offset, scratch, out + offset * used, stream);
        r += n;
    }
}

// A single matrix with identity destination rows. The caller shares bounds {0, rows} with the MXFP8 products.
inline void prompt_mmq(prefill::mmq::Context& ctx, int type, const void* weights, int64_t n, int64_t k,
                       const float* x, int rows, void* xq, const int32_t* bounds, const int32_t* identity,
                       float* y, void* stream) {
    namespace mmq = prefill::mmq;
    mmq::quantize(x, nullptr, xq, type, k, k, rows, stream);
    mmq::Product p;
    p.w = weights;
    p.type = type;
    p.w_rows = n;
    p.w_cols = k;
    p.expert_bytes = mmq::matrix_bytes(type, n, k);
    p.n = 1;
    p.xq = xq;
    p.bounds = bounds;
    p.ids = identity;
    p.total_rows = p.max_rows = rows;
    p.dst = y;
    p.ld_dst = n;
    ctx.run(p, stream);
}

}  // namespace basalt::models::mistral5
