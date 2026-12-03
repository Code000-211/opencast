// OpenCAST v0.6.1 — Header-Only C++17 ABI-46 Radiance Plugin Hook
//
// Fixes over v0.6.0 (see examples/opencast_v06_10arch/README.md):
//   * State is kept PER SEQUENCE (keyed by RadBatch::seq_ids), not in one shared thread_local,
//     so 4 concurrent requests no longer reset each other's phase / route.
//   * The think -> answer switch is driven by the real `</think>` token (RadBatch::token_ids,
//     bundle header `think_end_id`), not by a fixed step counter.
//   * Prefill routing reads the last row of EACH prefill sequence (cu_seqlens), not of the packed batch.
//
// Env:
//   OPENCAST_TAP_DIR / OPENCAST_DECODE_TAP_DIR (+ _STRIDE) : taps for calibration (rank 0)
//   OPENCAST_CAST_BUNDLE=/path/model.ocv6                  : live phase-split steering (all ranks)
//   OPENCAST_HOOK_DEBUG=1                                  : log route / phase transitions (rank 0)
// Zero overhead when no variable is set.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace opencast_v06 {

struct Ocv6Header {
    char     magic[4];           // "OCV6"
    uint32_t version;            // 2
    int32_t  n_layers;
    int32_t  hidden_dim;
    int32_t  n_routes;
    int32_t  n_experts;
    int32_t  router_layer;
    int32_t  lo_layer;
    int32_t  hi_layer;
    int32_t  ood_rank;
    int32_t  think_ramp_start;
    int32_t  think_ramp_end;
    int32_t  think_phase_cap;    // fallback only: used when think_end_id < 0
    float    alpha_think;
    float    alpha_answer;       // 0 => no steering in the answer phase
    float    cnp_clamp;
    float    pid_gain;
    float    pid_decay;
    float    ood_max_orth_res;
    float    min_route_margin;
    int32_t  think_end_id;       // token id of `</think>` (-1 = unknown -> step-cap fallback)
    int32_t  reserved;
};

struct Ocv6Bundle {
    bool               loaded = false;
    Ocv6Header         hdr{};
    std::vector<float> router_mu;    // [E]
    std::vector<float> router_W;     // [R * E]
    std::vector<float> router_b;     // [R]
    std::vector<int32_t> route_map;  // [R * 3] -> (prefill, think, answer)
    std::vector<float> ood_basis;    // [ood_rank * E]
    std::vector<float> dirs;         // [n_band * n_experts * E]

    bool load_file(const char* path) {
        if (!path || !*path) return false;
        FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;
        if (std::fread(&hdr, sizeof(Ocv6Header), 1, fp) != 1 ||
            std::memcmp(hdr.magic, "OCV6", 4) != 0 || hdr.version != 2 || hdr.hidden_dim <= 0 ||
            hdr.n_routes <= 0 || hdr.n_experts <= 0 || hdr.hi_layer < hdr.lo_layer) {
            std::fclose(fp);
            return false;
        }
        const size_t E = (size_t)hdr.hidden_dim;
        const size_t R = (size_t)hdr.n_routes;
        const size_t X = (size_t)hdr.n_experts;
        const size_t K = (size_t)std::max(0, hdr.ood_rank);
        const size_t B = (size_t)(hdr.hi_layer - hdr.lo_layer + 1);

        router_mu.resize(E);
        router_W.resize(R * E);
        router_b.resize(R);
        route_map.resize(R * 3);
        ood_basis.resize(K * E);
        dirs.resize(B * X * E);

        bool ok = true;
        ok = ok && (std::fread(router_mu.data(), sizeof(float), E, fp) == E);
        ok = ok && (std::fread(router_W.data(), sizeof(float), R * E, fp) == R * E);
        ok = ok && (std::fread(router_b.data(), sizeof(float), R, fp) == R);
        ok = ok && (std::fread(route_map.data(), sizeof(int32_t), R * 3, fp) == R * 3);
        if (K > 0) ok = ok && (std::fread(ood_basis.data(), sizeof(float), K * E, fp) == K * E);
        ok = ok && (std::fread(dirs.data(), sizeof(float), B * X * E, fp) == B * X * E);
        std::fclose(fp);
        loaded = ok;
        return ok;
    }

    // Returns route index [0..R-1] or -1 if OOD / abstained
    int32_t route_hidden(const float* h) const {
        if (!loaded) return -1;
        const size_t E = (size_t)hdr.hidden_dim;
        const size_t R = (size_t)hdr.n_routes;
        const size_t K = (size_t)std::max(0, hdr.ood_rank);

        std::vector<float> hc(E);
        double norm2 = 0.0;
        for (size_t j = 0; j < E; ++j) {
            float d = h[j] - router_mu[j];
            hc[j] = d;
            norm2 += (double)d * (double)d;
        }
        const double h_norm = std::sqrt(std::max(norm2, 1e-12));

        if (K > 0 && hdr.ood_max_orth_res > 0.0f) {
            double proj2 = 0.0;
            for (size_t k = 0; k < K; ++k) {
                const float* uk = &ood_basis[k * E];
                double dot = 0.0;
                for (size_t j = 0; j < E; ++j) dot += (double)uk[j] * (double)hc[j];
                proj2 += dot * dot;
            }
            const double res2 = std::max(0.0, norm2 - proj2);
            if ((float)(std::sqrt(res2) / h_norm) > hdr.ood_max_orth_res) return -1;
        }

        int32_t best_r = -1;
        float best_s = -1e30f, second_s = -1e30f;
        for (size_t r = 0; r < R; ++r) {
            const float* wr = &router_W[r * E];
            double dot = (double)router_b[r];
            for (size_t j = 0; j < E; ++j) dot += (double)wr[j] * (double)hc[j];
            const float s = (float)dot;
            if (s > best_s) { second_s = best_s; best_s = s; best_r = (int32_t)r; }
            else if (s > second_s) { second_s = s; }
        }
        if (best_s <= 0.0f || (best_s - second_s) < hdr.min_route_margin) return -1;
        return best_r;
    }

    const float* expert_dir(int32_t layer_idx, int32_t expert_idx) const {
        if (layer_idx < hdr.lo_layer || layer_idx > hdr.hi_layer) return nullptr;
        if (expert_idx < 0 || expert_idx >= hdr.n_experts) return nullptr;
        const size_t bi = (size_t)(layer_idx - hdr.lo_layer);
        const size_t E = (size_t)hdr.hidden_dim;
        return &dirs[(bi * (size_t)hdr.n_experts + (size_t)expert_idx) * E];
    }
};

// ---------------------------------------------------------------- per-sequence state
struct SeqState {
    int64_t  id = -1;
    int32_t  route = -1;       // -1 = bypass (no steering for this sequence)
    int32_t  step = 0;         // decode steps in the current phase
    bool     answered = false; // true after `</think>` was seen
    float    pid = 0.0f;
    uint64_t last_use = 0;
};

struct SeqTable {
    std::vector<SeqState> v;
    uint64_t clock = 0;

    SeqState* find(int64_t id) {
        for (auto& s : v) if (s.id == id) { s.last_use = ++clock; return &s; }
        return nullptr;
    }
    SeqState& reset(int64_t id, int32_t route) {
        SeqState* s = find(id);
        if (!s) {
            if (v.size() >= 64) {  // evict least recently used
                size_t oldest = 0;
                for (size_t i = 1; i < v.size(); ++i) if (v[i].last_use < v[oldest].last_use) oldest = i;
                v[oldest] = SeqState{};
                s = &v[oldest];
            } else {
                v.emplace_back();
                s = &v.back();
            }
        }
        *s = SeqState{};
        s->id = id;
        s->route = route;
        s->last_use = ++clock;
        return *s;
    }
};

struct RowPlan {
    int32_t expert = -1;
    float   alpha = 0.0f;
    bool    norm_preserve = true;
};

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Clamped-Norm-Preserving (Geodesic) step on one hidden vector h[E] toward unit direction v[E].
static inline void apply_cnp_geodesic(
    float* h, const float* v, size_t E, float alpha_rel, float cnp_clamp, bool norm_preserve) {
    double h2 = 0.0, hv = 0.0, v2 = 0.0;
    for (size_t j = 0; j < E; ++j) {
        h2 += (double)h[j] * (double)h[j];
        hv += (double)h[j] * (double)v[j];
        v2 += (double)v[j] * (double)v[j];
    }
    const double h_norm = std::sqrt(std::max(h2, 1e-12));
    const double inv_vn = 1.0 / std::sqrt(std::max(v2, 1e-12));

    if (!norm_preserve) {
        const float coeff = (float)(alpha_rel * h_norm * inv_vn);
        for (size_t j = 0; j < E; ++j) h[j] += coeff * v[j];
        return;
    }
    const double cos_cur = (hv * inv_vn) / h_norm;
    double step_mag = (double)alpha_rel;
    if (cnp_clamp > 0.0f) step_mag = std::min(step_mag, std::max(0.0, (double)cnp_clamp - cos_cur));
    if (step_mag <= 1e-6) return;

    const float coeff = (float)(step_mag * h_norm * inv_vn);
    double new2 = 0.0;
    for (size_t j = 0; j < E; ++j) {
        h[j] += coeff * v[j];
        new2 += (double)h[j] * (double)h[j];
    }
    const float renorm = (float)(h_norm / std::sqrt(std::max(new2, 1e-12)));
    for (size_t j = 0; j < E; ++j) h[j] *= renorm;
}

// Advance one decode step of one sequence and return the steering plan for its rows.
//   saw_think_end : `</think>` appeared among this sequence's token ids this step
//   h_mean        : stream-mean hidden of the sequence's first row at layer lo_layer (for the PID)
static inline RowPlan plan_row(
    const Ocv6Bundle& b, SeqState& st, bool saw_think_end, const float* h_mean) {
    RowPlan out;
    if (!b.loaded || st.route < 0 || st.route >= b.hdr.n_routes) return out;

    if (!st.answered) {
        const bool by_token = saw_think_end;
        const bool by_cap = (b.hdr.think_end_id < 0 && st.step >= b.hdr.think_phase_cap);
        if (by_token || by_cap) { st.answered = true; st.step = 0; }
    }
    const int32_t r = st.route;
    ++st.step;

    if (!st.answered) {
        out.expert = b.route_map[(size_t)r * 3 + 1];
        if (out.expert < 0) return out;
        float ramp = 0.25f;
        if (st.step >= b.hdr.think_ramp_start) {
            const float span = (float)std::max(1, b.hdr.think_ramp_end - b.hdr.think_ramp_start);
            const float frac = std::min(1.0f, std::max(0.0f, (float)(st.step - b.hdr.think_ramp_start) / span));
            ramp = 0.25f + 0.75f * frac;
        }
        if (b.hdr.pid_gain > 0.0f && h_mean) {
            const float* v = b.expert_dir(b.hdr.lo_layer, out.expert);
            if (v) {
                double h2 = 0.0, hv = 0.0;
                for (size_t j = 0; j < (size_t)b.hdr.hidden_dim; ++j) {
                    h2 += (double)h_mean[j] * (double)h_mean[j];
                    hv += (double)h_mean[j] * (double)v[j];
                }
                const float cos_ao = (float)(hv / std::sqrt(std::max(h2, 1e-12)));
                st.pid = b.hdr.pid_decay * st.pid + std::max(0.0f, -cos_ao - 0.04f);
            }
        }
        out.alpha = b.hdr.alpha_think * (ramp + b.hdr.pid_gain * st.pid);
        out.norm_preserve = (out.expert != 0);  // expert 0 (anti_overthink) additive, specialists geodesic
    } else {
        out.expert = b.route_map[(size_t)r * 3 + 2];
        if (out.expert < 0 || b.hdr.alpha_answer <= 0.0f) { out.expert = -1; return out; }
        out.alpha = b.hdr.alpha_answer;
        out.norm_preserve = true;
    }
    return out;
}

static inline Ocv6Bundle& global_bundle() {
    static Ocv6Bundle inst;
    static std::once_flag once;
    std::call_once(once, []() {
        const char* p = std::getenv("OPENCAST_CAST_BUNDLE");
        if (p && *p) {
            if (inst.load_file(p)) {
                std::fprintf(stderr,
                    "[OpenCAST v0.6.1] Loaded bundle '%s' (L=%d..%d, rL=%d, a_think=%.4f, a_ans=%.4f, ramp=%d..%d, think_end_id=%d)\n",
                    p, inst.hdr.lo_layer, inst.hdr.hi_layer, inst.hdr.router_layer,
                    inst.hdr.alpha_think, inst.hdr.alpha_answer,
                    inst.hdr.think_ramp_start, inst.hdr.think_ramp_end, inst.hdr.think_end_id);
            } else {
                std::fprintf(stderr, "[OpenCAST v0.6.1] FAILED to load bundle '%s' (version 2 required)\n", p);
            }
        }
    });
    return inst;
}

static inline SeqTable& seq_table() {
    static thread_local SeqTable t;
    return t;
}

}  // namespace opencast_v06

// ------------------------------------------------------------------ Radiance glue (ABI-46)
#ifdef RAD_ABI_VERSION
namespace opencast_v06 {

static inline bool d2h(RadCtx* c, void* dst, const void* src, size_t bytes) {
    RadStream st = rad_stream(c);
    return rad_memcpy_async(dst, src, (int64_t)bytes, st) >= 0 && rad_stream_sync(st) >= 0;
}

static inline bool h2d(RadCtx* c, void* dst, const void* src, size_t bytes) {
    RadStream st = rad_stream(c);
    return rad_memcpy_async(dst, src, (int64_t)bytes, st) >= 0 && rad_stream_sync(st) >= 0;
}

// Stream-mean of one wide row (HC streams of E bf16 values) into float[E].
static inline void stream_mean(const uint16_t* wide, int64_t HC, int64_t E, float* out) {
    const float inv = 1.0f / (float)HC;
    for (int64_t j = 0; j < E; ++j) {
        float acc = 0.0f;
        for (int64_t s = 0; s < HC; ++s) acc += bf16_to_f32(wide[(size_t)(s * E + j)]);
        out[j] = acc * inv;
    }
}

struct HostBatch {
    int64_t              step = -1;
    std::vector<int32_t> cu;   // [n_seq + 1]
    std::vector<int32_t> seq;  // [n_seq]
    std::vector<int32_t> tok;  // [n_tok_decode]
    std::vector<RowPlan> plan; // per decode row
    bool                 ok = false;
};

static inline HostBatch& host_batch() {
    static thread_local HostBatch hb;
    return hb;
}

static inline bool refresh_host_batch(RadCtx* c, const RadBatch* batch, HostBatch& hb) {
    if (hb.step == (int64_t)batch->step && hb.ok) return true;
    hb.step = (int64_t)batch->step;
    hb.ok = false;
    const int64_t n_seq = batch->n_seq;
    const int64_t n_tokd = std::max<int64_t>(0, batch->n_tok_decode);
    if (n_seq <= 0 || !batch->cu_seqlens || !batch->seq_ids) return false;
    hb.cu.assign((size_t)n_seq + 1, 0);
    hb.seq.assign((size_t)n_seq, 0);
    hb.tok.assign((size_t)n_tokd, 0);
    hb.plan.assign((size_t)n_tokd, RowPlan{});
    if (!d2h(c, hb.cu.data(), batch->cu_seqlens, (size_t)(n_seq + 1) * 4)) return false;
    if (!d2h(c, hb.seq.data(), batch->seq_ids, (size_t)n_seq * 4)) return false;
    if (n_tokd > 0 && batch->token_ids &&
        !d2h(c, hb.tok.data(), batch->token_ids, (size_t)n_tokd * 4)) return false;
    hb.ok = true;
    return true;
}

static inline void plugin_layer_hook(
    RadCtx* c, const RadBatch* batch, rad_buf b_h, int64_t E, int64_t HC, int64_t li, int64_t T) {
    static const char* const prefill_tap = std::getenv("OPENCAST_TAP_DIR");
    static const char* const decode_tap = std::getenv("OPENCAST_DECODE_TAP_DIR");
    static const char* const bundle_env = std::getenv("OPENCAST_CAST_BUNDLE");
    static const bool debug = std::getenv("OPENCAST_HOOK_DEBUG") != nullptr;
    if ((!prefill_tap || !*prefill_tap) && (!decode_tap || !*decode_tap) && (!bundle_env || !*bundle_env)) return;
    if (T <= 0 || E <= 0 || batch->draft_pass != 0) return;
    if (HC <= 0) HC = 1;
    char* d_ptr = (char*)rad_buf_ptr(c, b_h);
    if (!d_ptr) return;
    const size_t row_bytes = (size_t)(HC * E) * 2;
    const int rank = rad_rank(c);

    // ---- calibration taps (rank 0): last token of the step, stream-mean ----
    const bool is_prefill_final = (batch->phase == RAD_PHASE_PREFILL && batch->n_out > 0);
    const bool is_decode_only = (batch->phase == RAD_PHASE_DECODE);
    if (rank == 0 && ((prefill_tap && *prefill_tap && is_prefill_final) ||
                      (decode_tap && *decode_tap && is_decode_only))) {
        static thread_local int64_t d_counter = 0;
        static const int64_t stride = []() {
            const char* s = std::getenv("OPENCAST_DECODE_TAP_STRIDE");
            const int v = s ? std::atoi(s) : 8;
            return (int64_t)(v > 0 ? v : 8);
        }();
        bool take = true;
        const char* dir = prefill_tap;
        const char* fmt = "%s/layer_%02d.bf16";
        if (is_decode_only) {
            dir = decode_tap;
            fmt = "%s/decode_layer_%02d.bf16";
            if (li == 0) ++d_counter;
            take = ((d_counter % stride) == 0);
        }
        if (take && dir && *dir) {
            std::vector<uint16_t> wide((size_t)(HC * E));
            if (d2h(c, wide.data(), d_ptr + (size_t)(T - 1) * row_bytes, row_bytes)) {
                std::vector<float> mean((size_t)E);
                stream_mean(wide.data(), HC, E, mean.data());
                std::vector<uint16_t> out((size_t)E);
                for (int64_t j = 0; j < E; ++j) out[(size_t)j] = f32_to_bf16(mean[(size_t)j]);
                char fpath[512];
                std::snprintf(fpath, sizeof(fpath), fmt, dir, (int)li);
                if (FILE* fp = std::fopen(fpath, "ab")) {
                    std::fwrite(out.data(), 2, (size_t)E, fp);
                    std::fclose(fp);
                }
            }
        }
    }

    // ---- live phase-split steering (every rank runs identical deterministic math) ----
    if (!bundle_env || !*bundle_env) return;
    const Ocv6Bundle& b = global_bundle();
    if (!b.loaded || b.hdr.hidden_dim != (int32_t)E) return;
    const bool in_router = ((int32_t)li == b.hdr.router_layer);
    const bool in_band = ((int32_t)li >= b.hdr.lo_layer && (int32_t)li <= b.hdr.hi_layer);
    if (!in_router && !in_band) return;

    HostBatch& hb = host_batch();
    if (!refresh_host_batch(c, batch, hb)) return;
    SeqTable& tab = seq_table();
    const int64_t n_seq = batch->n_seq;
    const int64_t n_dec = std::max<int64_t>(0, batch->n_seq_decode);
    const int64_t n_tokd = std::max<int64_t>(0, batch->n_tok_decode);

    // Prefill sequences (all sequences after the decode ones): route from each sequence's last row.
    if (in_router) {
        for (int64_t s = n_dec; s < n_seq; ++s) {
            const int64_t last_row = (int64_t)hb.cu[(size_t)s + 1] - 1;
            if (last_row < 0 || last_row >= T) continue;
            std::vector<uint16_t> wide((size_t)(HC * E));
            if (!d2h(c, wide.data(), d_ptr + (size_t)last_row * row_bytes, row_bytes)) continue;
            std::vector<float> mean((size_t)E);
            stream_mean(wide.data(), HC, E, mean.data());
            const int32_t route = b.route_hidden(mean.data());
            tab.reset((int64_t)hb.seq[(size_t)s], route);
            if (debug && rank == 0) {
                std::fprintf(stderr, "[OCV6] seq=%d prefill route=%d\n", (int)hb.seq[(size_t)s], (int)route);
            }
        }
    }

    // Decode: plan once at the first band layer, apply at every band layer.
    if (in_band && n_dec > 0 && n_tokd > 0) {
        if ((int32_t)li == b.hdr.lo_layer) {
            for (int64_t s = 0; s < n_dec; ++s) {
                const int32_t r0 = hb.cu[(size_t)s], r1 = hb.cu[(size_t)s + 1];
                SeqState* st = tab.find((int64_t)hb.seq[(size_t)s]);
                if (!st || r1 <= r0 || r0 < 0 || r1 > n_tokd) continue;
                bool saw_end = false;
                if (b.hdr.think_end_id >= 0 && !st->answered) {
                    for (int32_t r = r0; r < r1; ++r) saw_end = saw_end || (hb.tok[(size_t)r] == b.hdr.think_end_id);
                }
                std::vector<uint16_t> wide((size_t)(HC * E));
                std::vector<float> mean((size_t)E, 0.0f);
                if (d2h(c, wide.data(), d_ptr + (size_t)r0 * row_bytes, row_bytes)) {
                    stream_mean(wide.data(), HC, E, mean.data());
                }
                const bool was_answered = st->answered;
                const RowPlan rp = plan_row(b, *st, saw_end, mean.data());
                if (debug && rank == 0 && !was_answered && st->answered) {
                    std::fprintf(stderr, "[OCV6] seq=%d think_end seen (by %s)\n", (int)hb.seq[(size_t)s],
                                 saw_end ? "token" : "step-cap");
                }
                for (int32_t r = r0; r < r1; ++r) hb.plan[(size_t)r] = rp;
            }
        }
        // apply
        std::vector<uint16_t> buf((size_t)n_tokd * (size_t)(HC * E));
        bool any = false;
        for (int64_t r = 0; r < n_tokd; ++r) if (hb.plan[(size_t)r].expert >= 0) { any = true; break; }
        if (!any) return;
        if (!d2h(c, buf.data(), d_ptr, (size_t)n_tokd * row_bytes)) return;
        std::vector<float> row((size_t)E);
        bool modified = false;
        for (int64_t r = 0; r < n_tokd; ++r) {
            const RowPlan& rp = hb.plan[(size_t)r];
            if (rp.expert < 0 || rp.alpha <= 1e-6f) continue;
            const float* v = b.expert_dir((int32_t)li, rp.expert);
            if (!v) continue;
            for (int64_t s = 0; s < HC; ++s) {
                uint16_t* base = &buf[(size_t)((r * HC + s) * E)];
                for (int64_t j = 0; j < E; ++j) row[(size_t)j] = bf16_to_f32(base[j]);
                apply_cnp_geodesic(row.data(), v, (size_t)E, rp.alpha, b.hdr.cnp_clamp, rp.norm_preserve);
                for (int64_t j = 0; j < E; ++j) base[j] = f32_to_bf16(row[(size_t)j]);
            }
            modified = true;
        }
        if (modified) h2d(c, d_ptr, buf.data(), (size_t)n_tokd * row_bytes);
    }
}

}  // namespace opencast_v06
#endif
