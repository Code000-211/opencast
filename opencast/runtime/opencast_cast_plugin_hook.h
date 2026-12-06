// OpenCAST v0.7 — Header-Only C++17 ABI-46 Radiance Plugin Hook
//
// Backward-compatible with `.ocv6` v2 and v3 bundles:
//   * Per-sequence state keyed by RadBatch::seq_ids (safe for concurrent requests).
//   * Think -> answer switch driven by real `</think>` token (`think_end_id`) or step-cap fallback.
//   * Prefill Soft Top-2 Multi-Label Routing (never blends with bypass; falls back to hard top-1 in v2).
//   * Think phase: Closed-Loop Leaky-PID modulated by live decode cosine drift (compact 64-dim
//     per-sequence unit sketch ring buffer) + smooth `think_exit` + consecutive-drift `loop_brake`.
//   * Answer phase: Soft Top-2 Geodesic Blending of Lowdin-orthogonal experts with per-expert
//     `expert_alpha_answer[e]` and per-expert per-layer `expert_target_cos[e, l]` CNP clamping.
//
// Env:
//   OPENCAST_TAP_DIR / OPENCAST_DECODE_TAP_DIR (+ _STRIDE) : taps for calibration (rank 0)
//   OPENCAST_CAST_BUNDLE=/path/model.ocv6                  : live phase-split steering (all ranks)
//   OPENCAST_HOOK_DEBUG=1                                  : log route / top2 / phase / PID-drift (rank 0)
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

static constexpr uint32_t OCV6_V3_FLAG_THINK_EXIT = 1u << 0;
static constexpr uint32_t OCV6_V3_FLAG_LOOP_BRAKE = 1u << 1;

static inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

struct Ocv6Header {
    char     magic[4];           // "OCV6"
    uint32_t version;            // 2 or 3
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
    float    alpha_answer;       // 0 => no steering in the answer phase (v2 default)
    float    cnp_clamp;
    float    pid_gain;
    float    pid_decay;
    float    ood_max_orth_res;
    float    min_route_margin;
    int32_t  think_end_id;       // token id of `</think>` (-1 = unknown -> step-cap fallback)
    int32_t  reserved;
};
static_assert(sizeof(Ocv6Header) == 88, "Ocv6Header must be 88 bytes");

struct Ocv6V3Header {
    float    soft_top2_tau = 0.0f;       // >0 enables soft top-2 blending
    float    soft_top2_min_ratio = 1.0f; // min s2/s1 ratio to blend top-2
    int32_t  drift_window = 0;           // ring-buffer window for cos(h_t, h_{t-k}); 0 = v2 PID
    float    drift_cos_thresh = 0.85f;   // live decode cosine drift threshold for PID
    int32_t  think_exit_start = 0;       // decode step after which think_exit activates
    float    think_exit_scale = 0.0f;    // max think_exit injection scale
    float    loop_brake_thresh = 0.94f;  // consecutive drift threshold for loop_brake
    float    loop_brake_scale = 0.0f;    // loop_brake injection scale
    uint32_t flags = 0;                  // bit0: think_exit_dirs, bit1: loop_brake_dirs
    int32_t  reserved0 = 0;
    int32_t  reserved1 = 0;
    int32_t  reserved2 = 0;
};
static_assert(sizeof(Ocv6V3Header) == 48, "Ocv6V3Header must be 48 bytes");

struct RouteDecision {
    int32_t r1 = -1;     // primary route [0..R-1] or -1 (bypass / OOD)
    int32_t r2 = -1;     // optional secondary route for soft top-2 (-1 = hard top-1)
    float   w1 = 1.0f;   // primary weight (w1 + w2 == 1.0 when r1 >= 0)
    float   w2 = 0.0f;   // secondary weight
    float   s1 = 0.0f;   // primary score
    float   s2 = 0.0f;   // secondary score
};

struct Ocv6Bundle {
    bool                 loaded = false;
    Ocv6Header           hdr{};
    Ocv6V3Header         v3_hdr{};
    std::vector<float>   router_mu;            // [E]
    std::vector<float>   router_W;             // [R * E]
    std::vector<float>   router_b;             // [R]
    std::vector<int32_t> route_map;            // [R * 3] -> (prefill, think, answer)
    std::vector<float>   ood_basis;            // [ood_rank * E]
    std::vector<float>   dirs;                 // [B * X * E]
    // v3 extension buffers (always populated; filled with v2 defaults when version == 2)
    std::vector<float>   expert_alpha_answer;  // [X]
    std::vector<float>   expert_target_cos;    // [X * B]
    std::vector<float>   think_exit_dirs;      // [B * E] (empty if not present)
    std::vector<float>   loop_brake_dirs;      // [B * E] (empty if not present)

    bool load_file(const char* path) {
        loaded = false;
        if (!path || !*path) return false;
        FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;
        if (std::fread(&hdr, sizeof(Ocv6Header), 1, fp) != 1 ||
            std::memcmp(hdr.magic, "OCV6", 4) != 0 ||
            (hdr.version != 2 && hdr.version != 3) ||
            hdr.hidden_dim <= 0 || hdr.n_routes <= 0 || hdr.n_experts <= 0 ||
            hdr.hi_layer < hdr.lo_layer) {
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

        v3_hdr = Ocv6V3Header{};
        think_exit_dirs.clear();
        loop_brake_dirs.clear();

        if (ok && hdr.version == 2) {
            expert_alpha_answer.assign(X, hdr.alpha_answer);
            expert_target_cos.assign(X * B, hdr.cnp_clamp);
        } else if (ok && hdr.version == 3) {
            ok = ok && (std::fread(&v3_hdr, sizeof(Ocv6V3Header), 1, fp) == 1);
            expert_alpha_answer.resize(X);
            expert_target_cos.resize(X * B);
            ok = ok && (std::fread(expert_alpha_answer.data(), sizeof(float), X, fp) == X);
            ok = ok && (std::fread(expert_target_cos.data(), sizeof(float), X * B, fp) == X * B);
            if (ok && (v3_hdr.flags & OCV6_V3_FLAG_THINK_EXIT)) {
                std::vector<uint16_t> raw_fp16(B * E);
                ok = ok && (std::fread(raw_fp16.data(), sizeof(uint16_t), B * E, fp) == B * E);
                if (ok) {
                    think_exit_dirs.resize(B * E);
                    for (size_t i = 0; i < B * E; ++i) think_exit_dirs[i] = fp16_to_f32(raw_fp16[i]);
                }
            }
            if (ok && (v3_hdr.flags & OCV6_V3_FLAG_LOOP_BRAKE)) {
                std::vector<uint16_t> raw_fp16(B * E);
                ok = ok && (std::fread(raw_fp16.data(), sizeof(uint16_t), B * E, fp) == B * E);
                if (ok) {
                    loop_brake_dirs.resize(B * E);
                    for (size_t i = 0; i < B * E; ++i) loop_brake_dirs[i] = fp16_to_f32(raw_fp16[i]);
                }
            }
        }
        std::fclose(fp);
        loaded = ok;
        return ok;
    }

    // Soft Top-2 Multi-Label Routing (never blends with bypass; hard top-1 when tau <= 0 or v2).
    RouteDecision route_hidden_top2(const float* h) const {
        RouteDecision out;
        if (!loaded || !h) return out;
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
            if ((float)(std::sqrt(res2) / h_norm) > hdr.ood_max_orth_res) return out;
        }

        int32_t best_r = -1, second_r = -1;
        float best_s = -1e30f, second_s = -1e30f;
        for (size_t r = 0; r < R; ++r) {
            const float* wr = &router_W[r * E];
            double dot = (double)router_b[r];
            for (size_t j = 0; j < E; ++j) dot += (double)wr[j] * (double)hc[j];
            const float s = (float)dot;
            if (s > best_s) {
                second_s = best_s;
                second_r = best_r;
                best_s = s;
                best_r = (int32_t)r;
            } else if (s > second_s) {
                second_s = s;
                second_r = (int32_t)r;
            }
        }
        if (best_s <= 0.0f || (best_s - second_s) < hdr.min_route_margin) return out;

        out.r1 = best_r;
        out.s1 = best_s;
        out.w1 = 1.0f;
        out.r2 = -1;
        out.w2 = 0.0f;

        if (hdr.version >= 3 && v3_hdr.soft_top2_tau > 0.0f &&
            second_r >= 0 && second_s > 0.0f &&
            second_s >= best_s * v3_hdr.soft_top2_min_ratio) {
            const double diff = (double)(second_s - best_s) / (double)v3_hdr.soft_top2_tau;
            const double e2 = std::exp(std::max(-40.0, std::min(0.0, diff)));
            out.r2 = second_r;
            out.s2 = second_s;
            out.w1 = (float)(1.0 / (1.0 + e2));
            out.w2 = (float)(e2 / (1.0 + e2));
        }
        return out;
    }

    // Backward-compatible v2 API: returns primary route [0..R-1] or -1 if OOD / abstained.
    int32_t route_hidden(const float* h) const {
        return route_hidden_top2(h).r1;
    }

    const float* expert_dir(int32_t layer_idx, int32_t expert_idx) const {
        if (layer_idx < hdr.lo_layer || layer_idx > hdr.hi_layer) return nullptr;
        if (expert_idx < 0 || expert_idx >= hdr.n_experts) return nullptr;
        const size_t bi = (size_t)(layer_idx - hdr.lo_layer);
        const size_t E = (size_t)hdr.hidden_dim;
        return &dirs[(bi * (size_t)hdr.n_experts + (size_t)expert_idx) * E];
    }

    float expert_answer_alpha(int32_t expert_idx) const {
        if (expert_idx < 0 || expert_idx >= hdr.n_experts) return 0.0f;
        if ((size_t)expert_idx < expert_alpha_answer.size()) return expert_alpha_answer[(size_t)expert_idx];
        return hdr.alpha_answer;
    }

    float expert_cnp_clamp(int32_t layer_idx, int32_t expert_idx) const {
        if (layer_idx < hdr.lo_layer || layer_idx > hdr.hi_layer) return hdr.cnp_clamp;
        if (expert_idx < 0 || expert_idx >= hdr.n_experts) return hdr.cnp_clamp;
        const size_t B = (size_t)(hdr.hi_layer - hdr.lo_layer + 1);
        const size_t bi = (size_t)(layer_idx - hdr.lo_layer);
        const size_t idx = (size_t)expert_idx * B + bi;
        if (idx < expert_target_cos.size()) return expert_target_cos[idx];
        return hdr.cnp_clamp;
    }

    bool has_think_exit() const { return !think_exit_dirs.empty(); }
    bool has_loop_brake() const { return !loop_brake_dirs.empty(); }

    const float* think_exit_dir(int32_t layer_idx) const {
        if (think_exit_dirs.empty() || layer_idx < hdr.lo_layer || layer_idx > hdr.hi_layer) return nullptr;
        const size_t bi = (size_t)(layer_idx - hdr.lo_layer);
        return &think_exit_dirs[bi * (size_t)hdr.hidden_dim];
    }

    const float* loop_brake_dir(int32_t layer_idx) const {
        if (loop_brake_dirs.empty() || layer_idx < hdr.lo_layer || layer_idx > hdr.hi_layer) return nullptr;
        const size_t bi = (size_t)(layer_idx - hdr.lo_layer);
        return &loop_brake_dirs[bi * (size_t)hdr.hidden_dim];
    }
};

// ---------------------------------------------------------------- per-sequence state
struct SeqState {
    static constexpr int32_t kSketchDim = 64;
    static constexpr int32_t kMaxDriftWin = 16;

    int64_t  id = -1;
    int32_t  route = -1;       // primary route (-1 = bypass)
    int32_t  route2 = -1;      // secondary route for soft top-2 (-1 = hard top-1)
    float    w1 = 1.0f;
    float    w2 = 0.0f;
    int32_t  step = 0;         // decode steps in the current phase
    bool     answered = false; // true after `</think>` was seen
    float    pid = 0.0f;
    float    last_drift_cos = 0.0f;
    int32_t  consec_loop = 0;
    int32_t  ring_pos = 0;
    int32_t  ring_count = 0;
    float    sketch_ring[kMaxDriftWin][kSketchDim]{};
    uint64_t last_use = 0;
};

struct SeqTable {
    std::vector<SeqState> v;
    uint64_t clock = 0;

    SeqState* find(int64_t id) {
        for (auto& s : v) if (s.id == id) { s.last_use = ++clock; return &s; }
        return nullptr;
    }

    SeqState& reset(int64_t id, const RouteDecision& rd) {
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
        s->route = rd.r1;
        s->route2 = rd.r2;
        s->w1 = rd.w1;
        s->w2 = rd.w2;
        s->last_use = ++clock;
        return *s;
    }

    // Backward-compatible v2 overload
    SeqState& reset(int64_t id, int32_t route) {
        RouteDecision rd;
        rd.r1 = route;
        rd.w1 = 1.0f;
        return reset(id, rd);
    }
};

struct RowPlan {
    int32_t expert = -1;
    float   alpha = 0.0f;
    bool    norm_preserve = true;
    int32_t expert2 = -1;
    float   alpha2 = 0.0f;
    float   think_exit_alpha = 0.0f;
    float   loop_brake_alpha = 0.0f;

    bool active() const {
        return (expert >= 0 && alpha > 1e-6f) ||
               (expert2 >= 0 && alpha2 > 1e-6f) ||
               (think_exit_alpha > 1e-6f) ||
               (loop_brake_alpha > 1e-6f);
    }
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

// Folded 64-dim unit sketch of hidden vector h[E] + max cosine against recent ring window.
static inline float update_decode_drift_sketch(
    SeqState& st, const float* h, size_t E, int32_t window) {
    float sketch[SeqState::kSketchDim] = {};
    for (size_t j = 0; j < E; ++j) {
        sketch[j & (SeqState::kSketchDim - 1)] += h[j];
    }
    double norm2 = 0.0;
    for (int32_t d = 0; d < SeqState::kSketchDim; ++d) norm2 += (double)sketch[d] * (double)sketch[d];
    const float inv_n = (float)(1.0 / std::sqrt(std::max(norm2, 1e-12)));
    for (int32_t d = 0; d < SeqState::kSketchDim; ++d) sketch[d] *= inv_n;

    const int32_t win = std::max(1, std::min(window, SeqState::kMaxDriftWin));
    const int32_t avail = std::min(st.ring_count, win);
    float max_cos = 0.0f;
    for (int32_t k = 1; k <= avail; ++k) {
        const int32_t slot = (st.ring_pos - k + SeqState::kMaxDriftWin * 2) % SeqState::kMaxDriftWin;
        double dot = 0.0;
        for (int32_t d = 0; d < SeqState::kSketchDim; ++d) {
            dot += (double)sketch[d] * (double)st.sketch_ring[slot][d];
        }
        if ((float)dot > max_cos) max_cos = (float)dot;
    }

    const int32_t dst = st.ring_pos % SeqState::kMaxDriftWin;
    std::memcpy(st.sketch_ring[dst], sketch, sizeof(sketch));
    st.ring_pos = (st.ring_pos + 1) % SeqState::kMaxDriftWin;
    if (st.ring_count < SeqState::kMaxDriftWin) ++st.ring_count;
    return max_cos;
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
//   h_mean        : stream-mean hidden of the sequence's first row at layer lo_layer (for PID/drift)
static inline RowPlan plan_row(
    const Ocv6Bundle& b, SeqState& st, bool saw_think_end, const float* h_mean) {
    RowPlan out;
    if (!b.loaded || st.route < 0 || st.route >= b.hdr.n_routes) return out;

    if (!st.answered) {
        const bool by_token = saw_think_end;
        const bool by_cap = (b.hdr.think_end_id < 0 && st.step >= b.hdr.think_phase_cap);
        if (by_token || by_cap) {
            st.answered = true;
            st.step = 0;
            st.consec_loop = 0;
        }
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

        if (b.hdr.version >= 3 && b.v3_hdr.drift_window > 0 && h_mean) {
            // Closed-Loop Leaky-PID driven by live decode cosine drift
            const float drift_cos = update_decode_drift_sketch(
                st, h_mean, (size_t)b.hdr.hidden_dim, b.v3_hdr.drift_window);
            st.last_drift_cos = drift_cos;
            const float drift_err = std::max(0.0f, drift_cos - b.v3_hdr.drift_cos_thresh);
            st.pid = b.hdr.pid_decay * st.pid + drift_err;
            if (drift_cos >= b.v3_hdr.loop_brake_thresh) {
                ++st.consec_loop;
            } else {
                st.consec_loop = 0;
            }
        } else if (b.hdr.pid_gain > 0.0f && h_mean) {
            // Backward-compatible v2 PID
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

        // Smooth think_exit injection after think_exit_start (anti_overthink expert 0 only;
        // protects TTC specialists like deep_reasoning while loop_brake still guards all routes)
        if (b.hdr.version >= 3 && out.expert == 0 && b.has_think_exit() &&
            b.v3_hdr.think_exit_scale > 0.0f && st.step >= b.v3_hdr.think_exit_start) {
            const float exit_ramp = std::min(1.0f, (float)(st.step - b.v3_hdr.think_exit_start + 1) / 64.0f);
            const float pid_boost = std::min(1.0f, 0.35f + st.pid);
            out.think_exit_alpha = b.v3_hdr.think_exit_scale * exit_ramp * pid_boost;
        }
        // Loop brake fires when consecutive decode drift exceeds loop_brake_thresh
        if (b.hdr.version >= 3 && b.has_loop_brake() && b.v3_hdr.loop_brake_scale > 0.0f &&
            st.consec_loop >= 2) {
            out.loop_brake_alpha = b.v3_hdr.loop_brake_scale;
        }
    } else {
        const int32_t e1 = b.route_map[(size_t)r * 3 + 2];
        const float a1 = b.expert_answer_alpha(e1);
        if (e1 < 0 || a1 <= 0.0f) return out;

        out.expert = e1;
        out.alpha = a1;
        out.norm_preserve = true;

        // Soft Top-2 Geodesic Blending for orthogonal answer experts (never blends with bypass)
        if (b.hdr.version >= 3 && st.route2 >= 0 && st.route2 < b.hdr.n_routes && st.w2 > 1e-5f) {
            const int32_t e2 = b.route_map[(size_t)st.route2 * 3 + 2];
            const float a2 = b.expert_answer_alpha(e2);
            if (e2 >= 0 && e2 != e1 && a2 > 0.0f) {
                out.alpha = st.w1 * a1;
                out.expert2 = e2;
                out.alpha2 = st.w2 * a2;
            }
        }
    }
    return out;
}

// Apply a planned RowPlan to one float[E] hidden vector at layer `li`.
static inline bool apply_row_plan(
    const Ocv6Bundle& b, int32_t li, const RowPlan& rp, float* row, size_t E) {
    bool modified = false;
    if (rp.expert >= 0 && rp.alpha > 1e-6f) {
        if (const float* v = b.expert_dir(li, rp.expert)) {
            const float clamp = b.expert_cnp_clamp(li, rp.expert);
            apply_cnp_geodesic(row, v, E, rp.alpha, clamp, rp.norm_preserve);
            modified = true;
        }
    }
    if (rp.expert2 >= 0 && rp.alpha2 > 1e-6f) {
        if (const float* v2 = b.expert_dir(li, rp.expert2)) {
            const float clamp2 = b.expert_cnp_clamp(li, rp.expert2);
            apply_cnp_geodesic(row, v2, E, rp.alpha2, clamp2, true);
            modified = true;
        }
    }
    if (rp.think_exit_alpha > 1e-6f) {
        if (const float* vte = b.think_exit_dir(li)) {
            apply_cnp_geodesic(row, vte, E, rp.think_exit_alpha, b.hdr.cnp_clamp, true);
            modified = true;
        }
    }
    if (rp.loop_brake_alpha > 1e-6f) {
        if (const float* vlb = b.loop_brake_dir(li)) {
            apply_cnp_geodesic(row, vlb, E, rp.loop_brake_alpha, b.hdr.cnp_clamp, true);
            modified = true;
        }
    }
    return modified;
}

static inline Ocv6Bundle& global_bundle() {
    static Ocv6Bundle inst;
    static std::once_flag once;
    std::call_once(once, []() {
        const char* p = std::getenv("OPENCAST_CAST_BUNDLE");
        if (p && *p) {
            if (inst.load_file(p)) {
                std::fprintf(stderr,
                    "[OpenCAST v0.7] Loaded v%u bundle '%s' (L=%d..%d, rL=%d, a_think=%.4f, a_ans=%.4f, "
                    "ramp=%d..%d, think_end_id=%d, top2_tau=%.3f, drift_win=%d, te=%d, lb=%d)\n",
                    inst.hdr.version, p, inst.hdr.lo_layer, inst.hdr.hi_layer, inst.hdr.router_layer,
                    inst.hdr.alpha_think, inst.hdr.alpha_answer,
                    inst.hdr.think_ramp_start, inst.hdr.think_ramp_end, inst.hdr.think_end_id,
                    inst.v3_hdr.soft_top2_tau, inst.v3_hdr.drift_window,
                    inst.has_think_exit() ? 1 : 0, inst.has_loop_brake() ? 1 : 0);
            } else {
                std::fprintf(stderr, "[OpenCAST v0.7] FAILED to load bundle '%s' (version 2 or 3 required)\n", p);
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
            const RouteDecision rd = b.route_hidden_top2(mean.data());
            tab.reset((int64_t)hb.seq[(size_t)s], rd);
            if (debug && rank == 0) {
                std::fprintf(stderr, "[OCV7] seq=%d prefill r1=%d(w=%.2f) r2=%d(w=%.2f)\n",
                             (int)hb.seq[(size_t)s], (int)rd.r1, rd.w1, (int)rd.r2, rd.w2);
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
                if (debug && rank == 0) {
                    if (!was_answered && st->answered) {
                        std::fprintf(stderr, "[OCV7] seq=%d phase->answer (%s) pid=%.3f drift=%.3f\n",
                                     (int)hb.seq[(size_t)s], saw_end ? "token" : "step-cap",
                                     st->pid, st->last_drift_cos);
                    } else if (!st->answered && (rp.loop_brake_alpha > 0.0f || (st->step % 128 == 0))) {
                        std::fprintf(stderr, "[OCV7] seq=%d think step=%d pid=%.3f drift=%.3f a=%.4f te=%.4f lb=%.4f\n",
                                     (int)hb.seq[(size_t)s], (int)st->step, st->pid, st->last_drift_cos,
                                     rp.alpha, rp.think_exit_alpha, rp.loop_brake_alpha);
                    }
                }
                for (int32_t r = r0; r < r1; ++r) hb.plan[(size_t)r] = rp;
            }
        }
        // apply
        bool any = false;
        for (int64_t r = 0; r < n_tokd; ++r) if (hb.plan[(size_t)r].active()) { any = true; break; }
        if (!any) return;
        std::vector<uint16_t> buf((size_t)n_tokd * (size_t)(HC * E));
        if (!d2h(c, buf.data(), d_ptr, (size_t)n_tokd * row_bytes)) return;
        std::vector<float> row((size_t)E);
        bool modified = false;
        for (int64_t r = 0; r < n_tokd; ++r) {
            const RowPlan& rp = hb.plan[(size_t)r];
            if (!rp.active()) continue;
            for (int64_t s = 0; s < HC; ++s) {
                uint16_t* base = &buf[(size_t)((r * HC + s) * E)];
                for (int64_t j = 0; j < E; ++j) row[(size_t)j] = bf16_to_f32(base[j]);
                if (apply_row_plan(b, (int32_t)li, rp, row.data(), (size_t)E)) {
                    for (int64_t j = 0; j < E; ++j) base[j] = f32_to_bf16(row[(size_t)j]);
                    modified = true;
                }
            }
        }
        if (modified) h2d(c, d_ptr, buf.data(), (size_t)n_tokd * row_bytes);
    }
}

}  // namespace opencast_v06
#endif
