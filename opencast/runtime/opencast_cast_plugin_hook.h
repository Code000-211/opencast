// OpenCAST v0.6 — Header-Only C++17 ABI-46 Radiance Plugin Hook
// Supports:
//   1) OPENCAST_TAP_DIR         : Prefill last-token tap (rank 0, HC-aware stream mean)
//   2) OPENCAST_DECODE_TAP_DIR  : On-policy Decode hidden-state tap (rank 0, strided)
//   3) OPENCAST_CAST_BUNDLE     : Full Phase-Split CAST v3+ runtime directly in plugin:
//        - Prefill 1-pass Routing + Rank-32 Subspace OOD-Abstention Gate
//        - <think> Phase: Delayed Ramping (ramp_start..ramp_end) + Strong anti_overthink
//                         + Leaky-PID Loop-Breaker
//        - Answer Phase : Specialist switch + Clamped-Norm-Preserving Geodesic steering
//        - TP-safe (all ranks execute identical deterministic math on replicated b_h)
//
// Zero overhead when env vars are unset.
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
    uint32_t version;            // 1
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
    int32_t  think_phase_cap;    // max steps treated as <think> before answer switch
    float    alpha_think;
    float    alpha_answer;
    float    cnp_clamp;          // max target cosine for Clamped-Norm-Preserving geodesic
    float    pid_gain;
    float    pid_decay;
    float    ood_max_orth_res;
    float    min_route_margin;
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
            std::memcmp(hdr.magic, "OCV6", 4) != 0 || hdr.hidden_dim <= 0 ||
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
        if (K > 0) {
            ok = ok && (std::fread(ood_basis.data(), sizeof(float), K * E, fp) == K * E);
        }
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

        // Rank-K Subspace OOD Gate: ||hc - U (U^T hc)||_2 / ||hc||_2
        if (K > 0 && hdr.ood_max_orth_res > 0.0f) {
            double proj2 = 0.0;
            for (size_t k = 0; k < K; ++k) {
                const float* uk = &ood_basis[k * E];
                double dot = 0.0;
                for (size_t j = 0; j < E; ++j) dot += (double)uk[j] * (double)hc[j];
                proj2 += dot * dot;
            }
            const double res2 = std::max(0.0, norm2 - proj2);
            const double orth_res = std::sqrt(res2) / h_norm;
            if ((float)orth_res > hdr.ood_max_orth_res) {
                return -1;
            }
        }

        // Linear / multi-view route logits
        int32_t best_r = -1;
        float best_s = -1e30f;
        float second_s = -1e30f;
        for (size_t r = 0; r < R; ++r) {
            const float* wr = &router_W[r * E];
            double dot = (double)router_b[r];
            for (size_t j = 0; j < E; ++j) dot += (double)wr[j] * (double)hc[j];
            float s = (float)dot;
            if (s > best_s) {
                second_s = best_s;
                best_s = s;
                best_r = (int32_t)r;
            } else if (s > second_s) {
                second_s = s;
            }
        }
        if (best_s <= 0.0f || (best_s - second_s) < hdr.min_route_margin) {
            return -1;
        }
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

struct RuntimeState {
    int32_t active_route = 0;
    int32_t decode_step = 0;
    float   pid_integral = 0.0f;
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

// Clamped-Norm-Preserving (Geodesic) steering step on a single hidden vector h[E]:
// Preserves ||h||_2 while rotating toward unit direction v[E] by angle <= cnp_clamp.
static inline void apply_cnp_geodesic(
    float* h, const float* v, size_t E, float alpha_rel, float cnp_clamp, bool norm_preserve) {
    double h2 = 0.0, hv = 0.0, v2 = 0.0;
    for (size_t j = 0; j < E; ++j) {
        h2 += (double)h[j] * (double)h[j];
        hv += (double)h[j] * (double)v[j];
        v2 += (double)v[j] * (double)v[j];
    }
    const double h_norm = std::sqrt(std::max(h2, 1e-12));
    const double v_norm = std::sqrt(std::max(v2, 1e-12));
    const double inv_vn = 1.0 / v_norm;

    if (!norm_preserve) {
        // Additive scaled by ||h||_2 * alpha_rel (exact norm-relative scale)
        const float coeff = (float)(alpha_rel * h_norm * inv_vn);
        for (size_t j = 0; j < E; ++j) h[j] += coeff * v[j];
        return;
    }

    // Clamped-Norm-Preserving geodesic rotation along tangent component v_perp
    const double cos_cur = (hv * inv_vn) / h_norm;
    double step_mag = (double)alpha_rel;
    if (cnp_clamp > 0.0f) {
        // Cap target cosine at cnp_clamp (matching HY4-Flash cnp_p50/p75)
        const double headroom = std::max(0.0, (double)cnp_clamp - cos_cur);
        step_mag = std::min(step_mag, headroom);
    }
    if (step_mag <= 1e-6) return;

    const float coeff = (float)(step_mag * h_norm * inv_vn);
    double new2 = 0.0;
    for (size_t j = 0; j < E; ++j) {
        float nj = h[j] + coeff * v[j];
        h[j] = nj;
        new2 += (double)nj * (double)nj;
    }
    const float renorm = (float)(h_norm / std::sqrt(std::max(new2, 1e-12)));
    for (size_t j = 0; j < E; ++j) h[j] *= renorm;
}

// Compute phase-split expert & effective alpha for a decode step
static inline void compute_phase_steering(
    const Ocv6Bundle& b,
    RuntimeState& st,
    int32_t layer_idx,
    const float* h_mean,
    int32_t& out_expert,
    float& out_alpha,
    bool& out_norm_preserve) {
    out_expert = -1;
    out_alpha = 0.0f;
    out_norm_preserve = true;
    if (!b.loaded || st.active_route < 0 || st.active_route >= b.hdr.n_routes) return;

    const int32_t r = st.active_route;
    const bool in_think = (st.decode_step < b.hdr.think_phase_cap);
    if (in_think) {
        out_expert = b.route_map[(size_t)r * 3 + 1];
        if (out_expert < 0) return;
        // Delayed Ramp: starts softly at 0.25x and ramps to 1.0x between ramp_start..ramp_end
        float ramp = 0.25f;
        if (st.decode_step >= b.hdr.think_ramp_start) {
            const float span = (float)std::max(1, b.hdr.think_ramp_end - b.hdr.think_ramp_start);
            const float frac = std::min(1.0f, std::max(0.0f, (float)(st.decode_step - b.hdr.think_ramp_start) / span));
            ramp = 0.25f + 0.75f * frac;
        }
        // Leaky-PID Loop-Breaker: boost when hidden state drifts opposite to anti_overthink
        if (layer_idx == b.hdr.lo_layer && b.hdr.pid_gain > 0.0f) {
            const float* v = b.expert_dir(layer_idx, out_expert);
            if (v) {
                double h2 = 0.0, hv = 0.0;
                for (size_t j = 0; j < (size_t)b.hdr.hidden_dim; ++j) {
                    h2 += (double)h_mean[j] * (double)h_mean[j];
                    hv += (double)h_mean[j] * (double)v[j];
                }
                const float cos_ao = (float)(hv / std::sqrt(std::max(h2, 1e-12)));
                const float err = std::max(0.0f, -cos_ao - 0.04f);
                st.pid_integral = b.hdr.pid_decay * st.pid_integral + err;
            }
        }
        out_alpha = b.hdr.alpha_think * (ramp + b.hdr.pid_gain * st.pid_integral);
        // HY4-Flash insight: Expert 0 (anti_overthink) is strongest in additive mode
        out_norm_preserve = (out_expert != 0);
    } else {
        out_expert = b.route_map[(size_t)r * 3 + 2];
        if (out_expert < 0) return;
        out_alpha = b.hdr.alpha_answer;
        out_norm_preserve = true;  // Clamped-Norm-Preserving geodesic on specialists
    }
}

static inline Ocv6Bundle& global_bundle() {
    static Ocv6Bundle inst;
    static std::once_flag once;
    std::call_once(once, []() {
        const char* p = std::getenv("OPENCAST_CAST_BUNDLE");
        if (p && *p) {
            if (inst.load_file(p)) {
                std::fprintf(stderr,
                    "[OpenCAST v0.6] Loaded CAST v3+ bundle '%s' (L=%d..%d, rL=%d, a_think=%.4f, a_ans=%.4f, ramp=%d..%d, cnp=%.3f)\n",
                    p, inst.hdr.lo_layer, inst.hdr.hi_layer, inst.hdr.router_layer,
                    inst.hdr.alpha_think, inst.hdr.alpha_answer,
                    inst.hdr.think_ramp_start, inst.hdr.think_ramp_end, inst.hdr.cnp_clamp);
            }
        }
    });
    return inst;
}

static inline RuntimeState& global_state() {
    static thread_local RuntimeState st;
    return st;
}

}  // namespace opencast_v06

// Convenience macro/function for Radiance ABI-46 plugins (when RAD_ABI_VERSION is in scope)
#ifdef RAD_ABI_VERSION
namespace opencast_v06 {

static inline void plugin_layer_hook(
    RadCtx* c,
    const RadBatch* batch,
    rad_buf b_h,
    int64_t E,
    int64_t HC,
    int64_t li,
    int64_t T) {
    static const char* const prefill_tap = std::getenv("OPENCAST_TAP_DIR");
    static const char* const decode_tap = std::getenv("OPENCAST_DECODE_TAP_DIR");
    static const char* const bundle_env = std::getenv("OPENCAST_CAST_BUNDLE");
    if ((!prefill_tap || !*prefill_tap) && (!decode_tap || !*decode_tap) && (!bundle_env || !*bundle_env)) {
        return;
    }
    if (T <= 0 || E <= 0) return;
    if (HC <= 0) HC = 1;
    void* d_ptr = rad_buf_ptr(c, b_h);
    if (!d_ptr) return;

    const int rank = rad_rank(c);
    const bool is_prefill = (batch->phase == RAD_PHASE_PREFILL && batch->n_out > 0);
    const bool is_decode = (batch->phase == RAD_PHASE_DECODE);
    RadStream st_gpu = rad_stream(c);

    // 1) Prefill Tap (rank 0 only)
    if (prefill_tap && *prefill_tap && rank == 0 && is_prefill) {
        std::vector<uint16_t> h_wide((size_t)(HC * E));
        const size_t byte_off = (size_t)(T - 1) * (size_t)HC * (size_t)E * 2;
        if (rad_memcpy_async(h_wide.data(), (const char*)d_ptr + byte_off, (int64_t)(HC * E * 2), st_gpu) >= 0 &&
            rad_stream_sync(st_gpu) >= 0) {
            std::vector<uint16_t> h_mean((size_t)E);
            const float inv_hc = 1.0f / (float)HC;
            for (int64_t j = 0; j < E; ++j) {
                float acc = 0.0f;
                for (int64_t s = 0; s < HC; ++s) acc += bf16_to_f32(h_wide[(size_t)(s * E + j)]);
                h_mean[(size_t)j] = f32_to_bf16(acc * inv_hc);
            }
            char fpath[512];
            std::snprintf(fpath, sizeof(fpath), "%s/layer_%02d.bf16", prefill_tap, (int)li);
            if (FILE* fp = std::fopen(fpath, "ab")) {
                std::fwrite(h_mean.data(), 2, (size_t)E, fp);
                std::fclose(fp);
            }
        }
    }

    // 2) On-Policy Decode Tap (rank 0 only, strided every N decode tokens)
    if (decode_tap && *decode_tap && rank == 0 && is_decode) {
        static thread_local int64_t d_counter = 0;
        static const int64_t stride = []() {
            const char* s = std::getenv("OPENCAST_DECODE_TAP_STRIDE");
            int v = s ? std::atoi(s) : 8;
            return (int64_t)(v > 0 ? v : 8);
        }();
        if (li == 0) ++d_counter;
        if ((d_counter % stride) == 0) {
            std::vector<uint16_t> h_wide((size_t)(HC * E));
            const size_t byte_off = (size_t)(T - 1) * (size_t)HC * (size_t)E * 2;
            if (rad_memcpy_async(h_wide.data(), (const char*)d_ptr + byte_off, (int64_t)(HC * E * 2), st_gpu) >= 0 &&
                rad_stream_sync(st_gpu) >= 0) {
                std::vector<uint16_t> h_mean((size_t)E);
                const float inv_hc = 1.0f / (float)HC;
                for (int64_t j = 0; j < E; ++j) {
                    float acc = 0.0f;
                    for (int64_t s = 0; s < HC; ++s) acc += bf16_to_f32(h_wide[(size_t)(s * E + j)]);
                    h_mean[(size_t)j] = f32_to_bf16(acc * inv_hc);
                }
                char fpath[512];
                std::snprintf(fpath, sizeof(fpath), "%s/decode_layer_%02d.bf16", decode_tap, (int)li);
                if (FILE* fp = std::fopen(fpath, "ab")) {
                    std::fwrite(h_mean.data(), 2, (size_t)E, fp);
                    std::fclose(fp);
                }
            }
        }
    }

    // 3) Live Phase-Split CAST v3+ Steering (all ranks deterministically for TP safety!)
    if (bundle_env && *bundle_env) {
        const Ocv6Bundle& b = global_bundle();
        if (!b.loaded || b.hdr.hidden_dim != (int32_t)E) return;
        RuntimeState& rstate = global_state();

        if (is_prefill && (int32_t)li == b.hdr.router_layer) {
            std::vector<uint16_t> h_wide((size_t)(HC * E));
            const size_t byte_off = (size_t)(T - 1) * (size_t)HC * (size_t)E * 2;
            if (rad_memcpy_async(h_wide.data(), (const char*)d_ptr + byte_off, (int64_t)(HC * E * 2), st_gpu) >= 0 &&
                rad_stream_sync(st_gpu) >= 0) {
                std::vector<float> h_mean((size_t)E, 0.0f);
                const float inv_hc = 1.0f / (float)HC;
                for (int64_t j = 0; j < E; ++j) {
                    float acc = 0.0f;
                    for (int64_t s = 0; s < HC; ++s) acc += bf16_to_f32(h_wide[(size_t)(s * E + j)]);
                    h_mean[(size_t)j] = acc * inv_hc;
                }
                rstate.active_route = b.route_hidden(h_mean.data());
                rstate.decode_step = 0;
                rstate.pid_integral = 0.0f;
            }
        } else if (is_decode && (int32_t)li >= b.hdr.lo_layer && (int32_t)li <= b.hdr.hi_layer) {
            if ((int32_t)li == b.hdr.lo_layer) {
                ++rstate.decode_step;
            }
            if (rstate.active_route < 0) return;

            // Steer each active token row in decode batch (usually T = 1..4)
            std::vector<uint16_t> h_buf((size_t)(T * HC * E));
            const int64_t total_bytes = T * HC * E * 2;
            if (rad_memcpy_async(h_buf.data(), d_ptr, total_bytes, st_gpu) < 0 ||
                rad_stream_sync(st_gpu) < 0) {
                return;
            }
            std::vector<float> h_row((size_t)E);
            bool modified = false;
            for (int64_t t = 0; t < T; ++t) {
                // Compute stream mean for phase/PID check
                const float inv_hc = 1.0f / (float)HC;
                for (int64_t j = 0; j < E; ++j) {
                    float acc = 0.0f;
                    for (int64_t s = 0; s < HC; ++s) {
                        acc += bf16_to_f32(h_buf[(size_t)((t * HC + s) * E + j)]);
                    }
                    h_row[(size_t)j] = acc * inv_hc;
                }
                int32_t expert_idx = -1;
                float eff_alpha = 0.0f;
                bool norm_pres = true;
                compute_phase_steering(b, rstate, (int32_t)li, h_row.data(), expert_idx, eff_alpha, norm_pres);
                const float* v = b.expert_dir((int32_t)li, expert_idx);
                if (!v || eff_alpha <= 1e-6f) continue;

                // Apply to every stream s in 0..HC-1
                for (int64_t s = 0; s < HC; ++s) {
                    const size_t base = (size_t)((t * HC + s) * E);
                    for (int64_t j = 0; j < E; ++j) h_row[(size_t)j] = bf16_to_f32(h_buf[base + (size_t)j]);
                    apply_cnp_geodesic(h_row.data(), v, (size_t)E, eff_alpha, b.hdr.cnp_clamp, norm_pres);
                    for (int64_t j = 0; j < E; ++j) h_buf[base + (size_t)j] = f32_to_bf16(h_row[(size_t)j]);
                }
                modified = true;
            }
            if (modified) {
                rad_memcpy_async(d_ptr, h_buf.data(), total_bytes, st_gpu);
                rad_stream_sync(st_gpu);
            }
        }
    }
}

}  // namespace opencast_v06
#endif
