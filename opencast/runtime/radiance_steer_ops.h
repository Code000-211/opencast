// OpenCAST v0.4 Phase-B Steering Geometry Ops (Zero-Dependency C++17 / HIP-ready)
// Supports runtime mode switching via environment variables:
//   OPENCAST_STEER_MODE = "additive" | "geodesic" | "directional_ablation"
//   OPENCAST_GATE_TAU   = float (default 0.0; cosine threshold for smooth sigmoid gate)
//   OPENCAST_GATE_SHARP = float (default 8.0; sharpness of smooth sigmoid gate)
#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace opencast_steer {

enum class SteerMode : int {
    kAdditive = 0,
    kGeodesic = 1,
    kDirectionalAblation = 2,
};

struct SteerConfig {
    SteerMode mode = SteerMode::kAdditive;
    float gate_tau = 0.0f;
    float gate_sharpness = 8.0f;
};

inline SteerConfig config_from_env() {
    SteerConfig cfg;
    if (const char* m = std::getenv("OPENCAST_STEER_MODE")) {
        if (std::strcmp(m, "geodesic") == 0) {
            cfg.mode = SteerMode::kGeodesic;
        } else if (std::strcmp(m, "directional_ablation") == 0 || std::strcmp(m, "ablation") == 0) {
            cfg.mode = SteerMode::kDirectionalAblation;
        }
    }
    if (const char* t = std::getenv("OPENCAST_GATE_TAU")) {
        cfg.gate_tau = static_cast<float>(std::atof(t));
    }
    if (const char* s = std::getenv("OPENCAST_GATE_SHARP")) {
        cfg.gate_sharpness = static_cast<float>(std::atof(s));
    }
    return cfg;
}

inline float smooth_gate(float cos_sim, float tau, float sharpness) {
    if (tau <= 0.0f) return 1.0f;
    const float z = sharpness * (cos_sim - tau);
    if (z >= 30.0f) return 1.0f;
    if (z <= -30.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-z));
}

// Apply Phase-B steering in-place to a single hidden state vector h[0..dim-1].
// `u_unit` must be a unit-L2 direction vector; `scale` is the effective steering magnitude
// (additive delta magnitude, geodesic rotation angle in radians, or ablation strength in [0, 1]).
inline void apply_steer_row(
    float* h,
    const float* u_unit,
    int dim,
    float scale,
    const SteerConfig& cfg
) {
    double h_norm2 = 0.0;
    double dot_hu = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double hi = static_cast<double>(h[i]);
        const double ui = static_cast<double>(u_unit[i]);
        h_norm2 += hi * hi;
        dot_hu += hi * ui;
    }
    const double h_norm = std::sqrt(h_norm2);
    if (h_norm < 1e-8) return;

    const float cos_sim = static_cast<float>(dot_hu / h_norm);
    const float gate = smooth_gate(cos_sim, cfg.gate_tau, cfg.gate_sharpness);
    if (gate < 1e-6f) return;

    if (cfg.mode == SteerMode::kAdditive) {
        const float eff = gate * scale;
        for (int i = 0; i < dim; ++i) {
            h[i] += eff * u_unit[i];
        }
        return;
    }

    if (cfg.mode == SteerMode::kDirectionalAblation) {
        const float eff = static_cast<float>(gate * scale * dot_hu);
        for (int i = 0; i < dim; ++i) {
            h[i] -= eff * u_unit[i];
        }
        return;
    }

    // SteerMode::kGeodesic — norm-preserving spherical rotation toward u_unit by angle theta = gate * scale
    // Decompose h = (h . u) u + h_perp; rotate in span(u, h_perp) preserving ||h||_2 exactly.
    double perp_norm2 = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double p = static_cast<double>(h[i]) - dot_hu * static_cast<double>(u_unit[i]);
        perp_norm2 += p * p;
    }
    const double perp_norm = std::sqrt(perp_norm2);
    if (perp_norm < 1e-8) return;

    const double theta = static_cast<double>(gate * scale);
    const double phi = std::atan2(dot_hu, perp_norm);
    const double phi_new = phi + theta;
    const double new_par = h_norm * std::sin(phi_new);
    const double new_perp_scale = (h_norm * std::cos(phi_new)) / perp_norm;

    for (int i = 0; i < dim; ++i) {
        const double ui = static_cast<double>(u_unit[i]);
        const double p = static_cast<double>(h[i]) - dot_hu * ui;
        h[i] = static_cast<float>(new_par * ui + new_perp_scale * p);
    }
}

}  // namespace opencast_steer
