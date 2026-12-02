// OpenCAST Zero-Dependency C++17 Header for Native Hidden-State Value-MLP Inference.
// Designed for direct drop-in integration into Radiance's Shared-KV TTC Scheduler.
// Loads weights exported by `HiddenStateValueMLP.save(..., export_gguf_arch=...)`:
//   - cast.value_head.pca_mean [D]
//   - cast.value_head.pca_proj [D, d_pca]
//   - cast.value_head.w1       [d_pca, H]
//   - cast.value_head.b1       [H]
//   - cast.value_head.w2       [H, 1]
//   - cast.value_head.b2       [1]
// Latency: < 0.05 ms on CPU for D=5376, d_pca=16..32, H=32..64 (zero GPU sync needed).
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace opencast {

struct ValueHeadWeights {
    int hidden_dim = 0;   // D (e.g. 5376)
    int d_pca = 0;        // e.g. 16 or 32
    int mlp_hidden = 0;   // H (e.g. 32 or 64)
    int probe_layer = 33; // e.g. L33 for Gemma 4 31B

    std::vector<float> pca_mean;  // [D]
    std::vector<float> pca_proj;  // [D * d_pca] row-major
    std::vector<float> w1;        // [d_pca * H] row-major
    std::vector<float> b1;        // [H]
    std::vector<float> w2;        // [H]
    float b2 = 0.0f;

    bool valid() const {
        return hidden_dim > 0 && d_pca > 0 && mlp_hidden > 0 &&
               static_cast<int>(pca_mean.size()) == hidden_dim &&
               static_cast<int>(pca_proj.size()) == hidden_dim * d_pca &&
               static_cast<int>(w1.size()) == d_pca * mlp_hidden &&
               static_cast<int>(b1.size()) == mlp_hidden &&
               static_cast<int>(w2.size()) == mlp_hidden;
    }
};

// Predict V(h_t) in [0, 1] from a single FP32 residual state h_t[D].
inline float predict_value_score(const ValueHeadWeights& vh, const float* h_t) {
    if (!vh.valid() || !h_t) return 0.5f;

    double norm_sq = 0.0;
    for (int i = 0; i < vh.hidden_dim; ++i) {
        double v = static_cast<double>(h_t[i]);
        norm_sq += v * v;
    }
    const double inv_norm = 1.0 / std::max(std::sqrt(norm_sq), 1e-8);

    // 1. L2-normalize, center, and project through frozen PCA bottleneck [d_pca]
    std::vector<float> z(vh.d_pca, 0.0f);
    for (int i = 0; i < vh.hidden_dim; ++i) {
        const float xc = static_cast<float>(static_cast<double>(h_t[i]) * inv_norm) - vh.pca_mean[i];
        const float* row = &vh.pca_proj[i * vh.d_pca];
        for (int k = 0; k < vh.d_pca; ++k) {
            z[k] += xc * row[k];
        }
    }

    // 2. Hidden layer + ReLU [H]
    float logit = vh.b2;
    for (int j = 0; j < vh.mlp_hidden; ++j) {
        float acc = vh.b1[j];
        for (int k = 0; k < vh.d_pca; ++k) {
            acc += z[k] * vh.w1[k * vh.mlp_hidden + j];
        }
        const float act = acc > 0.0f ? acc : 0.0f;
        logit += act * vh.w2[j];
    }

    // 3. Sigmoid
    logit = std::max(-30.0f, std::min(30.0f, logit));
    return 1.0f / (1.0f + std::exp(-logit));
}

// Fast TTC early-prune decision for a parallel branch.
inline bool should_prune_ttc_branch(
    const ValueHeadWeights& vh,
    const float* h_t,
    float best_peer_score,
    float tau_prune = 0.25f,
    float peer_margin = 0.35f,
    float* out_score = nullptr
) {
    const float v = predict_value_score(vh, h_t);
    if (out_score) *out_score = v;
    if (v < tau_prune) return true;
    if ((best_peer_score - v) > peer_margin) return true;
    return false;
}

}  // namespace opencast
