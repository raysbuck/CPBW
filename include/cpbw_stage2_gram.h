#ifndef CPBW_STAGE2_GRAM_H
#define CPBW_STAGE2_GRAM_H

#include "cpd_common.h"
#include "cpbw_weights.h"

// ============================================================================
// Stage 2 (Phase 1 Mid-Stage): Range-Reduced 4th-Order Horner Reciprocal Kernel
// & MATLAB rng(9029)-Aligned Rank-1 LOOCV Gram Downdating (Theorems 2a & 3 — Eq. 6–8)
// In-Place Reused Stack: K_nu/de (204B, 10x) + G_nu/de (232B, 10x) + H_hat (120B, 50x)
// ============================================================================

// ----------------------------------------------------------------------------
// [Mod 2A] fast_recip_kernel(u) (defined in cpd_common.h, aliased here as mod2a)
// - Evaluates K_tilde(u) = (P_4(u/4))^-4 using 4th-order Horner polynomial + 1x VDIV.F32
// - Uniform error <= 7.012e-5 on [0, inf), 0x expf() calls (350x / step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float mod2a_fast_recip_kernel(float u) {
    return fast_recip_kernel(u);
}

// ----------------------------------------------------------------------------
// [Mod 2.1] build_kernels_5x5()
// - Exploits K_nu[i][i] == 1.0f and K_nu[i][j] == K_nu[j][i] (only 10 upper-triangle evals)
// - Evaluates 25 entries of K_de[5][5] -> Total 35 kernel evaluations per sigma (350/step vs 500)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void build_kernels_5x5(
    const float D_nu[5][5],
    const float D_de[5][5],
    float med,
    int si,
    float K_nu[5][5],
    float K_de[5][5],
    int use_horner
) {
    float sigma = med * SIGMA_FACTORS[si];
    float inv_2s2 = 0.5f / (sigma * sigma);
    for (int i = 0; i < 5; i++) {
        K_nu[i][i] = 1.0f;
        for (int j = i + 1; j < 5; j++) {
            float u = D_nu[i][j] * inv_2s2;
            float kv = use_horner ? mod2a_fast_recip_kernel(u) : expf(-u);
            K_nu[i][j] = kv;
            K_nu[j][i] = kv;
        }
        for (int j = 0; j < 5; j++) {
            float u = D_de[i][j] * inv_2s2;
            K_de[i][j] = use_horner ? mod2a_fast_recip_kernel(u) : expf(-u);
        }
    }
}

// ----------------------------------------------------------------------------
// [Mod 2.2a] compute_full_gram_5x5()
// - Precomputes lower-triangular 5x5 global Gram matrices G_nu = K_nu * K_nu^T
//   and G_de = K_de * K_de^T (15 entries each) plus row-sum vector h_sum[5]
//   outside the 5-fold cross-validation loop (10x / step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void compute_full_gram_5x5(
    const float K_nu[5][5],
    const float K_de[5][5],
    float G_nu[5][5],
    float G_de[5][5],
    float h_sum[5]
) {
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j <= i; j++) {
            float s_nu = 0.0f, s_de = 0.0f;
            for (int k = 0; k < 5; k++) {
                s_nu += K_nu[i][k] * K_nu[j][k];
                s_de += K_de[i][k] * K_de[j][k];
            }
            G_nu[i][j] = s_nu;
            G_de[i][j] = s_de;
        }
        float hs = 0.0f;
        for (int k = 0; k < 5; k++) {
            hs += K_nu[i][k];
        }
        h_sum[i] = hs;
    }
}

// ----------------------------------------------------------------------------
// [Mod 2.2b] rank1_loocv_downdate()
// - Exact MATLAB rng(9029) relative fold pairing: c_nu = k, c_de = MATLAB_CV_DE_MAP[k]
// - Subtracts held-out rank-1 outer product in O(n^2) (saves 70.0% Gram MACs, 50x / step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void rank1_loocv_downdate(
    const float G_nu[5][5],
    const float G_de[5][5],
    const float h_sum[5],
    const float K_nu[5][5],
    const float K_de[5][5],
    int fold_k,
    float H_hat[5][5],
    float h_hat[5]
) {
    int c_nu = fold_k;
    int c_de = MATLAB_CV_DE_MAP[fold_k];
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j <= i; j++) {
            H_hat[i][j] = 0.225f * (G_nu[i][j] - K_nu[i][c_nu] * K_nu[j][c_nu]) +
                          0.025f * (G_de[i][j] - K_de[i][c_de] * K_de[j][c_de]);
        }
        h_hat[i] = 0.25f * (h_sum[i] - K_nu[i][c_nu]);
    }
}

// Standalone noinline wrappers for independent unit testing & cycle measurement
__attribute__((noinline))
float ut_mod2a_fast_recip_kernel(float u) {
    return mod2a_fast_recip_kernel(u);
}

__attribute__((noinline))
void ut_mod2_1_build_kernels_5x5(
    const float D_nu[5][5],
    const float D_de[5][5],
    float med,
    int si,
    float K_nu[5][5],
    float K_de[5][5],
    int use_horner
) {
    build_kernels_5x5(D_nu, D_de, med, si, K_nu, K_de, use_horner);
}

__attribute__((noinline))
void ut_mod2_2a_compute_full_gram_5x5(
    const float K_nu[5][5],
    const float K_de[5][5],
    float G_nu[5][5],
    float G_de[5][5],
    float h_sum[5]
) {
    compute_full_gram_5x5(K_nu, K_de, G_nu, G_de, h_sum);
}

__attribute__((noinline))
void ut_mod2_2b_rank1_loocv_downdate(
    const float G_nu[5][5],
    const float G_de[5][5],
    const float h_sum[5],
    const float K_nu[5][5],
    const float K_de[5][5],
    int fold_k,
    float H_hat[5][5],
    float h_hat[5]
) {
    rank1_loocv_downdate(G_nu, G_de, h_sum, K_nu, K_de, fold_k, H_hat, h_hat);
}

#endif // CPBW_STAGE2_GRAM_H
