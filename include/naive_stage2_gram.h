#ifndef NAIVE_STAGE2_GRAM_H
#define NAIVE_STAGE2_GRAM_H

#include "cpd_common.h"
#include "cpbw_weights.h"

// ============================================================================
// Stage 2 (Phase 1 Mid-Stage — Pure Naive Modularized):
// Full 5x5 Gaussian Kernel Matrix Evaluation via libm expf() & Per-Fold 4-Column
// Leave-One-Out Cross-Validation (LOOCV) Gram Rebuilding (3 Independent Submodules)
// ============================================================================

// ----------------------------------------------------------------------------
// [Mod 2.1] naive_build_kernels_expf_5x5()
// - Recomputes all 25 + 25 = 50 pairwise 6D Euclidean distances and calls
//   standard C library expf(-d * inv_2s2) 50 times per sigma (10x / Step = 500x expf)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void naive_build_kernels_expf_5x5(
    const float x_nu[5][6],
    const float x_de[5][6],
    float med,
    int si,
    float K_nu[5][5],
    float K_de[5][5]
) {
    float sigma = med * SIGMA_FACTORS[si];
    float inv_2s2 = 1.0f / (2.0f * sigma * sigma);
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            float d_nu = 0.0f, d_de = 0.0f;
            for (int r = 0; r < 6; r++) {
                float df1 = x_nu[i][r] - x_nu[j][r]; d_nu += df1 * df1;
                float df2 = x_nu[i][r] - x_de[j][r]; d_de += df2 * df2;
            }
            K_nu[i][j] = expf(-d_nu * inv_2s2);
            K_de[i][j] = expf(-d_de * inv_2s2);
        }
    }
}

// ----------------------------------------------------------------------------
// [Mod 2.2a] naive_loocv_gram_4col_5x5()
// - Rebuilds the 5x5 LOOCV Gram matrix H_hat[5][5] from scratch for fold k by
//   summing over the 4 non-held-out columns c != val_nu_col and c != val_de_col
//   (50x / Step, 100% aligned with MATLAB rng(9029) pairing)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void naive_loocv_gram_4col_5x5(
    const float K_nu[5][5],
    const float K_de[5][5],
    int fold_k,
    float H_hat[5][5]
) {
    int val_nu_col = fold_k;
    int val_de_col = MATLAB_CV_DE_MAP[fold_k];
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            float sum_nu = 0.0f, sum_de = 0.0f;
            for (int c = 0; c < 5; c++) {
                if (c != val_nu_col) sum_nu += K_nu[i][c] * K_nu[j][c];
                if (c != val_de_col) sum_de += K_de[i][c] * K_de[j][c];
            }
            H_hat[i][j] = 0.225f * sum_nu + 0.025f * sum_de;
        }
    }
}

// ----------------------------------------------------------------------------
// [Mod 2.2b] naive_loocv_rhs_4col_5()
// - Rebuilds the 5D LOOCV right-hand-side vector h_hat[5] for fold k by
//   summing over the 4 non-held-out columns c != val_nu_col (50x / Step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void naive_loocv_rhs_4col_5(
    const float K_nu[5][5],
    int fold_k,
    float h_hat[5]
) {
    int val_nu_col = fold_k;
    for (int i = 0; i < 5; i++) {
        float h_s = 0.0f;
        for (int c = 0; c < 5; c++) {
            if (c != val_nu_col) h_s += K_nu[i][c];
        }
        h_hat[i] = 0.25f * h_s;
    }
}

// Standalone noinline wrappers for unit testing & cycle measurement
__attribute__((noinline))
void ut_naive_mod2_1_build_kernels_expf(
    const float x_nu[5][6],
    const float x_de[5][6],
    float med,
    int si,
    float K_nu[5][5],
    float K_de[5][5]
) {
    naive_build_kernels_expf_5x5(x_nu, x_de, med, si, K_nu, K_de);
}

__attribute__((noinline))
void ut_naive_mod2_2a_loocv_gram_4col(
    const float K_nu[5][5],
    const float K_de[5][5],
    int fold_k,
    float H_hat[5][5]
) {
    naive_loocv_gram_4col_5x5(K_nu, K_de, fold_k, H_hat);
}

__attribute__((noinline))
void ut_naive_mod2_2b_loocv_rhs_4col(
    const float K_nu[5][5],
    int fold_k,
    float h_hat[5]
) {
    naive_loocv_rhs_4col_5(K_nu, fold_k, h_hat);
}

#endif // NAIVE_STAGE2_GRAM_H
