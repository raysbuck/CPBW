#ifndef NAIVE_STAGE3_CHOL_H
#define NAIVE_STAGE3_CHOL_H

#include "naive_stage1_dist.h"
#include "naive_stage2_gram.h"

// ============================================================================
// Stage 3 (Phase 1 Back-End — Pure Naive Modularized):
// Standard 5x5 Cholesky Decomposition (with sqrtf), Forward/Backward Substitution,
// LOOCV Loss Evaluation, Grid Selection & Global Refit (5 Independent Submodules)
// ============================================================================

// ----------------------------------------------------------------------------
// [Mod 3.1] naive_chol_factor_5x5()
// - Standard lower-triangular Cholesky factorization H_hat + lambda * I_5 = L * L^T
// - Invokes 5x sqrtf() and 10x floating-point divisions per call (252x / Step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void naive_chol_factor_5x5(
    const float H_hat[5][5],
    float lambda,
    float L[5][5]
) {
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) L[i][j] = 0.0f;
        for (int j = 0; j <= i; j++) {
            float s = H_hat[i][j] + ((i == j) ? lambda : 0.0f);
            for (int c = 0; c < j; c++) s -= L[i][c] * L[j][c];
            if (i == j) L[i][j] = sqrtf(s > 1e-9f ? s : 1e-9f);
            else L[i][j] = s / L[j][j];
        }
    }
}

// ----------------------------------------------------------------------------
// [Mod 3.2] naive_chol_subst_5x5()
// - Standard forward substitution (L * y = h_hat) and backward substitution
//   (L^T * theta = y) using 10 floating-point divisions per call (252x / Step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void naive_chol_subst_5x5(
    const float L[5][5],
    const float h_hat[5],
    float theta[5]
) {
    float y[5];
    for (int i = 0; i < 5; i++) {
        float s = h_hat[i];
        for (int c = 0; c < i; c++) s -= L[i][c] * y[c];
        y[i] = s / L[i][i];
    }
    for (int i = 4; i >= 0; i--) {
        float s = y[i];
        for (int c = i + 1; c < 5; c++) s -= L[c][i] * theta[c];
        theta[i] = s / L[i][i];
    }
}

// ----------------------------------------------------------------------------
// [Mod 3.3a] naive_loocv_loss_eval()
// - Evaluates held-out fold validation loss J^(f)(sigma_s, lambda_l) (250x / Step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float naive_loocv_loss_eval(
    const float K_nu[5][5],
    const float K_de[5][5],
    int fold_k,
    const float theta[5]
) {
    int val_nu_col = fold_k;
    int val_de_col = MATLAB_CV_DE_MAP[fold_k];
    float r_nu = 0.0f, r_de = 0.0f;
    for (int i = 0; i < 5; i++) {
        r_nu += K_nu[i][val_nu_col] * theta[i];
        r_de += K_de[i][val_de_col] * theta[i];
    }
    float J = 0.45f * r_nu * r_nu + 0.05f * r_de * r_de - r_nu;
    return 0.2f * J;
}

// ----------------------------------------------------------------------------
// [Mod 3.3c] naive_cv_grid_select()
// - Selects optimal (best_si, best_li) over the 5x5 LOOCV loss table Js_cv[5][5]
//   matching MATLAB's exact column-then-row min tie-breaking (2x / Step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void naive_cv_grid_select(
    const float Js_cv[5][5],
    int *out_best_si,
    int *out_best_li
) {
    float min_per_sigma[5];
    int best_l_per_sigma[5];
    for (int si = 0; si < 5; si++) {
        float mval = Js_cv[si][0];
        int midx = 0;
        for (int li = 1; li < 5; li++) {
            if (Js_cv[si][li] < mval) {
                mval = Js_cv[si][li];
                midx = li;
            }
        }
        min_per_sigma[si] = mval;
        best_l_per_sigma[si] = midx;
    }
    int best_si = 0;
    for (int si = 1; si < 5; si++) {
        if (min_per_sigma[si] < min_per_sigma[best_si]) best_si = si;
    }
    *out_best_si = best_si;
    *out_best_li = best_l_per_sigma[best_si];
}

// ----------------------------------------------------------------------------
// [Mod 3.3b] naive_global_refit_pe()
// - Recomputes K_nu, K_de with libm expf() at optimal sigma*, builds full 5-column
//   Gram matrix H_hat and h_hat, solves via Cholesky ([Mod 3.1 & 3.2]), and
//   returns relative Pearson divergence pe (2x / Step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float naive_global_refit_pe(
    const float x_nu[5][6],
    const float x_de[5][6],
    float med,
    int best_si,
    int best_li
) {
    float K_nu[5][5], K_de[5][5];
    naive_build_kernels_expf_5x5(x_nu, x_de, med, best_si, K_nu, K_de);

    float H_hat[5][5] = {{0}}, h_hat[5] = {0};
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            float s_nu = 0.0f, s_de = 0.0f;
            for (int c = 0; c < 5; c++) {
                s_nu += K_nu[i][c] * K_nu[j][c];
                s_de += K_de[i][c] * K_de[j][c];
            }
            H_hat[i][j] = 0.18f * s_nu + 0.02f * s_de;
        }
        float hs = 0.0f;
        for (int c = 0; c < 5; c++) hs += K_nu[i][c];
        h_hat[i] = 0.2f * hs;
    }
    float L[5][5], theta[5];
    naive_chol_factor_5x5(H_hat, LAMBDA_CANDIDATES[best_li], L);
    naive_chol_subst_5x5(L, h_hat, theta);

    float pe = 0.0f;
    for (int j = 0; j < 5; j++) {
        float r_nu = 0.0f, r_de = 0.0f;
        for (int i = 0; i < 5; i++) {
            r_nu += K_nu[i][j] * theta[i];
            r_de += K_de[i][j] * theta[i];
        }
        pe += -0.5f * (0.9f * r_nu * r_nu + 0.1f * r_de * r_de) + r_nu - 0.5f;
    }
    return 0.2f * pe;
}

// ----------------------------------------------------------------------------
// Complete Single-Direction Naive RuLSIF Orchestrator (Composes Stage 1.2..Stage 3)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float solve_rulsif_direction_naive_mod(
    const float x_nu[5][6],
    const float x_de[5][6]
) {
    float pos_dists[45];
    // [Mod 1.2]
    int pos_cnt = naive_pairwise_dist_10x10(x_nu, x_de, pos_dists);
    // [Mod 1.3]
    float med = naive_bubble_sort_median_bw(pos_dists, pos_cnt);

    float Js_cv[5][5];
    for (int si = 0; si < 5; si++) {
        float K_nu[5][5], K_de[5][5];
        // [Mod 2.1]
        naive_build_kernels_expf_5x5(x_nu, x_de, med, si, K_nu, K_de);
        for (int li = 0; li < 5; li++) Js_cv[si][li] = 0.0f;

        for (int k = 0; k < 5; k++) {
            float H_hat[5][5], h_hat[5];
            // [Mod 2.2a & 2.2b]
            naive_loocv_gram_4col_5x5(K_nu, K_de, k, H_hat);
            naive_loocv_rhs_4col_5(K_nu, k, h_hat);

            for (int li = 0; li < 5; li++) {
                float L[5][5], theta[5];
                // [Mod 3.1 & 3.2]
                naive_chol_factor_5x5(H_hat, LAMBDA_CANDIDATES[li], L);
                naive_chol_subst_5x5(L, h_hat, theta);
                // [Mod 3.3a]
                Js_cv[si][li] += naive_loocv_loss_eval(K_nu, K_de, k, theta);
            }
        }
    }
    int best_si = 0, best_li = 0;
    // [Mod 3.3c]
    naive_cv_grid_select(Js_cv, &best_si, &best_li);
    // [Mod 3.3b]
    return naive_global_refit_pe(x_nu, x_de, med, best_si, best_li);
}

// ----------------------------------------------------------------------------
// Phase 1 Complete Modularized Naive CPD Step: step_naive_cpd_core_mod()
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float step_naive_cpd_core_mod(
    const float norm_stream[][3],
    int start_t
) {
    float Y_t[5][6], Y_tn[5][6];
    // [Mod 1.1]
    naive_extract_hankel_5x6(norm_stream, start_t, Y_t, Y_tn);
    float pe1 = solve_rulsif_direction_naive_mod(Y_t, Y_tn);
    float pe2 = solve_rulsif_direction_naive_mod(Y_tn, Y_t);
    return pe1 + pe2;
}

// Standalone noinline wrappers for unit testing & cycle measurement
__attribute__((noinline))
void ut_naive_mod3_1_chol_factor(
    const float H_hat[5][5],
    float lambda,
    float L[5][5]
) {
    naive_chol_factor_5x5(H_hat, lambda, L);
}

__attribute__((noinline))
void ut_naive_mod3_2_chol_subst(
    const float L[5][5],
    const float h_hat[5],
    float theta[5]
) {
    naive_chol_subst_5x5(L, h_hat, theta);
}

__attribute__((noinline))
float ut_naive_mod3_3a_loocv_loss(
    const float K_nu[5][5],
    const float K_de[5][5],
    int fold_k,
    const float theta[5]
) {
    return naive_loocv_loss_eval(K_nu, K_de, fold_k, theta);
}

__attribute__((noinline))
float ut_naive_mod3_3b_global_refit(
    const float x_nu[5][6],
    const float x_de[5][6],
    float med,
    int best_si,
    int best_li
) {
    return naive_global_refit_pe(x_nu, x_de, med, best_si, best_li);
}

__attribute__((noinline))
void ut_naive_mod3_3c_cv_grid_select(
    const float Js_cv[5][5],
    int *out_best_si,
    int *out_best_li
) {
    naive_cv_grid_select(Js_cv, out_best_si, out_best_li);
}

#endif // NAIVE_STAGE3_CHOL_H
