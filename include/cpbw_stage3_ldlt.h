#ifndef CPBW_STAGE3_LDLT_H
#define CPBW_STAGE3_LDLT_H

#include "cpd_common.h"
#include "cpbw_weights.h"
#include "cpbw_stage1_dist.h"
#include "cpbw_stage2_gram.h"

// ============================================================================
// Stage 3 (Phase 1 Back-End): Square-Root-Free 5x5 In-Register LDL^T Solver,
// 32-Register File Capacity Cliff & Global Refit (Theorems 2b & 2c — Eq. 9–11)
// In-Register Closure: R_LDL(5) = 5*(5+3)/2 = 20 <= 32 S-Regs (0 Spill, 0x VSQRT)
// ============================================================================

// ----------------------------------------------------------------------------
// [Mod 3.1] ldlt_factor_5x5()
// - Computes unit lower-triangular L (10 strict-lower entries) and reciprocal
//   diagonal D^-1 (5 entries) for A = H_hat + lambda * I_5 = L * D * L^T
// - Uses only 5x VDIV.F32 and 0x VSQRT.F32 (eliminates 1,260 sqrtf/step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void ldlt_factor_5x5(
    const float A[5][5],
    float lambda,
    float L_low[10],
    float D_inv[5]
) {
    float d0 = A[0][0] + lambda;
    if (d0 < 1e-9f) d0 = 1e-9f;
    float di0 = 1.0f / d0;
    float l10 = A[1][0] * di0;
    float l20 = A[2][0] * di0;
    float l30 = A[3][0] * di0;
    float l40 = A[4][0] * di0;

    float d1 = (A[1][1] + lambda) - l10 * l10 * d0;
    if (d1 < 1e-9f) d1 = 1e-9f;
    float di1 = 1.0f / d1;
    float l21 = (A[2][1] - l20 * l10 * d0) * di1;
    float l31 = (A[3][1] - l30 * l10 * d0) * di1;
    float l41 = (A[4][1] - l40 * l10 * d0) * di1;

    float d2 = (A[2][2] + lambda) - l20 * l20 * d0 - l21 * l21 * d1;
    if (d2 < 1e-9f) d2 = 1e-9f;
    float di2 = 1.0f / d2;
    float l32 = (A[3][2] - l30 * l20 * d0 - l31 * l21 * d1) * di2;
    float l42 = (A[4][2] - l40 * l20 * d0 - l41 * l21 * d1) * di2;

    float d3 = (A[3][3] + lambda) - l30 * l30 * d0 - l31 * l31 * d1 - l32 * l32 * d2;
    if (d3 < 1e-9f) d3 = 1e-9f;
    float di3 = 1.0f / d3;
    float l43 = (A[4][3] - l40 * l30 * d0 - l41 * l31 * d1 - l42 * l32 * d2) * di3;

    float d4 = (A[4][4] + lambda) - l40 * l40 * d0 - l41 * l41 * d1 - l42 * l42 * d2 - l43 * l43 * d3;
    if (d4 < 1e-9f) d4 = 1e-9f;
    float di4 = 1.0f / d4;

    L_low[0] = l10; L_low[1] = l20; L_low[2] = l30; L_low[3] = l40;
    L_low[4] = l21; L_low[5] = l31; L_low[6] = l41;
    L_low[7] = l32; L_low[8] = l42;
    L_low[9] = l43;
    D_inv[0] = di0; D_inv[1] = di1; D_inv[2] = di2; D_inv[3] = di3; D_inv[4] = di4;
}

// ----------------------------------------------------------------------------
// [Mod 3.2] ldlt_subst_5x5()
// - Unrolled branchless forward substitution (L * z = b), diagonal scaling,
//   and backward substitution (L^T * theta = D^-1 * z) in FPU registers
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void ldlt_subst_5x5(
    const float L_low[10],
    const float D_inv[5],
    const float b[5],
    float x[5]
) {
    float l10 = L_low[0], l20 = L_low[1], l30 = L_low[2], l40 = L_low[3];
    float l21 = L_low[4], l31 = L_low[5], l41 = L_low[6];
    float l32 = L_low[7], l42 = L_low[8], l43 = L_low[9];
    float di0 = D_inv[0], di1 = D_inv[1], di2 = D_inv[2], di3 = D_inv[3], di4 = D_inv[4];

    float z0 = b[0];
    float z1 = b[1] - l10 * z0;
    float z2 = b[2] - l20 * z0 - l21 * z1;
    float z3 = b[3] - l30 * z0 - l31 * z1 - l32 * z2;
    float z4 = b[4] - l40 * z0 - l41 * z1 - l42 * z2 - l43 * z3;

    float x4 = z4 * di4;
    float x3 = z3 * di3 - l43 * x4;
    float x2 = z2 * di2 - l32 * x3 - l42 * x4;
    float x1 = z1 * di1 - l21 * x2 - l31 * x3 - l41 * x4;
    float x0 = z0 * di0 - l10 * x1 - l20 * x2 - l30 * x3 - l40 * x4;

    x[0] = x0; x[1] = x1; x[2] = x2; x[3] = x3; x[4] = x4;
}

// ----------------------------------------------------------------------------
// [Mod 3.3a] loocv_loss_eval()
// - Evaluates held-out fold validation loss J^(f)(sigma_s, lambda_l) (250x / step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float loocv_loss_eval(
    const float K_nu[5][5],
    const float K_de[5][5],
    int fold_k,
    const float theta[5]
) {
    int c_nu = fold_k;
    int c_de = MATLAB_CV_DE_MAP[fold_k];
    float r_nu = 0.0f, r_de = 0.0f;
    for (int i = 0; i < 5; i++) {
        r_nu += K_nu[i][c_nu] * theta[i];
        r_de += K_de[i][c_de] * theta[i];
    }
    return 0.2f * (0.45f * r_nu * r_nu + 0.05f * r_de * r_de - r_nu);
}

// ----------------------------------------------------------------------------
// [Mod 3.3c] cv_grid_loop_glue()
// - MATLAB-exact tie-breaking across the 5x5 (sigma_s, lambda_l) grid and
//   saving best_K_nu / best_K_de (2x / step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void cv_grid_loop_glue(
    const float Js_col[5],
    int si,
    float min_per_sigma[5],
    int best_l_per_sigma[5],
    int *best_si,
    const float K_nu[5][5],
    const float K_de[5][5],
    float best_K_nu[5][5],
    float best_K_de[5][5]
) {
    float mval = Js_col[0];
    int midx = 0;
    for (int li = 1; li < 5; li++) {
        if (Js_col[li] < mval) {
            mval = Js_col[li];
            midx = li;
        }
    }
    min_per_sigma[si] = mval;
    best_l_per_sigma[si] = midx;

    if (si == 0 || mval < min_per_sigma[*best_si]) {
        *best_si = si;
        for (int r1 = 0; r1 < 5; r1++) {
            for (int r2 = 0; r2 < 5; r2++) {
                best_K_nu[r1][r2] = K_nu[r1][r2];
                best_K_de[r1][r2] = K_de[r1][r2];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// [Mod 3.3b] global_refit_pe()
// - Rebuilds full-sample H_full[5][5] and h_full[5] for optimal (sigma*, lambda*),
//   solves for theta_opt via ldlt_solve_5x5 (126th call per direction), and
//   evaluates directional relative Pearson divergence pe (2x / step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float global_refit_pe(
    const float best_K_nu[5][5],
    const float best_K_de[5][5],
    float best_lambda
) {
    float H_full[5][5], h_full[5];
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j <= i; j++) {
            float sum = 0.0f;
            for (int k = 0; k < 5; k++) {
                sum += 0.18f * best_K_nu[i][k] * best_K_nu[j][k] +
                       0.02f * best_K_de[i][k] * best_K_de[j][k];
            }
            H_full[i][j] = sum;
        }
        float hs = 0.0f;
        for (int k = 0; k < 5; k++) {
            hs += best_K_nu[i][k];
        }
        h_full[i] = 0.2f * hs;
    }
    float theta_opt[5];
    ldlt_solve_5x5(H_full, best_lambda, h_full, theta_opt);

    float pe = 0.0f;
    for (int j = 0; j < 5; j++) {
        float r_nu = 0.0f, r_de = 0.0f;
        for (int i = 0; i < 5; i++) {
            r_nu += best_K_nu[i][j] * theta_opt[i];
            r_de += best_K_de[i][j] * theta_opt[i];
        }
        pe += -0.5f * (0.9f * r_nu * r_nu + 0.1f * r_de * r_de) + r_nu - 0.5f;
    }
    return 0.2f * pe;
}

// ----------------------------------------------------------------------------
// Stage 2 + Stage 3 Directional Solver Orchestrator: solve_rulsif_direction_fused()
// Composes [Mod 2.1], [Mod 2A], [Mod 2.2a], [Mod 2.2b], [Mod 3.1&3.2], [Mod 3.3a..c]
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float solve_rulsif_direction_fused(
    const float D_nu[5][5],
    const float D_de[5][5],
    float med,
    const int use_horner
) {
    float min_per_sigma[5];
    int best_l_per_sigma[5];
    float best_K_nu[5][5], best_K_de[5][5];
    int best_si = 0;

    for (int si = 0; si < 5; si++) {
        float K_nu[5][5], K_de[5][5];
        float G_nu[5][5], G_de[5][5], h_sum[5];

        // [Mod 2.1 & Mod 2A]
        build_kernels_5x5(D_nu, D_de, med, si, K_nu, K_de, use_horner);

        // [Mod 2.2a]
        compute_full_gram_5x5(K_nu, K_de, G_nu, G_de, h_sum);

        float Js_col[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 5; k++) {
            float H_hat[5][5], h_hat[5];
            // [Mod 2.2b]
            rank1_loocv_downdate(G_nu, G_de, h_sum, K_nu, K_de, k, H_hat, h_hat);

            for (int li = 0; li < 5; li++) {
                float theta[5];
                // [Mod 3.1 & Mod 3.2]
                ldlt_solve_5x5(H_hat, LAMBDA_CANDIDATES[li], h_hat, theta);
                // [Mod 3.3a]
                Js_col[li] += loocv_loss_eval(K_nu, K_de, k, theta);
            }
        }

        // [Mod 3.3c]
        cv_grid_loop_glue(
            Js_col, si, min_per_sigma, best_l_per_sigma, &best_si,
            K_nu, K_de, best_K_nu, best_K_de
        );
    }

    int best_li = best_l_per_sigma[best_si];
    // [Mod 3.3b]
    return global_refit_pe(best_K_nu, best_K_de, LAMBDA_CANDIDATES[best_li]);
}

// ----------------------------------------------------------------------------
// Phase 1 Complete Step Orchestrator: step_symmetric_cpd_core()
// Composes Stage 1 ([Mod 1.1..1.3]) + Stage 2 & Stage 3 (2x solve_rulsif_direction_fused)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float step_symmetric_cpd_core_mod(
    Symmetric_CPD_State *st,
    const float new_s[3],
    const float prev_s[3],
    const int use_horner
) {
    float pos_dists[45];
    // [Mod 1.1]
    int pos_cnt = slide_and_dist_10x10(st, prev_s, new_s, pos_dists);
    // [Mod 1.2]
    float med = mod1_2_compute_median_bw(pos_dists, pos_cnt);
    // [Mod 1.3]
    float D_tt[5][5], D_nn[5][5], D_tn[5][5], D_nt[5][5];
    extract_subblocks(st->D_all, D_tt, D_nn, D_tn, D_nt);

    // Stage 2 & Stage 3 (Forward pe1 + Backward pe2)
    float pe1 = solve_rulsif_direction_fused(D_tt, D_tn, med, use_horner);
    float pe2 = solve_rulsif_direction_fused(D_nn, D_nt, med, use_horner);
    return pe1 + pe2;
}

// Standalone noinline wrappers for independent unit testing & cycle measurement
__attribute__((noinline))
void ut_mod3_1_ldlt_factor_5x5(
    const float A[5][5],
    float lambda,
    float L_low[10],
    float D_inv[5]
) {
    ldlt_factor_5x5(A, lambda, L_low, D_inv);
}

__attribute__((noinline))
void ut_mod3_2_ldlt_subst_5x5(
    const float L_low[10],
    const float D_inv[5],
    const float b[5],
    float x[5]
) {
    ldlt_subst_5x5(L_low, D_inv, b, x);
}

__attribute__((noinline))
void ut_mod3_1_2_ldlt_solve_5x5(
    const float A[5][5],
    float lambda,
    const float b[5],
    float x[5]
) {
    ldlt_solve_5x5(A, lambda, b, x);
}

__attribute__((noinline))
float ut_mod3_3a_loocv_loss_eval(
    const float K_nu[5][5],
    const float K_de[5][5],
    int fold_k,
    const float theta[5]
) {
    return loocv_loss_eval(K_nu, K_de, fold_k, theta);
}

__attribute__((noinline))
float ut_mod3_3b_global_refit_pe(
    const float best_K_nu[5][5],
    const float best_K_de[5][5],
    float best_lambda
) {
    return global_refit_pe(best_K_nu, best_K_de, best_lambda);
}

__attribute__((noinline))
void ut_mod3_3c_cv_grid_loop_glue(
    const float Js_col[5],
    int si,
    float min_per_sigma[5],
    int best_l_per_sigma[5],
    int *best_si,
    const float K_nu[5][5],
    const float K_de[5][5],
    float best_K_nu[5][5],
    float best_K_de[5][5]
) {
    cv_grid_loop_glue(
        Js_col, si, min_per_sigma, best_l_per_sigma, best_si,
        K_nu, K_de, best_K_nu, best_K_de
    );
}

#endif // CPBW_STAGE3_LDLT_H
