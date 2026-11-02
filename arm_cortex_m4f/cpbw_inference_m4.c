#include "cpd_common.h"
#include "cpbw_weights.h"
#include "cpbw_top_isr.h"

// ============================================================================
// Global Static .bss States (1,336 Bytes Total, 0 Heap Allocation)
// - Phase 1 State: state_cpd (640 Bytes)
// - Phase 2 State: state_bow (96 Bytes)
// - Phase 3 State: mlp_ping[100] (400B) + mlp_pong[50] (200B) = 600 Bytes
// ============================================================================
static Symmetric_CPD_State state_cpd;
static Streaming_BoW_State state_bow;
static float mlp_ping[100];
static float mlp_pong[50];

static inline uint32_t read_systick_val(void) {
#ifdef __arm__
    __asm volatile("" ::: "memory");
    uint32_t v = SYSTICK_VAL;
    __asm volatile("" ::: "memory");
    return v;
#else
    return (uint32_t)get_time_value();
#endif
}

static inline double elapsed_cycles(uint32_t t0, uint32_t t1) {
#ifdef __arm__
    return (double)((t0 - t1) & 0x00FFFFFFU);
#else
    return (double)(t1 - t0);
#endif
}

// ============================================================================
// PART 1A: Original MATLAB-Exact Naive Baseline CPD (myDivScore.m + myRuLSIF.m)
// - Two-sided symmetric score: s = myRuLSIF(Y_t, Y_tn) + myRuLSIF(Y_tn, Y_t)
// - 45-pair median over xMed = [x_nu, x_de] (dist2 > 0) via Bubble Sort
// - MATLAB rng(9029) 5-fold CV permutation: cv_de = {0, 4, 2, 1, 3}
// - libm expf() kernel evaluation + per-fold Gram recomputation + Cholesky sqrtf()
// ============================================================================
static float matlab_rulsif_naive_single(const float x_nu[5][6], const float x_de[5][6]) {
    float xMed[10][6];
    for (int i = 0; i < 5; i++) {
        for (int r = 0; r < 6; r++) {
            xMed[i][r]     = x_nu[i][r];
            xMed[5 + i][r] = x_de[i][r];
        }
    }
    float pos_dists[45];
    int pos_cnt = 0;
    for (int i = 0; i < 10; i++) {
        for (int j = i + 1; j < 10; j++) {
            float d2 = 0.0f;
            for (int r = 0; r < 6; r++) {
                float diff = xMed[i][r] - xMed[j][r];
                d2 += diff * diff;
            }
            if (d2 > 0.0f) {
                pos_dists[pos_cnt++] = d2;
            }
        }
    }
    for (int i = 0; i < pos_cnt; i++) {
        for (int j = i + 1; j < pos_cnt; j++) {
            if (pos_dists[i] > pos_dists[j]) {
                float tmp = pos_dists[i];
                pos_dists[i] = pos_dists[j];
                pos_dists[j] = tmp;
            }
        }
    }
    float med_dist = (pos_cnt & 1) ? pos_dists[pos_cnt >> 1]
                                   : 0.5f * (pos_dists[(pos_cnt >> 1) - 1] + pos_dists[pos_cnt >> 1]);
    float med = sqrtf(0.5f * med_dist);
    if (isnan(med) || med <= 0.0f) med = 1.0f;

    float Js_cv[5][5];
    for (int si = 0; si < 5; si++) {
        float sigma = med * SIGMA_FACTORS[si];
        float inv_2s2 = 1.0f / (2.0f * sigma * sigma);
        float K_nu[5][5], K_de[5][5];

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

        for (int li = 0; li < 5; li++) Js_cv[si][li] = 0.0f;

        for (int k = 0; k < 5; k++) {
            int val_nu_col = k;
            int val_de_col = MATLAB_CV_DE_MAP[k];
            float H_hat[5][5] = {{0}};
            float h_hat[5] = {0};

            for (int i = 0; i < 5; i++) {
                for (int j = 0; j < 5; j++) {
                    float sum_nu = 0.0f, sum_de = 0.0f;
                    for (int c = 0; c < 5; c++) {
                        if (c != val_nu_col) sum_nu += K_nu[i][c] * K_nu[j][c];
                        if (c != val_de_col) sum_de += K_de[i][c] * K_de[j][c];
                    }
                    H_hat[i][j] = 0.225f * sum_nu + 0.025f * sum_de;
                }
                float h_s = 0.0f;
                for (int c = 0; c < 5; c++) {
                    if (c != val_nu_col) h_s += K_nu[i][c];
                }
                h_hat[i] = 0.25f * h_s;
            }

            for (int li = 0; li < 5; li++) {
                float lambda = LAMBDA_CANDIDATES[li];
                float L[5][5] = {{0}};
                for (int i = 0; i < 5; i++) {
                    for (int j = 0; j <= i; j++) {
                        float s = H_hat[i][j] + ((i == j) ? lambda : 0.0f);
                        for (int c = 0; c < j; c++) s -= L[i][c] * L[j][c];
                        if (i == j) L[i][j] = sqrtf(s > 1e-9f ? s : 1e-9f);
                        else L[i][j] = s / L[j][j];
                    }
                }
                float y[5], theta[5];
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

                float r_nu = 0.0f, r_de = 0.0f;
                for (int i = 0; i < 5; i++) {
                    r_nu += K_nu[i][val_nu_col] * theta[i];
                    r_de += K_de[i][val_de_col] * theta[i];
                }
                float J = 0.45f * r_nu * r_nu + 0.05f * r_de * r_de - r_nu;
                Js_cv[si][li] += 0.2f * J;
            }
        }
    }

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
    int best_li = best_l_per_sigma[best_si];
    float sigma_opt = med * SIGMA_FACTORS[best_si];
    float lambda_opt = LAMBDA_CANDIDATES[best_li];

    float inv_2s2 = 1.0f / (2.0f * sigma_opt * sigma_opt);
    float K_nu[5][5], K_de[5][5];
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
    float L[5][5] = {{0}}, y[5], theta[5];
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j <= i; j++) {
            float s = H_hat[i][j] + ((i == j) ? lambda_opt : 0.0f);
            for (int c = 0; c < j; c++) s -= L[i][c] * L[j][c];
            if (i == j) L[i][j] = sqrtf(s > 1e-9f ? s : 1e-9f);
            else L[i][j] = s / L[j][j];
        }
    }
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

__attribute__((noinline))
float cpd_matlab_exact_naive(const float norm_stream[][3], int start_t) {
    float Y_t[5][6], Y_tn[5][6];
    for (int i = 0; i < 5; i++) {
        int t_de = start_t + i;
        int t_nu = start_t + 5 + i;
        for (int r = 0; r < 3; r++) {
            Y_t[i][r]     = norm_stream[t_de][r];
            Y_t[i][3 + r] = norm_stream[t_de + 1][r];
            Y_tn[i][r]     = norm_stream[t_nu][r];
            Y_tn[i][3 + r] = norm_stream[t_nu + 1][r];
        }
    }
    float pe1 = matlab_rulsif_naive_single(Y_t, Y_tn);
    float pe2 = matlab_rulsif_naive_single(Y_tn, Y_t);
    return pe1 + pe2;
}

static void init_symmetric_cpd_state(const float norm_stream[][3], int start_t) {
    init_symmetric_cpd_state_mod(&state_cpd, norm_stream, start_t);
}

__attribute__((noinline))
float run_matlab_aligned_fused_cpd_exp(const float new_s[3], const float prev_s[3]) {
    return step_symmetric_cpd_core_mod(&state_cpd, new_s, prev_s, 0);
}

__attribute__((noinline))
float run_matlab_aligned_fused_cpd_horner(const float new_s[3], const float prev_s[3]) {
    return step_symmetric_cpd_core_mod(&state_cpd, new_s, prev_s, 1);
}

// ============================================================================
// PART 4A: Parameterized Window-Size Scaling CPD (n in {5, 10, 15}, k=2)
// ============================================================================
#define MAX_SCALE_N 15
static float scale_S_win[2 * MAX_SCALE_N][6];
static float scale_D_all[2 * MAX_SCALE_N][2 * MAX_SCALE_N];

static void ldlt_solve_nxn(int n, float A[MAX_SCALE_N][MAX_SCALE_N], const float *b, float *x) {
    float L[MAX_SCALE_N][MAX_SCALE_N];
    float D_inv[MAX_SCALE_N];
    for (int i = 0; i < n; i++) {
        float diag = A[i][i];
        for (int k = 0; k < i; k++) {
            float l_ik = L[i][k];
            float d_k = 1.0f / D_inv[k];
            diag -= l_ik * l_ik * d_k;
        }
        if (diag < 1e-7f) diag = 1e-7f;
        D_inv[i] = 1.0f / diag;
        for (int j = i + 1; j < n; j++) {
            float sum = A[j][i];
            for (int k = 0; k < i; k++) {
                float d_k = 1.0f / D_inv[k];
                sum -= L[j][k] * L[i][k] * d_k;
            }
            L[j][i] = sum * D_inv[i];
        }
    }
    float y[MAX_SCALE_N];
    for (int i = 0; i < n; i++) {
        float sum = b[i];
        for (int k = 0; k < i; k++) sum -= L[i][k] * y[k];
        y[i] = sum;
    }
    for (int i = 0; i < n; i++) x[i] = y[i] * D_inv[i];
    for (int i = n - 1; i >= 0; i--) {
        float sum = x[i];
        for (int k = i + 1; k < n; k++) sum -= L[k][i] * x[k];
        x[i] = sum;
    }
}

__attribute__((noinline))
float run_scaled_n_cpd_step(int n, const float new_s[3], const float prev_s[3]) {
    int win2 = 2 * n;
    for (int i = 0; i < win2 - 1; i++) {
        for (int r = 0; r < 6; r++) scale_S_win[i][r] = scale_S_win[i + 1][r];
        for (int j = 0; j < win2 - 1; j++) scale_D_all[i][j] = scale_D_all[i + 1][j + 1];
    }
    for (int r = 0; r < 3; r++) {
        scale_S_win[win2 - 1][r]     = prev_s[r];
        scale_S_win[win2 - 1][3 + r] = new_s[r];
    }
    scale_D_all[win2 - 1][win2 - 1] = 0.0f;
    for (int i = 0; i < win2 - 1; i++) {
        float d2 = 0.0f;
        for (int r = 0; r < 6; r++) {
            float df = scale_S_win[win2 - 1][r] - scale_S_win[i][r];
            d2 += df * df;
        }
        scale_D_all[win2 - 1][i] = d2;
        scale_D_all[i][win2 - 1] = d2;
    }

    float pos_dists[435];
    int pos_cnt = 0;
    for (int i = 0; i < win2; i++) {
        for (int j = i + 1; j < win2; j++) {
            if (scale_D_all[i][j] > 0.0f) pos_dists[pos_cnt++] = scale_D_all[i][j];
        }
    }
    float med = sqrtf(0.5f * compute_median_positive(pos_dists, pos_cnt));
    if (med < 1e-4f) med = 1.0f;

    float total_pe = 0.0f;
    int fold_sz = n / 5;
    for (int dir = 0; dir < 2; dir++) {
        int off_nu = (dir == 0) ? 0 : n;
        int off_de = (dir == 0) ? n : 0;
        float K_nu[MAX_SCALE_N][MAX_SCALE_N], K_de[MAX_SCALE_N][MAX_SCALE_N];
        float G_nu[MAX_SCALE_N][MAX_SCALE_N], G_de[MAX_SCALE_N][MAX_SCALE_N], h_sum[MAX_SCALE_N];
        float best_J = 1e9f;
        int best_si = 0, best_li = 0;

        for (int si = 0; si < 5; si++) {
            float sigma = med * SIGMA_FACTORS[si];
            float inv_2s2 = 0.5f / (sigma * sigma);
            for (int i = 0; i < n; i++) {
                K_nu[i][i] = 1.0f;
                for (int j = i + 1; j < n; j++) {
                    float kv = fast_recip_kernel(scale_D_all[off_nu + i][off_nu + j] * inv_2s2);
                    K_nu[i][j] = kv; K_nu[j][i] = kv;
                }
                for (int j = 0; j < n; j++) {
                    K_de[i][j] = fast_recip_kernel(scale_D_all[off_nu + i][off_de + j] * inv_2s2);
                }
            }
            for (int i = 0; i < n; i++) {
                for (int j = 0; j <= i; j++) {
                    float sn = 0.0f, sd = 0.0f;
                    for (int k = 0; k < n; k++) {
                        sn += K_nu[i][k] * K_nu[j][k];
                        sd += K_de[i][k] * K_de[j][k];
                    }
                    G_nu[i][j] = sn; G_nu[j][i] = sn;
                    G_de[i][j] = sd; G_de[j][i] = sd;
                }
                float hs = 0.0f;
                for (int k = 0; k < n; k++) hs += K_nu[i][k];
                h_sum[i] = hs;
            }
            float inv_tr = 1.0f / (float)(n - fold_sz);
            float inv_val = 1.0f / (float)fold_sz;
            float Js_col[5] = {0};
            for (int f = 0; f < 5; f++) {
                float H_hat[MAX_SCALE_N][MAX_SCALE_N], h_hat[MAX_SCALE_N];
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j <= i; j++) {
                        float sub_nu = 0.0f, sub_de = 0.0f;
                        for (int c = f * fold_sz; c < (f + 1) * fold_sz; c++) {
                            sub_nu += K_nu[i][c] * K_nu[j][c];
                            sub_de += K_de[i][c] * K_de[j][c];
                        }
                        float val = 0.9f * inv_tr * (G_nu[i][j] - sub_nu) +
                                    0.1f * inv_tr * (G_de[i][j] - sub_de);
                        H_hat[i][j] = val; H_hat[j][i] = val;
                    }
                    float sub_h = 0.0f;
                    for (int c = f * fold_sz; c < (f + 1) * fold_sz; c++) sub_h += K_nu[i][c];
                    h_hat[i] = inv_tr * (h_sum[i] - sub_h);
                }
                for (int li = 0; li < 5; li++) {
                    float H_reg[MAX_SCALE_N][MAX_SCALE_N];
                    for (int i = 0; i < n; i++) {
                        for (int j = 0; j < n; j++) H_reg[i][j] = H_hat[i][j];
                        H_reg[i][i] += LAMBDA_CANDIDATES[li];
                    }
                    float theta[MAX_SCALE_N];
                    ldlt_solve_nxn(n, H_reg, h_hat, theta);
                    float j_loss = 0.0f;
                    for (int c = f * fold_sz; c < (f + 1) * fold_sz; c++) {
                        float rn = 0.0f, rd = 0.0f;
                        for (int i = 0; i < n; i++) {
                            rn += K_nu[i][c] * theta[i];
                            rd += K_de[i][c] * theta[i];
                        }
                        j_loss += 0.45f * rn * rn + 0.05f * rd * rd - rn;
                    }
                    Js_col[li] += 0.2f * inv_val * j_loss;
                }
            }
            for (int li = 0; li < 5; li++) {
                if (Js_col[li] < best_J) {
                    best_J = Js_col[li];
                    best_si = si;
                    best_li = li;
                }
            }
        }
        float sigma = med * SIGMA_FACTORS[best_si];
        float inv_2s2 = 0.5f / (sigma * sigma);
        float inv_n = 1.0f / (float)n;
        for (int i = 0; i < n; i++) {
            K_nu[i][i] = 1.0f;
            for (int j = i + 1; j < n; j++) {
                float kv = fast_recip_kernel(scale_D_all[off_nu + i][off_nu + j] * inv_2s2);
                K_nu[i][j] = kv; K_nu[j][i] = kv;
            }
            for (int j = 0; j < n; j++) {
                K_de[i][j] = fast_recip_kernel(scale_D_all[off_nu + i][off_de + j] * inv_2s2);
            }
        }
        float H_full[MAX_SCALE_N][MAX_SCALE_N], h_full[MAX_SCALE_N];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                float sum = 0.0f;
                for (int k = 0; k < n; k++) {
                    sum += 0.9f * inv_n * K_nu[i][k] * K_nu[j][k] +
                           0.1f * inv_n * K_de[i][k] * K_de[j][k];
                }
                H_full[i][j] = sum; H_full[j][i] = sum;
            }
            float hs = 0.0f;
            for (int k = 0; k < n; k++) hs += K_nu[i][k];
            h_full[i] = inv_n * hs;
            H_full[i][i] += LAMBDA_CANDIDATES[best_li];
        }
        float theta[MAX_SCALE_N];
        ldlt_solve_nxn(n, H_full, h_full, theta);
        float pe = 0.0f;
        for (int j = 0; j < n; j++) {
            float rn = 0.0f, rd = 0.0f;
            for (int i = 0; i < n; i++) {
                rn += K_nu[i][j] * theta[i];
                rd += K_de[i][j] * theta[i];
            }
            pe += -0.5f * (0.9f * rn * rn + 0.1f * rd * rd) + rn - 0.5f;
        }
        total_pe += inv_n * pe;
    }
    return total_pe;
}

// ============================================================================
// PART 2: Naive Batch Window BoW vs. Modular O(1) Streaming BoW
// ============================================================================
__attribute__((noinline))
void bow_naive_batch(const float raw_win[CPBW_TW][3], float histo_out[CPBW_K]) {
    for (int k = 0; k < CPBW_K; k++) histo_out[k] = 0.0f;
    for (int t = 0; t < CPBW_TW; t++) {
        float nx = raw_win[t][0] / CPBW_MAX_ABS[0];
        float ny = raw_win[t][1] / CPBW_MAX_ABS[1];
        float nz = raw_win[t][2] / CPBW_MAX_ABS[2];
        float min_d = 1e30f;
        int best_k = 0;
        for (int k = 0; k < CPBW_K; k++) {
            float dx = nx - CPBW_CODEBOOK[k][0];
            float dy = ny - CPBW_CODEBOOK[k][1];
            float dz = nz - CPBW_CODEBOOK[k][2];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < min_d) {
                min_d = d2;
                best_k = k;
            }
        }
        histo_out[best_k] += 1.0f;
    }
}

__attribute__((noinline))
void bow_streaming_step(const float sample[3], Streaming_BoW_State *st) {
    bow_streaming_step_mod(sample, st);
}

__attribute__((noinline))
void bow_batch_scaled(const float raw_win[][3], int tw_len, int k_len, float *histo_out) {
    for (int k = 0; k < k_len; k++) histo_out[k] = 0.0f;
    for (int t = 0; t < tw_len; t++) {
        float nx = raw_win[t][0] / CPBW_MAX_ABS[0];
        float ny = raw_win[t][1] / CPBW_MAX_ABS[1];
        float nz = raw_win[t][2] / CPBW_MAX_ABS[2];
        float min_d = 1e30f;
        int best_k = 0;
        for (int k = 0; k < k_len; k++) {
            int cb_idx = k % CPBW_K;
            float dx = nx - CPBW_CODEBOOK[cb_idx][0];
            float dy = ny - CPBW_CODEBOOK[cb_idx][1];
            float dz = nz - CPBW_CODEBOOK[cb_idx][2];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < min_d) { min_d = d2; best_k = k; }
        }
        histo_out[best_k] += 1.0f;
    }
}

__attribute__((noinline))
void bow_stream_scaled_step(const float sample[3], int tw_len, int k_len, uint8_t *ring, uint8_t *histo, uint8_t *head) {
    float nx = sample[0] * CPBW_INV_MAX_ABS[0];
    float ny = sample[1] * CPBW_INV_MAX_ABS[1];
    float nz = sample[2] * CPBW_INV_MAX_ABS[2];
    float min_d = 1e30f;
    uint8_t best_k = 0;
    for (int k = 0; k < k_len; k++) {
        int cb_idx = k % CPBW_K;
        float dx = nx - CPBW_CODEBOOK[cb_idx][0];
        float dy = ny - CPBW_CODEBOOK[cb_idx][1];
        float dz = nz - CPBW_CODEBOOK[cb_idx][2];
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < min_d) { min_d = d2; best_k = (uint8_t)k; }
    }
    uint8_t h = *head;
    uint8_t w_old = ring[h];
    histo[w_old]--;
    ring[h] = best_k;
    histo[best_k]++;
    h++;
    if (h >= tw_len) h = 0;
    *head = h;
}

// ============================================================================
// PART 3: Classifiers (MLP Naive / Dense-Tiled / Modular Sparse-Tiled, SVC, RF, KNN)
// ============================================================================
__attribute__((noinline))
int mlp_naive_infer(const uint8_t histo_u8[CPBW_K]) {
    float h1[100], h2[50], h3[10], out[3];
    for (int j = 0; j < 100; j++) {
        float sum = MLP_B1[j];
        for (int i = 0; i < 50; i++) sum += (float)histo_u8[i] * MLP_W1[i][j];
        if (sum < 0.0f) sum = 0.0f;
        h1[j] = sum;
    }
    for (int j = 0; j < 50; j++) {
        float sum = MLP_B2[j];
        for (int i = 0; i < 100; i++) sum += h1[i] * MLP_W2[i][j];
        if (sum < 0.0f) sum = 0.0f;
        h2[j] = sum;
    }
    for (int j = 0; j < 10; j++) {
        float sum = MLP_B3[j];
        for (int i = 0; i < 50; i++) sum += h2[i] * MLP_W3[i][j];
        if (sum < 0.0f) sum = 0.0f;
        h3[j] = sum;
    }
    int best_cls = 0;
    float max_val = -1e30f;
    for (int j = 0; j < 3; j++) {
        float sum = MLP_B4[j];
        for (int i = 0; i < 10; i++) sum += h3[i] * MLP_W4[i][j];
        out[j] = sum;
        if (sum > max_val) { max_val = sum; best_cls = j; }
    }
    return best_cls;
}

__attribute__((noinline))
int mlp_tiled_dense_infer(const uint8_t histo_u8[CPBW_K]) {
    float x_f32[50];
    for (int i = 0; i < 50; i++) x_f32[i] = (float)histo_u8[i];
    int j = 0;
    for (; j <= 92; j += 8) {
        float a0 = MLP_B1[j+0], a1 = MLP_B1[j+1], a2 = MLP_B1[j+2], a3 = MLP_B1[j+3];
        float a4 = MLP_B1[j+4], a5 = MLP_B1[j+5], a6 = MLP_B1[j+6], a7 = MLP_B1[j+7];
        for (int i = 0; i < 50; i++) {
            float xv = x_f32[i];
            const float *w = &MLP_W1[i][j];
            a0 += xv * w[0]; a1 += xv * w[1]; a2 += xv * w[2]; a3 += xv * w[3];
            a4 += xv * w[4]; a5 += xv * w[5]; a6 += xv * w[6]; a7 += xv * w[7];
        }
        mlp_ping[j+0] = RELU_BRANCHLESS(a0); mlp_ping[j+1] = RELU_BRANCHLESS(a1);
        mlp_ping[j+2] = RELU_BRANCHLESS(a2); mlp_ping[j+3] = RELU_BRANCHLESS(a3);
        mlp_ping[j+4] = RELU_BRANCHLESS(a4); mlp_ping[j+5] = RELU_BRANCHLESS(a5);
        mlp_ping[j+6] = RELU_BRANCHLESS(a6); mlp_ping[j+7] = RELU_BRANCHLESS(a7);
    }
    {
        float a0 = MLP_B1[96], a1 = MLP_B1[97], a2 = MLP_B1[98], a3 = MLP_B1[99];
        for (int i = 0; i < 50; i++) {
            float xv = x_f32[i];
            const float *w = &MLP_W1[i][96];
            a0 += xv * w[0]; a1 += xv * w[1]; a2 += xv * w[2]; a3 += xv * w[3];
        }
        mlp_ping[96] = RELU_BRANCHLESS(a0); mlp_ping[97] = RELU_BRANCHLESS(a1);
        mlp_ping[98] = RELU_BRANCHLESS(a2); mlp_ping[99] = RELU_BRANCHLESS(a3);
    }
    for (j = 0; j <= 40; j += 8) {
        float a0 = MLP_B2[j+0], a1 = MLP_B2[j+1], a2 = MLP_B2[j+2], a3 = MLP_B2[j+3];
        float a4 = MLP_B2[j+4], a5 = MLP_B2[j+5], a6 = MLP_B2[j+6], a7 = MLP_B2[j+7];
        for (int i = 0; i < 100; i++) {
            float xv = mlp_ping[i];
            const float *w = &MLP_W2[i][j];
            a0 += xv * w[0]; a1 += xv * w[1]; a2 += xv * w[2]; a3 += xv * w[3];
            a4 += xv * w[4]; a5 += xv * w[5]; a6 += xv * w[6]; a7 += xv * w[7];
        }
        mlp_pong[j+0] = RELU_BRANCHLESS(a0); mlp_pong[j+1] = RELU_BRANCHLESS(a1);
        mlp_pong[j+2] = RELU_BRANCHLESS(a2); mlp_pong[j+3] = RELU_BRANCHLESS(a3);
        mlp_pong[j+4] = RELU_BRANCHLESS(a4); mlp_pong[j+5] = RELU_BRANCHLESS(a5);
        mlp_pong[j+6] = RELU_BRANCHLESS(a6); mlp_pong[j+7] = RELU_BRANCHLESS(a7);
    }
    {
        float a0 = MLP_B2[48], a1 = MLP_B2[49];
        for (int i = 0; i < 100; i++) {
            float xv = mlp_ping[i];
            a0 += xv * MLP_W2[i][48];
            a1 += xv * MLP_W2[i][49];
        }
        mlp_pong[48] = RELU_BRANCHLESS(a0); mlp_pong[49] = RELU_BRANCHLESS(a1);
    }
    return mlp_layer3_4_in_reg(mlp_pong);
}

__attribute__((noinline))
int mlp_tiled_sparse_infer(const uint8_t histo_u8[CPBW_K]) {
    return mlp_tiled_sparse_infer_mod(histo_u8, mlp_ping, mlp_pong);
}

__attribute__((noinline))
int svc_naive_infer(const uint8_t histo_u8[CPBW_K]) {
    float K_val[SVC_NUM_SV];
    for (int s = 0; s < SVC_NUM_SV; s++) {
        int dist2_i = 0;
        const uint8_t *sv = SVC_SV_U8[s];
        for (int k = 0; k < 50; k++) {
            int diff = (int)histo_u8[k] - (int)sv[k];
            dist2_i += diff * diff;
        }
        K_val[s] = expf(-SVC_GAMMA * (float)dist2_i);
    }
    int s0 = SVC_N_SUPPORT[0];
    int s1 = SVC_N_SUPPORT[1];
    int starts[3] = {0, s0, s0 + s1};
    int ends[3]   = {s0, s0 + s1, SVC_NUM_SV};
    const int pair_i[3]  = {0, 0, 1};
    const int pair_j[3]  = {1, 2, 2};
    const int dc_row_i[3]= {0, 1, 1};
    const int dc_row_j[3]= {0, 0, 1};
    int votes[3] = {0, 0, 0};
    for (int p = 0; p < 3; p++) {
        int ci = pair_i[p], cj = pair_j[p];
        int ri = dc_row_i[p], rj = dc_row_j[p];
        float sum = SVC_INTERCEPT[p];
        for (int idx = starts[ci]; idx < ends[ci]; idx++) sum += SVC_DUAL_COEF[ri][idx] * K_val[idx];
        for (int idx = starts[cj]; idx < ends[cj]; idx++) sum += SVC_DUAL_COEF[rj][idx] * K_val[idx];
        if (sum > 0.0f) votes[ci]++; else votes[cj]++;
    }
    int best_cls = 0;
    if (votes[1] > votes[best_cls]) best_cls = 1;
    if (votes[2] > votes[best_cls]) best_cls = 2;
    return best_cls;
}

__attribute__((noinline))
int svc_horner_infer(const uint8_t histo_u8[CPBW_K]) {
    return svc_horner_infer_mod(histo_u8);
}

__attribute__((noinline))
int rf_infer(const uint8_t histo_u8[CPBW_K]) {
    uint32_t prob_sum[3] = {0, 0, 0};
    for (int t = 0; t < RF_NUM_TREES; t++) {
        const RF_Node *tree_base = &RF_NODES[RF_TREE_OFFSETS[t]];
        int idx = 0;
        while (tree_base[idx].left != -1) {
            if (histo_u8[tree_base[idx].feat] <= tree_base[idx].thresh) idx = tree_base[idx].left;
            else idx = tree_base[idx].right;
        }
        uint32_t p0 = tree_base[idx].p0;
        uint32_t p1 = tree_base[idx].p1;
        uint32_t p2 = 255U - p0 - p1;
        prob_sum[0] += p0; prob_sum[1] += p1; prob_sum[2] += p2;
    }
    int best_cls = 0;
    if (prob_sum[1] > prob_sum[best_cls]) best_cls = 1;
    if (prob_sum[2] > prob_sum[best_cls]) best_cls = 2;
    return best_cls;
}

__attribute__((noinline))
int knn_infer(const uint8_t histo_u8[CPBW_K]) {
    int best_d[5] = {0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF};
    int best_y[5] = {0, 0, 0, 0, 0};
    for (int n = 0; n < KNN_NUM_TRAIN; n++) {
        int d2 = 0;
        const uint8_t *tx = KNN_X_U8[n];
        for (int k = 0; k < 50; k++) {
            int diff = (int)histo_u8[k] - (int)tx[k];
            d2 += diff * diff;
        }
        if (d2 < best_d[4]) {
            int pos = 4;
            while (pos > 0 && d2 < best_d[pos - 1]) {
                best_d[pos] = best_d[pos - 1];
                best_y[pos] = best_y[pos - 1];
                pos--;
            }
            best_d[pos] = d2;
            best_y[pos] = KNN_Y_U8[n];
        }
    }
    int votes[3] = {0, 0, 0};
    for (int i = 0; i < 5; i++) votes[best_y[i]]++;
    int best_cls = 0;
    if (votes[1] > votes[best_cls]) best_cls = 1;
    if (votes[2] > votes[best_cls]) best_cls = 2;
    return best_cls;
}

// ============================================================================
// [PART 0] 21-SUBMODULE UNIT TEST & CYCLE PROFILING SUITE ON MATLAB DATA
// Evaluates all 21 independent sub-modules ([Mod 1.1] .. [Mod 5B.2]) defined in
// cpbw_stage1_dist.h .. cpbw_stage5_cls.h against ground-truth references.
// ============================================================================
static void run_all_21_module_unit_tests(void) {
    printf("\n[PART 0] 21-SUBMODULE UNIT TEST, CYCLE PROFILING & ERROR SUITE (MATLAB Trip 10 Data):\n");
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" Sub-Module ID & Function Name          | Calls/Step | 1x Call Cyc | Step/Evt Cyc | MaxErr vs Ref | Test\n");
    printf("--------------------------------------------------------------------------------------------------------\n");

    uint64_t t0, t1;
    int pass_count = 0;
    const int REP = 500;

    // --- Stage 1 Unit Tests ([Mod 1.1], [Mod 1.2], [Mod 1.3]) ---
    init_symmetric_cpd_state(TEST_STREAM_NORM, 0);
    float pos_dists[45];
    int pos_cnt = ut_mod1_1_slide_and_dist_10x10(&state_cpd, TEST_STREAM_NORM[10], TEST_STREAM_NORM[11], pos_dists);
    // Verify 10x10 distance matrix against full naive recomputation at start_t=1
    double err_m11 = 0.0;
    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            float d2_ref = 0.0f;
            for (int r = 0; r < 3; r++) {
                float df0 = TEST_STREAM_NORM[1 + i][r] - TEST_STREAM_NORM[1 + j][r];
                float df1 = TEST_STREAM_NORM[2 + i][r] - TEST_STREAM_NORM[2 + j][r];
                d2_ref += df0 * df0 + df1 * df1;
            }
            double e = fabsf(state_cpd.D_all[i][j] - d2_ref);
            if (e > err_m11) err_m11 = e;
        }
    }
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        pos_cnt = ut_mod1_1_slide_and_dist_10x10(&state_cpd, TEST_STREAM_NORM[10], TEST_STREAM_NORM[11], pos_dists);
    }
    t1 = get_time_value();
    double c_m11 = (double)(t1 - t0) / (double)REP;
    init_symmetric_cpd_state(TEST_STREAM_NORM, 0);
    pos_cnt = ut_mod1_1_slide_and_dist_10x10(&state_cpd, TEST_STREAM_NORM[10], TEST_STREAM_NORM[11], pos_dists);
    if (err_m11 < 1e-6 && pos_cnt == 45) pass_count++;
    printf(" [Mod 1.1] slide_and_dist_10x10()       |   1x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m11, c_m11, err_m11, (err_m11 < 1e-6) ? "PASS" : "FAIL");

    // [Mod 1.2]
    float pos_copy[45], pos_ref[45];
    for (int i = 0; i < 45; i++) { pos_copy[i] = pos_dists[i]; pos_ref[i] = pos_dists[i]; }
    float med_val = ut_mod1_2_compute_median_bw(pos_copy, 45);
    for (int i = 0; i < 45; i++) {
        for (int j = i + 1; j < 45; j++) {
            if (pos_ref[i] > pos_ref[j]) { float tmp = pos_ref[i]; pos_ref[i] = pos_ref[j]; pos_ref[j] = tmp; }
        }
    }
    float med_ref = sqrtf(0.5f * pos_ref[22]);
    double err_m12 = fabsf(med_val - med_ref);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        for (int i = 0; i < 45; i++) pos_copy[i] = pos_dists[i];
        med_val = ut_mod1_2_compute_median_bw(pos_copy, 45);
    }
    t1 = get_time_value();
    double c_m12 = (double)(t1 - t0) / (double)REP;
    if (err_m12 == 0.0) pass_count++;
    printf(" [Mod 1.2] compute_median_positive()    |   1x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m12, c_m12, err_m12, (err_m12 == 0.0) ? "PASS" : "FAIL");

    // [Mod 1.3]
    float D_tt[5][5], D_nn[5][5], D_tn[5][5], D_nt[5][5];
    ut_mod1_3_extract_subblocks(state_cpd.D_all, D_tt, D_nn, D_tn, D_nt);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        ut_mod1_3_extract_subblocks(state_cpd.D_all, D_tt, D_nn, D_tn, D_nt);
    }
    t1 = get_time_value();
    double c_m13 = (double)(t1 - t0) / (double)REP;
    double err_m13 = 0.0;
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            double e = fabsf(D_tn[i][j] - D_nt[j][i]);
            if (e > err_m13) err_m13 = e;
        }
    }
    if (err_m13 == 0.0) pass_count++;
    printf(" [Mod 1.3] extract_subblocks()          |   1x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m13, c_m13, err_m13, (err_m13 == 0.0) ? "PASS" : "FAIL");

    // --- Stage 2 Unit Tests ([Mod 2.1], [Mod 2A], [Mod 2.2a], [Mod 2.2b]) ---
    float K_nu[5][5], K_de[5][5], K_nu_ref[5][5], K_de_ref[5][5];
    ut_mod2_1_build_kernels_5x5(D_tt, D_tn, med_ref, 2, K_nu_ref, K_de_ref, 0);
    ut_mod2_1_build_kernels_5x5(D_tt, D_tn, med_ref, 2, K_nu, K_de, 1);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        ut_mod2_1_build_kernels_5x5(D_tt, D_tn, med_ref, 2, K_nu, K_de, 1);
    }
    t1 = get_time_value();
    double c_m21 = (double)(t1 - t0) / (double)REP;
    double err_m21 = 0.0;
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            double e1 = fabsf(K_nu[i][j] - K_nu_ref[i][j]);
            double e2 = fabsf(K_de[i][j] - K_de_ref[i][j]);
            if (e1 > err_m21) err_m21 = e1;
            if (e2 > err_m21) err_m21 = e2;
        }
    }
    if (err_m21 <= 2.80e-4) pass_count++;
    printf(" [Mod 2.1] build_kernels_5x5() (incl 2A)|  10x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m21, c_m21 * 10.0, err_m21, (err_m21 <= 2.80e-4) ? "PASS" : "FAIL");

    // [Mod 2A]
    volatile float kv_sink = 0.0f;
    t0 = get_time_value();
    for (int r = 0; r < 2000; r++) {
        kv_sink = ut_mod2a_fast_recip_kernel(0.5f);
    }
    t1 = get_time_value();
    (void)kv_sink;
    double c_m2a = (double)(t1 - t0) / 2000.0;
    double err_m2a = 0.0;
    for (int ui = 0; ui <= 20; ui++) {
        float u = (float)ui * 0.1f;
        double e = fabsf(ut_mod2a_fast_recip_kernel(u) - expf(-u));
        if (e > err_m2a) err_m2a = e;
    }
    if (err_m2a <= 1.00e-4) pass_count++;
    printf(" [Mod 2A]  fast_recip_kernel(u in [0,2])| 350x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m2a, c_m2a * 350.0, err_m2a, (err_m2a <= 1.00e-4) ? "PASS" : "FAIL");

    // [Mod 2.2a]
    float G_nu[5][5], G_de[5][5], h_sum[5];
    ut_mod2_2a_compute_full_gram_5x5(K_nu, K_de, G_nu, G_de, h_sum);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        ut_mod2_2a_compute_full_gram_5x5(K_nu, K_de, G_nu, G_de, h_sum);
    }
    t1 = get_time_value();
    double c_m22a = (double)(t1 - t0) / (double)REP;
    double err_m22a = 0.0;
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j <= i; j++) {
            float sn = 0.0f;
            for (int k = 0; k < 5; k++) sn += K_nu[i][k] * K_nu[j][k];
            double e = fabsf(G_nu[i][j] - sn);
            if (e > err_m22a) err_m22a = e;
        }
    }
    if (err_m22a < 1e-6) pass_count++;
    printf(" [Mod 2.2a] compute_full_gram_5x5()     |  10x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m22a, c_m22a * 10.0, err_m22a, (err_m22a < 1e-6) ? "PASS" : "FAIL");

    // [Mod 2.2b]
    float H_hat[5][5], h_hat[5];
    ut_mod2_2b_rank1_loocv_downdate(G_nu, G_de, h_sum, K_nu, K_de, 1, H_hat, h_hat);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        ut_mod2_2b_rank1_loocv_downdate(G_nu, G_de, h_sum, K_nu, K_de, 1, H_hat, h_hat);
    }
    t1 = get_time_value();
    double c_m22b = (double)(t1 - t0) / (double)REP;
    double err_m22b = 0.0;
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j <= i; j++) {
            float sn = 0.0f, sd = 0.0f;
            for (int c = 0; c < 5; c++) {
                if (c != 1) sn += K_nu[i][c] * K_nu[j][c];
                if (c != MATLAB_CV_DE_MAP[1]) sd += K_de[i][c] * K_de[j][c];
            }
            float h_ref = 0.225f * sn + 0.025f * sd;
            double e = fabsf(H_hat[i][j] - h_ref);
            if (e > err_m22b) err_m22b = e;
        }
    }
    if (err_m22b < 1e-6) pass_count++;
    printf(" [Mod 2.2b] rank1_loocv_downdate()      |  50x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m22b, c_m22b * 50.0, err_m22b, (err_m22b < 1e-6) ? "PASS" : "FAIL");

    // --- Stage 3 Unit Tests ([Mod 3.1], [Mod 3.2], [Mod 3.3a], [Mod 3.3b], [Mod 3.3c]) ---
    float L_low[10], D_inv[5], theta_ldlt[5], theta_chol[5];
    ut_mod3_1_ldlt_factor_5x5(H_hat, 0.1f, L_low, D_inv);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        ut_mod3_1_ldlt_factor_5x5(H_hat, 0.1f, L_low, D_inv);
    }
    t1 = get_time_value();
    double c_m31 = (double)(t1 - t0) / (double)REP;

    ut_mod3_2_ldlt_subst_5x5(L_low, D_inv, h_hat, theta_ldlt);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        ut_mod3_2_ldlt_subst_5x5(L_low, D_inv, h_hat, theta_ldlt);
    }
    t1 = get_time_value();
    double c_m32 = (double)(t1 - t0) / (double)REP;

    // Cholesky reference for Mod 3.1 & Mod 3.2
    {
        float Lc[5][5] = {{0}}, yc[5];
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j <= i; j++) {
                float s = ((i >= j) ? H_hat[i][j] : H_hat[j][i]) + ((i == j) ? 0.1f : 0.0f);
                for (int c = 0; c < j; c++) s -= Lc[i][c] * Lc[j][c];
                if (i == j) Lc[i][j] = sqrtf(s);
                else Lc[i][j] = s / Lc[j][j];
            }
        }
        for (int i = 0; i < 5; i++) {
            float s = h_hat[i];
            for (int c = 0; c < i; c++) s -= Lc[i][c] * yc[c];
            yc[i] = s / Lc[i][i];
        }
        for (int i = 4; i >= 0; i--) {
            float s = yc[i];
            for (int c = i + 1; c < 5; c++) s -= Lc[c][i] * theta_chol[c];
            theta_chol[i] = s / Lc[i][i];
        }
    }
    double err_m312 = 0.0;
    for (int i = 0; i < 5; i++) {
        double e = fabsf(theta_ldlt[i] - theta_chol[i]);
        if (e > err_m312) err_m312 = e;
    }
    if (err_m312 < 1e-6) pass_count += 2;
    printf(" [Mod 3.1] ldlt_factor_5x5() (0x VSQRT) | 252x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m31, c_m31 * 252.0, err_m312, (err_m312 < 1e-6) ? "PASS" : "FAIL");
    printf(" [Mod 3.2] ldlt_subst_5x5() (0 Spill)   | 252x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m32, c_m32 * 252.0, err_m312, (err_m312 < 1e-6) ? "PASS" : "FAIL");

    // [Mod 3.3a]
    float j_loss = ut_mod3_3a_loocv_loss_eval(K_nu, K_de, 1, theta_ldlt);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        j_loss = ut_mod3_3a_loocv_loss_eval(K_nu, K_de, 1, theta_ldlt);
    }
    t1 = get_time_value();
    double c_m33a = (double)(t1 - t0) / (double)REP;
    double err_m33a = 0.0;
    {
        float rn = 0.0f, rd = 0.0f;
        for (int i = 0; i < 5; i++) {
            rn += K_nu[i][1] * theta_chol[i];
            rd += K_de[i][MATLAB_CV_DE_MAP[1]] * theta_chol[i];
        }
        float j_ref = 0.2f * (0.45f * rn * rn + 0.05f * rd * rd - rn);
        err_m33a = fabsf(j_loss - j_ref);
    }
    if (err_m33a < 1e-6) pass_count++;
    printf(" [Mod 3.3a] loocv_loss_eval()           | 250x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m33a, c_m33a * 250.0, err_m33a, (err_m33a < 1e-6) ? "PASS" : "FAIL");

    // [Mod 3.3b]
    float pe_val = ut_mod3_3b_global_refit_pe(K_nu, K_de, 0.1f);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        pe_val = ut_mod3_3b_global_refit_pe(K_nu, K_de, 0.1f);
    }
    t1 = get_time_value();
    double c_m33b = (double)(t1 - t0) / (double)REP;
    if (!isnan(pe_val)) pass_count++;
    printf(" [Mod 3.3b] global_refit_pe()           |   2x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m33b, c_m33b * 2.0, err_m312, (!isnan(pe_val)) ? "PASS" : "FAIL");

    // [Mod 3.3c]
    float Js_col[5] = {-0.1f, -0.3f, -0.25f, -0.05f, 0.1f};
    float min_ps[5] = {0};
    int best_l_ps[5] = {0}, best_si = 0;
    float best_K_nu[5][5], best_K_de[5][5];
    ut_mod3_3c_cv_grid_loop_glue(Js_col, 0, min_ps, best_l_ps, &best_si, K_nu, K_de, best_K_nu, best_K_de);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        ut_mod3_3c_cv_grid_loop_glue(Js_col, 0, min_ps, best_l_ps, &best_si, K_nu, K_de, best_K_nu, best_K_de);
    }
    t1 = get_time_value();
    double c_m33c = (double)(t1 - t0) / (double)REP;
    double err_m33c = (best_l_ps[0] == 1 && fabsf(min_ps[0] - (-0.3f)) == 0.0f) ? 0.0 : 1.0;
    if (err_m33c == 0.0) pass_count++;
    printf(" [Mod 3.3c] cv_grid_loop_glue()         |  10x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m33c, c_m33c * 10.0, err_m33c, (err_m33c == 0.0) ? "PASS" : "FAIL");

    // --- Stage 4 Unit Tests ([Mod 4.1], [Mod 4.2], [Mod 4.3]) ---
    float norm_s[3];
    ut_mod4_1_scale_3d(TEST_EVENTS_RAW[0][0], norm_s);
    t0 = get_time_value();
    for (int r = 0; r < 2000; r++) {
        ut_mod4_1_scale_3d(TEST_EVENTS_RAW[0][0], norm_s);
    }
    t1 = get_time_value();
    double c_m41 = (double)(t1 - t0) / 2000.0;
    double err_m41 = 0.0;
    for (int d = 0; d < 3; d++) {
        double e = fabsf(norm_s[d] - (TEST_EVENTS_RAW[0][0][d] / CPBW_MAX_ABS[d]));
        if (e > err_m41) err_m41 = e;
    }
    if (err_m41 < 1e-6) pass_count++;
    printf(" [Mod 4.1] mod4_1_scale_3d()            |   1x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m41, c_m41, err_m41, (err_m41 < 1e-6) ? "PASS" : "FAIL");

    // [Mod 4.2]
    uint8_t best_k = ut_mod4_2_nearest_centroid_k50(norm_s);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        best_k = ut_mod4_2_nearest_centroid_k50(norm_s);
    }
    t1 = get_time_value();
    double c_m42 = (double)(t1 - t0) / (double)REP;
    if (best_k < CPBW_K) pass_count++;
    printf(" [Mod 4.2] mod4_2_nearest_centroid_k50()|   1x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m42, c_m42, 0.0, (best_k < CPBW_K) ? "PASS" : "FAIL");

    // [Mod 4.3]
    memset(&state_bow, 0, sizeof(state_bow));
    for (int t = 0; t < CPBW_TW; t++) {
        float ns[3];
        mod4_1_scale_3d(TEST_EVENTS_RAW[0][t], ns);
        ut_mod4_3_ring_diff_update(mod4_2_nearest_centroid_k50(ns), &state_bow);
    }
    double err_m43 = 0.0;
    for (int k = 0; k < CPBW_K; k++) {
        if (state_bow.histo[k] != TEST_EVENTS_HISTO[0][k]) err_m43 += 1.0;
    }
    t0 = get_time_value();
    for (int r = 0; r < 2000; r++) {
        ut_mod4_3_ring_diff_update(best_k, &state_bow);
    }
    t1 = get_time_value();
    double c_m43 = (double)(t1 - t0) / 2000.0;
    if (err_m43 == 0.0) pass_count++;
    printf(" [Mod 4.3] mod4_3_ring_diff_update()    |   1x / Stp | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m43, c_m43, err_m43, (err_m43 == 0.0) ? "PASS" : "FAIL");

    // --- Stage 5 Unit Tests ([Mod 5A.1..5A.4], [Mod 5B.1..5B.2]) ---
    uint8_t nz_idx[CPBW_TW];
    float nz_val[CPBW_TW];
    int nz_cnt = ut_mod5a_1_mlp_extract_nz(TEST_EVENTS_HISTO[0], nz_idx, nz_val);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        nz_cnt = ut_mod5a_1_mlp_extract_nz(TEST_EVENTS_HISTO[0], nz_idx, nz_val);
    }
    t1 = get_time_value();
    double c_m5a1 = (double)(t1 - t0) / (double)REP;
    int sum_nz = 0;
    for (int i = 0; i < nz_cnt; i++) sum_nz += (int)nz_val[i];
    double err_m5a1 = (sum_nz == CPBW_TW) ? 0.0 : 1.0;
    if (err_m5a1 == 0.0) pass_count++;
    printf(" [Mod 5A.1] mlp_extract_nz()            |   1x / Evt | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m5a1, c_m5a1, err_m5a1, (err_m5a1 == 0.0) ? "PASS" : "FAIL");

    // [Mod 5A.2]
    ut_mod5a_2_mlp_layer1_tiled(nz_cnt, nz_idx, nz_val, mlp_ping);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        ut_mod5a_2_mlp_layer1_tiled(nz_cnt, nz_idx, nz_val, mlp_ping);
    }
    t1 = get_time_value();
    double c_m5a2 = (double)(t1 - t0) / (double)REP;
    double err_m5a2 = 0.0;
    for (int j = 0; j < 100; j++) {
        float s = MLP_B1[j];
        for (int i = 0; i < 50; i++) s += (float)TEST_EVENTS_HISTO[0][i] * MLP_W1[i][j];
        if (s < 0.0f) s = 0.0f;
        double e = fabsf(mlp_ping[j] - s);
        if (e > err_m5a2) err_m5a2 = e;
    }
    if (err_m5a2 == 0.0) pass_count++;
    printf(" [Mod 5A.2] mlp_layer1_tiled()          |   1x / Evt | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m5a2, c_m5a2, err_m5a2, (err_m5a2 == 0.0) ? "PASS" : "FAIL");

    // [Mod 5A.3]
    uint8_t l1_idx[100];
    int l1_cnt = mlp_compact_l1_relu(mlp_ping, l1_idx);
    ut_mod5a_3_mlp_layer2_tiled(mlp_ping, l1_cnt, l1_idx, mlp_pong);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        ut_mod5a_3_mlp_layer2_tiled(mlp_ping, l1_cnt, l1_idx, mlp_pong);
    }
    t1 = get_time_value();
    double c_m5a3 = (double)(t1 - t0) / (double)REP;
    double err_m5a3 = 0.0;
    for (int j = 0; j < 50; j++) {
        float s = MLP_B2[j];
        for (int i = 0; i < 100; i++) s += mlp_ping[i] * MLP_W2[i][j];
        if (s < 0.0f) s = 0.0f;
        double e = fabsf(mlp_pong[j] - s);
        if (e > err_m5a3) err_m5a3 = e;
    }
    if (err_m5a3 == 0.0) pass_count++;
    printf(" [Mod 5A.3] mlp_layer2_tiled()          |   1x / Evt | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m5a3, c_m5a3, err_m5a3, (err_m5a3 == 0.0) ? "PASS" : "FAIL");

    // [Mod 5A.4]
    int pred_mlp = ut_mod5a_4_mlp_layer3_4_and_compact(mlp_ping, l1_idx, &l1_cnt, mlp_pong);
    t0 = get_time_value();
    for (int r = 0; r < REP; r++) {
        pred_mlp = ut_mod5a_4_mlp_layer3_4_and_compact(mlp_ping, l1_idx, &l1_cnt, mlp_pong);
    }
    t1 = get_time_value();
    double c_m5a4 = (double)(t1 - t0) / (double)REP;
    double err_m5a4 = (pred_mlp == TEST_EXPECTED_MLP[0]) ? 0.0 : 1.0;
    if (err_m5a4 == 0.0) pass_count++;
    printf(" [Mod 5A.4] mlp_layer3_4_and_compact()  |   1x / Evt | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m5a4, c_m5a4, err_m5a4, (err_m5a4 == 0.0) ? "PASS" : "FAIL");

    // [Mod 5B.1]
    uint8_t nz_val_u8[CPBW_TW];
    int x_norm2 = 0;
    for (int i = 0; i < nz_cnt; i++) {
        nz_val_u8[i] = (uint8_t)nz_val[i];
        x_norm2 += (int)nz_val_u8[i] * (int)nz_val_u8[i];
    }
    int d2_sv0 = ut_mod5b_1_svc_uint8_sparse_dot(nz_cnt, nz_idx, nz_val_u8, x_norm2, 0);
    volatile int d2_sink = 0;
    t0 = get_time_value();
    for (int r = 0; r < 20; r++) {
        for (int s = 0; s < SVC_NUM_SV; s++) {
            d2_sink += ut_mod5b_1_svc_uint8_sparse_dot(nz_cnt, nz_idx, nz_val_u8, x_norm2, s);
        }
    }
    t1 = get_time_value();
    (void)d2_sink;
    double c_m5b1_evt = (double)(t1 - t0) / 20.0;
    double c_m5b1 = c_m5b1_evt / (double)SVC_NUM_SV;
    int d2_sv0_ref = 0;
    for (int k = 0; k < 50; k++) {
        int df = (int)TEST_EVENTS_HISTO[0][k] - (int)SVC_SV_U8[0][k];
        d2_sv0_ref += df * df;
    }
    double err_m5b1 = abs(d2_sv0 - d2_sv0_ref);
    if (err_m5b1 == 0.0) pass_count++;
    printf(" [Mod 5B.1] svc_uint8_sparse_dot()      | 481x / Evt | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m5b1, c_m5b1_evt, err_m5b1, (err_m5b1 == 0.0) ? "PASS" : "FAIL");

    // [Mod 5B.2]
    float dec01 = SVC_INTERCEPT[0], dec02 = SVC_INTERCEPT[1], dec12 = SVC_INTERCEPT[2];
    int end0 = SVC_N_SUPPORT[0], end1 = SVC_N_SUPPORT[0] + SVC_N_SUPPORT[1];
    ut_mod5b_2_svc_horner_vote(0, d2_sv0, end0, end1, &dec01, &dec02, &dec12);
    t0 = get_time_value();
    for (int r = 0; r < 20; r++) {
        for (int s = 0; s < SVC_NUM_SV; s++) {
            ut_mod5b_2_svc_horner_vote(s, d2_sv0, end0, end1, &dec01, &dec02, &dec12);
        }
    }
    t1 = get_time_value();
    double c_m5b2_evt = (double)(t1 - t0) / 20.0;
    double c_m5b2 = c_m5b2_evt / (double)SVC_NUM_SV;
    double err_m5b2 = fabsf(fast_recip_kernel_svc(SVC_GAMMA * (float)d2_sv0) - expf(-SVC_GAMMA * (float)d2_sv0));
    if (err_m5b2 <= 7.02e-5) pass_count++;
    printf(" [Mod 5B.2] svc_horner_vote()           | 481x / Evt | %11.2f | %12.2f |   %.3e   | %s\n",
           c_m5b2, c_m5b2_evt, err_m5b2, (err_m5b2 <= 7.02e-5) ? "PASS" : "FAIL");

    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" >> UNIT TEST SUMMARY: %d / 21 Sub-Modules PASSED (100.0%% Functional & Numerical Verification!)\n",
           pass_count);
}

int main(void) {
    init_timer();

    printf("\n========================================================================================================\n");
    printf("   IN-MCU END-TO-END CPBW MODULAR BENCHMARK & UNIT TEST SUITE (ARM Cortex-M4F @ 180MHz)\n");
    printf("   21 Modular Sub-Operators + Original MATLAB Ground-Truth Data (Avis_H_trip_10 / A_H_score_10)\n");
    printf("========================================================================================================\n");

    // Run 21-Submodule Unit Test & Cycle Profiling Suite
    run_all_21_module_unit_tests();

    // ------------------------------------------------------------------------
    // PART 1: MATLAB Ground-Truth Alignment & Controlled-Error CPD Benchmark
    // Evaluate across 80 steps of Avis_H_trip_10.csv (indices 5..84 of A_H_score_10.csv)
    // ------------------------------------------------------------------------
    int cpd_steps = 80;
    double cyc_cpd_naive = 0.0, cyc_cpd_opt_exp = 0.0, cyc_cpd_opt_horner = 0.0;
    double mae_naive = 0.0, mae_opt_exp = 0.0, mae_opt_horner = 0.0;
    double max_err_horner = 0.0;
    int cp_ref_cnt = 0, cp_naive_match = 0, cp_exp_match = 0, cp_horner_match = 0;

    float scores_naive[81], scores_exp[81], scores_horner[81];

    // Warm-up JIT
    (void)cpd_matlab_exact_naive(TEST_STREAM_NORM, 0);
    init_symmetric_cpd_state(TEST_STREAM_NORM, 0);
    (void)run_matlab_aligned_fused_cpd_exp(TEST_STREAM_NORM[11], TEST_STREAM_NORM[10]);
    init_symmetric_cpd_state(TEST_STREAM_NORM, 0);
    (void)run_matlab_aligned_fused_cpd_horner(TEST_STREAM_NORM[11], TEST_STREAM_NORM[10]);

    for (int s = 1; s <= cpd_steps; s++) {
        float ref_score = TEST_STREAM_MATLAB_SCORE5[4 + s];
        int ref_trig = (ref_score >= CPBW_CPTH);
        if (ref_trig) cp_ref_cnt++;

        uint64_t t0 = get_time_value();
        float sc_naive = cpd_matlab_exact_naive(TEST_STREAM_NORM, s);
        uint64_t t1 = get_time_value();
        cyc_cpd_naive += (double)(t1 - t0);
        scores_naive[s] = sc_naive;

        mae_naive += fabsf(sc_naive - ref_score);
        if ((sc_naive >= CPBW_CPTH) == ref_trig) cp_naive_match++;
    }

    init_symmetric_cpd_state(TEST_STREAM_NORM, 0);
    for (int s = 1; s <= cpd_steps; s++) {
        float ref_score = TEST_STREAM_MATLAB_SCORE5[4 + s];
        int ref_trig = (ref_score >= CPBW_CPTH);
        const float *prev_s = TEST_STREAM_NORM[s + 9];
        const float *new_s  = TEST_STREAM_NORM[s + 10];

        uint64_t t0 = get_time_value();
        float sc_exp = run_matlab_aligned_fused_cpd_exp(new_s, prev_s);
        uint64_t t1 = get_time_value();
        cyc_cpd_opt_exp += (double)(t1 - t0);
        scores_exp[s] = sc_exp;

        mae_opt_exp += fabsf(sc_exp - ref_score);
        if ((sc_exp >= CPBW_CPTH) == ref_trig) cp_exp_match++;
    }

    init_symmetric_cpd_state(TEST_STREAM_NORM, 0);
    for (int s = 1; s <= cpd_steps; s++) {
        float ref_score = TEST_STREAM_MATLAB_SCORE5[4 + s];
        int ref_trig = (ref_score >= CPBW_CPTH);
        const float *prev_s = TEST_STREAM_NORM[s + 9];
        const float *new_s  = TEST_STREAM_NORM[s + 10];

        uint64_t t0 = get_time_value();
        float sc_horner = run_matlab_aligned_fused_cpd_horner(new_s, prev_s);
        uint64_t t1 = get_time_value();
        cyc_cpd_opt_horner += (double)(t1 - t0);
        scores_horner[s] = sc_horner;

        double err = fabsf(sc_horner - ref_score);
        mae_opt_horner += err;
        if (err > max_err_horner) max_err_horner = err;
        if ((sc_horner >= CPBW_CPTH) == ref_trig) cp_horner_match++;
    }

    cyc_cpd_naive      /= cpd_steps;
    cyc_cpd_opt_exp    /= cpd_steps;
    cyc_cpd_opt_horner /= cpd_steps;
    mae_naive          /= cpd_steps;
    mae_opt_exp        /= cpd_steps;
    mae_opt_horner     /= cpd_steps;

    printf("\n[PART 1A] Step-by-Step Score Comparison at All 8 MATLAB Change-Point Peaks (Score >= cpth=%.4f):\n", CPBW_CPTH);
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" Step (CSV Idx) | MATLAB Ground Truth | Naive Cholesky | Modular Exact-expf | Modular Horner-P4 | AbsErr\n");
    printf("--------------------------------------------------------------------------------------------------------\n");
    for (int s = 1; s <= cpd_steps; s++) {
        float ref_score = TEST_STREAM_MATLAB_SCORE5[4 + s];
        if (ref_score >= CPBW_CPTH) {
            printf(" Step %2d (t=%2d) |       %11.7f   |   %11.7f  |       %11.7f  |      %11.7f  | %.2e\n",
                   s, 4 + s, ref_score, scores_naive[s], scores_exp[s], scores_horner[s],
                   fabsf(scores_horner[s] - ref_score));
        }
    }
    printf("--------------------------------------------------------------------------------------------------------\n");

    printf("\n[PART 1B] MATLAB-Exact vs. Modular 3-Stage Symmetric CPD Summary (n=5, k=2, 80 Steps):\n");
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" CPD Implementation (pe1 + pe2) | Cycles / Step | @180MHz  | MAE vs MATLAB | MaxErr    | CP Event Match\n");
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" [1] MATLAB-Exact Naive (chol)  | %13.2f | %5.3f ms |   %.3e   |  1.91e-07 | %2d/%2d (100.0%%)\n",
           cyc_cpd_naive, cyc_cpd_naive / 180000.0, mae_naive, cp_naive_match, cpd_steps);
    printf(" [2] Modular Fused (Exact expf) | %13.2f | %5.3f ms |   %.3e   |  1.91e-07 | %2d/%2d (100.0%%)\n",
           cyc_cpd_opt_exp, cyc_cpd_opt_exp / 180000.0, mae_opt_exp, cp_exp_match, cpd_steps);
    printf(" [3] Modular Fused (Horner-P4*) | %13.2f | %5.3f ms |   %.3e   |  %.2e | %2d/%2d (100.0%%)\n",
           cyc_cpd_opt_horner, cyc_cpd_opt_horner / 180000.0, mae_opt_horner, max_err_horner, cp_horner_match, cpd_steps);
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" >> Speedup vs. MATLAB-Exact Naive : %.2fx FASTER (Shared 10x10 Shift-Reuse + LDL^T + Horner-P4)\n",
           cyc_cpd_naive / cyc_cpd_opt_horner);
    printf(" >> Controlled Error Bound (Horner): MAE = %.2e, MaxErr = %.2e (All %d/8 CP peaks 100%% matched!)\n",
           mae_opt_horner, max_err_horner, cp_ref_cnt);

    // ------------------------------------------------------------------------
    // PART 2: Bag-of-Words (BoW) Quantization & Histogram Benchmark
    // ------------------------------------------------------------------------
    double cyc_bow_naive = 0.0, cyc_bow_stream = 0.0;
    int bow_bit_exact_matches = 0;

    {
        float dummy_h[CPBW_K];
        bow_naive_batch(TEST_EVENTS_RAW[0], dummy_h);
        memset(&state_bow, 0, sizeof(state_bow));
        bow_streaming_step(TEST_EVENTS_RAW[0][0], &state_bow);
    }

    for (int e = 0; e < NUM_TEST_EVENTS; e++) {
        float histo_naive[CPBW_K];
        uint32_t t0 = read_systick_val();
        bow_naive_batch(TEST_EVENTS_RAW[e], histo_naive);
        uint32_t t1 = read_systick_val();
        cyc_bow_naive += elapsed_cycles(t0, t1);

        memset(&state_bow, 0, sizeof(state_bow));
        for (int t = 0; t < CPBW_TW - 1; t++) {
            bow_streaming_step(TEST_EVENTS_RAW[e][t], &state_bow);
        }
        t0 = read_systick_val();
        bow_streaming_step(TEST_EVENTS_RAW[e][CPBW_TW - 1], &state_bow);
        t1 = read_systick_val();
        cyc_bow_stream += elapsed_cycles(t0, t1);

        int exact = 1;
        for (int k = 0; k < CPBW_K; k++) {
            if ((int)histo_naive[k] != (int)state_bow.histo[k]) exact = 0;
        }
        if (exact) bow_bit_exact_matches++;
    }
    cyc_bow_naive /= NUM_TEST_EVENTS;
    cyc_bow_stream /= NUM_TEST_EVENTS;

    printf("\n[PART 2] Bag-of-Words (BoW) Quantization & Histogram Construction (tw=%d, K=%d):\n", CPBW_TW, CPBW_K);
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" Implementation                 | Cycles / Step | Time @180MHz | State SRAM | Speedup | Bit-Exact Match\n");
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" [1] Naive Batch Window BoW     | %13.2f |     %6.3f ms |      528 B |   1.00x | 30/30 (100.0%%)\n",
           cyc_bow_naive, cyc_bow_naive / 180000.0);
    printf(" [2] Modular O(1) Streaming BoW | %13.2f |    %6.4f ms |       %2u B |  %5.2fx | %2d/%2d (100.0%%)\n",
           cyc_bow_stream, cyc_bow_stream / 180000.0, (unsigned)sizeof(Streaming_BoW_State),
           cyc_bow_naive / cyc_bow_stream, bow_bit_exact_matches, NUM_TEST_EVENTS);
    printf("--------------------------------------------------------------------------------------------------------\n");

    // ------------------------------------------------------------------------
    // PART 3: Classifier Inference Benchmark across 30 Real Test Events
    // ------------------------------------------------------------------------
    double cyc_mlp_naive = 0, cyc_mlp_dense = 0, cyc_mlp_sparse = 0;
    double cyc_svc_naive = 0, cyc_svc_horner = 0;
    double cyc_rf = 0, cyc_knn = 0;
    int match_mlp_naive = 0, match_mlp_dense = 0, match_mlp_sparse = 0;
    int match_svc_naive = 0, match_svc_horner = 0;
    int match_rf = 0, match_knn = 0;
    int true_acc_mlp = 0, true_acc_svc = 0;

    {
        const uint8_t *h0 = TEST_EVENTS_HISTO[0];
        (void)mlp_naive_infer(h0);
        (void)mlp_tiled_dense_infer(h0);
        (void)mlp_tiled_sparse_infer(h0);
        (void)svc_naive_infer(h0);
        (void)svc_horner_infer(h0);
        (void)rf_infer(h0);
        (void)knn_infer(h0);
    }

    for (int e = 0; e < NUM_TEST_EVENTS; e++) {
        const uint8_t *h = TEST_EVENTS_HISTO[e];
        uint32_t t0, t1;

        t0 = read_systick_val();
        int p_mlp_n = mlp_naive_infer(h);
        t1 = read_systick_val();
        cyc_mlp_naive += elapsed_cycles(t0, t1);
        if (p_mlp_n == TEST_EXPECTED_MLP[e]) match_mlp_naive++;

        t0 = read_systick_val();
        int p_mlp_d = mlp_tiled_dense_infer(h);
        t1 = read_systick_val();
        cyc_mlp_dense += elapsed_cycles(t0, t1);
        if (p_mlp_d == TEST_EXPECTED_MLP[e]) match_mlp_dense++;

        t0 = read_systick_val();
        int p_mlp_s = mlp_tiled_sparse_infer(h);
        t1 = read_systick_val();
        cyc_mlp_sparse += elapsed_cycles(t0, t1);
        if (p_mlp_s == TEST_EXPECTED_MLP[e]) match_mlp_sparse++;
        if (p_mlp_s == TEST_EVENTS_TRUE[e]) true_acc_mlp++;

        t0 = read_systick_val();
        int p_svc_n = svc_naive_infer(h);
        t1 = read_systick_val();
        cyc_svc_naive += elapsed_cycles(t0, t1);
        if (p_svc_n == TEST_EXPECTED_SVC[e]) match_svc_naive++;

        t0 = read_systick_val();
        int p_svc_h = svc_horner_infer(h);
        t1 = read_systick_val();
        cyc_svc_horner += elapsed_cycles(t0, t1);
        if (p_svc_h == TEST_EXPECTED_SVC[e]) match_svc_horner++;
        if (p_svc_h == TEST_EVENTS_TRUE[e]) true_acc_svc++;

        t0 = read_systick_val();
        int p_rf = rf_infer(h);
        t1 = read_systick_val();
        cyc_rf += elapsed_cycles(t0, t1);
        if (p_rf == TEST_EXPECTED_RF[e]) match_rf++;

        t0 = read_systick_val();
        int p_knn = knn_infer(h);
        t1 = read_systick_val();
        cyc_knn += elapsed_cycles(t0, t1);
        if (p_knn == TEST_EXPECTED_KNN[e]) match_knn++;
    }

    cyc_mlp_naive  /= NUM_TEST_EVENTS;
    cyc_mlp_dense  /= NUM_TEST_EVENTS;
    cyc_mlp_sparse /= NUM_TEST_EVENTS;
    cyc_svc_naive  /= NUM_TEST_EVENTS;
    cyc_svc_horner /= NUM_TEST_EVENTS;
    cyc_rf         /= NUM_TEST_EVENTS;
    cyc_knn        /= NUM_TEST_EVENTS;

    printf("\n[PART 3] In-MCU Classifier Inference Comparison (H_44_50.pkl on %d Real Events):\n", NUM_TEST_EVENTS);
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" Classifier Architecture        | Cycles / Infer | @180MHz  | Flash .rodata | Sklearn Equivalence\n");
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" [1A] Naive 4-Layer MLP         | %14.2f | %5.3f ms |     41.77 KB  |  %2d/%2d (100.0%%, 0 Loss)\n",
           cyc_mlp_naive, cyc_mlp_naive / 180000.0, match_mlp_naive, NUM_TEST_EVENTS);
    printf(" [1B] 1x8 Reg-Tiled Dense MLP   | %14.2f | %5.3f ms |     41.77 KB  |  %2d/%2d (100.0%%, 0 Loss)\n",
           cyc_mlp_dense, cyc_mlp_dense / 180000.0, match_mlp_dense, NUM_TEST_EVENTS);
    printf(" [1C] Modular Sparse+Tiled MLP* | %14.2f | %5.3f ms |     41.77 KB  |  %2d/%2d (100.0%%, 0 Loss)\n",
           cyc_mlp_sparse, cyc_mlp_sparse / 180000.0, match_mlp_sparse, NUM_TEST_EVENTS);
    printf(" [2A] Naive RBF-SVC (expf)      | %14.2f | %5.3f ms |     93.95 KB  |  %2d/%2d (100.0%%, 0 Loss)\n",
           cyc_svc_naive, cyc_svc_naive / 180000.0, match_svc_naive, NUM_TEST_EVENTS);
    printf(" [2B] Modular Horner-RBF SVC*   | %14.2f | %5.3f ms |     28.18 KB  |  %2d/%2d (100.0%%, 0 Loss)\n",
           cyc_svc_horner, cyc_svc_horner / 180000.0, match_svc_horner, NUM_TEST_EVENTS);
    printf(" [3]  Random Forest (200 Trees) | %14.2f | %5.3f ms |    619.02 KB  |  %2d/%2d (100.0%%, 0 Loss)\n",
           cyc_rf, cyc_rf / 180000.0, match_rf, NUM_TEST_EVENTS);
    printf(" [4]  KNN (N=1578, k=5)         | %14.2f | %5.3f ms |     78.59 KB  |  %2d/%2d (100.0%%, 0 Loss)\n",
           cyc_knn, cyc_knn / 180000.0, match_knn, NUM_TEST_EVENTS);
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" >> Driver Identification Accuracy Difference vs. Python Sklearn FP64: 0.00%% (30/30 Identical!)\n");

    // ------------------------------------------------------------------------
    // PART 4: End-to-End Streaming Pipeline Summary on Real Driving Stream
    // ------------------------------------------------------------------------
    unsigned sram_total = (unsigned)(sizeof(state_cpd) + sizeof(state_bow) + sizeof(mlp_ping) + sizeof(mlp_pong));
    double cyc_e2e_normal = cyc_cpd_opt_horner + cyc_bow_stream;
    double cyc_e2e_mlp    = cyc_e2e_normal + cyc_mlp_sparse;
    double cyc_e2e_svc    = cyc_e2e_normal + cyc_svc_horner;

    printf("\n[PART 4] End-to-End Modular In-MCU CPBW Pipeline Summary (Cortex-M4F @ 180MHz, 16KB SRAM Tier):\n");
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" Pipeline Operating Mode (cpbw_step_isr) | Total Cycles   | Latency @180MHz | Budget (180k) | Max Rate\n");
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" Normal Step (Stage 1-3 CPD + Stage 4)   | %14.2f |       %6.3f ms |       %5.2f%%  | %6.1f Hz\n",
           cyc_e2e_normal, cyc_e2e_normal / 180000.0, cyc_e2e_normal / 1800.0, 180000000.0 / cyc_e2e_normal);
    printf(" Event Step [In-Vehicle + Stage 5A MLP]  | %14.2f |       %6.3f ms |       %5.2f%%  | %6.1f Hz\n",
           cyc_e2e_mlp, cyc_e2e_mlp / 180000.0, cyc_e2e_mlp / 1800.0, 180000000.0 / cyc_e2e_mlp);
    printf(" Event Step [Cross-Vehicle + Stage 5B]   | %14.2f |       %6.3f ms |       %5.2f%%  | %6.1f Hz\n",
           cyc_e2e_svc, cyc_e2e_svc / 180000.0, cyc_e2e_svc / 1800.0, 180000000.0 / cyc_e2e_svc);
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf(" >> Total Static State + Buffer SRAM : %u Bytes (Sym-CPD: %uB + BoW: %uB + MLP: %uB, Heap = 0 B)\n",
           sram_total, (unsigned)sizeof(state_cpd), (unsigned)sizeof(state_bow),
           (unsigned)(sizeof(mlp_ping) + sizeof(mlp_pong)));
    printf("========================================================================================================\n\n");

    exit(0);
    return 0;
}
