#ifndef CPBW_STAGE5_CLS_H
#define CPBW_STAGE5_CLS_H

#include "cpd_common.h"
#include "cpbw_weights.h"

// ============================================================================
// Stage 5 (Phase 3): Event-Triggered Dual-Engine Classifier Co-Design
// - Stage 5A (In-Vehicle): L0/ReLU Dual-Sparse + 1x8 Output-Stationary Register-Tiled MLP (Theorem 5 — Eq. 14)
// - Stage 5B (Cross-Vehicle): Lossless uint8 Support-Vector + Horner-RBF SVC (Theorem 6 — Eq. 15–16)
// ============================================================================
#ifndef RELU_BRANCHLESS
#define RELU_BRANCHLESS(x) ((x) > 0.0f ? (x) : 0.0f)
#endif

// ----------------------------------------------------------------------------
// [Mod 5A.1] mlp_extract_nz()
// - Extracts non-zero BoW histogram support supp(x) (typical nnz = 10 / 50,
//   skipping 80% exact-zero inputs with 100% IEEE-754 Bit-Exactness, Ref [17])
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int mlp_extract_nz(
    const uint8_t histo_u8[CPBW_K],
    uint8_t nz_idx[CPBW_TW],
    float nz_val[CPBW_TW]
) {
    int nz_cnt = 0;
    for (int i = 0; i < 50; i++) {
        if (histo_u8[i] != 0) {
            nz_idx[nz_cnt] = (uint8_t)i;
            nz_val[nz_cnt] = (float)histo_u8[i];
            nz_cnt++;
        }
    }
    return nz_cnt;
}

// ----------------------------------------------------------------------------
// [Mod 5A.2] mlp_layer1_tiled()
// - Layer 1 (50 -> 100): 12 tiles of 1x8 Output-Stationary Register Tiling
//   (a0..a7 locked in S0–S7, w[0..7] in S10–S17, xv reused 8x in S8 -> saves 87.5% input VLDR, Ref [18])
//   + 1x4 tail tile + branchless ReLU into mlp_ping[100] (400 B)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void mlp_layer1_tiled(
    int nz_cnt,
    const uint8_t nz_idx[CPBW_TW],
    const float nz_val[CPBW_TW],
    float mlp_ping[100]
) {
    int j = 0;
    for (; j <= 92; j += 8) {
        float a0 = MLP_B1[j+0], a1 = MLP_B1[j+1], a2 = MLP_B1[j+2], a3 = MLP_B1[j+3];
        float a4 = MLP_B1[j+4], a5 = MLP_B1[j+5], a6 = MLP_B1[j+6], a7 = MLP_B1[j+7];
        for (int k = 0; k < nz_cnt; k++) {
            float xv = nz_val[k];
            const float *w = &MLP_W1[nz_idx[k]][j];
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
        for (int k = 0; k < nz_cnt; k++) {
            float xv = nz_val[k];
            const float *w = &MLP_W1[nz_idx[k]][96];
            a0 += xv * w[0]; a1 += xv * w[1]; a2 += xv * w[2]; a3 += xv * w[3];
        }
        mlp_ping[96] = RELU_BRANCHLESS(a0); mlp_ping[97] = RELU_BRANCHLESS(a1);
        mlp_ping[98] = RELU_BRANCHLESS(a2); mlp_ping[99] = RELU_BRANCHLESS(a3);
    }
}

// ----------------------------------------------------------------------------
// [Mod 5A.3] mlp_layer2_tiled()
// - Layer 2 (100 -> 50): 6 tiles of 1x8 Output-Stationary Register Tiling over
//   active ReLU neurons l1_idx[0..l1_cnt-1] (skipping ~43% ReLU zeros, Ref [17, 18])
//   + 1x2 tail tile into mlp_pong[50] (200 B)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void mlp_layer2_tiled(
    const float mlp_ping[100],
    int l1_cnt,
    const uint8_t l1_idx[100],
    float mlp_pong[50]
) {
    int j = 0;
    for (; j <= 40; j += 8) {
        float a0 = MLP_B2[j+0], a1 = MLP_B2[j+1], a2 = MLP_B2[j+2], a3 = MLP_B2[j+3];
        float a4 = MLP_B2[j+4], a5 = MLP_B2[j+5], a6 = MLP_B2[j+6], a7 = MLP_B2[j+7];
        for (int k = 0; k < l1_cnt; k++) {
            int i = l1_idx[k];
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
        for (int k = 0; k < l1_cnt; k++) {
            int i = l1_idx[k];
            float xv = mlp_ping[i];
            a0 += xv * MLP_W2[i][48];
            a1 += xv * MLP_W2[i][49];
        }
        mlp_pong[48] = RELU_BRANCHLESS(a0); mlp_pong[49] = RELU_BRANCHLESS(a1);
    }
}

// Helper for Mod 5A.4: Active L1 ReLU compaction
static inline __attribute__((always_inline)) int mlp_compact_l1_relu(
    const float mlp_ping[100],
    uint8_t l1_idx[100]
) {
    int l1_cnt = 0;
    for (int i = 0; i < 100; i++) {
        if (mlp_ping[i] > 0.0f) {
            l1_idx[l1_cnt++] = (uint8_t)i;
        }
    }
    return l1_cnt;
}

// Helper for Mod 5A.4: Layer 3 (50 -> 10 locked in S18–S27) + Layer 4 (10 -> 3 argmax)
static inline __attribute__((always_inline)) int mlp_layer3_4_in_reg(
    const float mlp_pong[50]
) {
    float h0 = MLP_B3[0], h1 = MLP_B3[1], h2 = MLP_B3[2], h3 = MLP_B3[3], h4 = MLP_B3[4];
    float h5 = MLP_B3[5], h6 = MLP_B3[6], h7 = MLP_B3[7], h8 = MLP_B3[8], h9 = MLP_B3[9];
    for (int i = 0; i < 50; i++) {
        float xv = mlp_pong[i];
        if (xv > 0.0f) {
            const float *w = MLP_W3[i];
            h0 += xv * w[0]; h1 += xv * w[1]; h2 += xv * w[2]; h3 += xv * w[3]; h4 += xv * w[4];
            h5 += xv * w[5]; h6 += xv * w[6]; h7 += xv * w[7]; h8 += xv * w[8]; h9 += xv * w[9];
        }
    }
    h0 = RELU_BRANCHLESS(h0); h1 = RELU_BRANCHLESS(h1); h2 = RELU_BRANCHLESS(h2); h3 = RELU_BRANCHLESS(h3); h4 = RELU_BRANCHLESS(h4);
    h5 = RELU_BRANCHLESS(h5); h6 = RELU_BRANCHLESS(h6); h7 = RELU_BRANCHLESS(h7); h8 = RELU_BRANCHLESS(h8); h9 = RELU_BRANCHLESS(h9);
    float h3_arr[10] = {h0, h1, h2, h3, h4, h5, h6, h7, h8, h9};
    float o0 = MLP_B4[0], o1 = MLP_B4[1], o2 = MLP_B4[2];
    for (int i = 0; i < 10; i++) {
        float xv = h3_arr[i];
        o0 += xv * MLP_W4[i][0];
        o1 += xv * MLP_W4[i][1];
        o2 += xv * MLP_W4[i][2];
    }
    int best_cls = 0;
    float max_v = o0;
    if (o1 > max_v) { max_v = o1; best_cls = 1; }
    if (o2 > max_v) { best_cls = 2; }
    return best_cls;
}

// ----------------------------------------------------------------------------
// [Mod 5A.4] mlp_layer3_4_and_compact()
// - Combines L1 ReLU index compaction + L2 ReLU sparse skip + L3 (50->10)
//   in-register accumulation + L4 (10->3) output argmax
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int mlp_layer3_4_and_compact(
    const float mlp_ping[100],
    uint8_t l1_idx[100],
    int *out_l1_cnt,
    const float mlp_pong[50]
) {
    *out_l1_cnt = mlp_compact_l1_relu(mlp_ping, l1_idx);
    return mlp_layer3_4_in_reg(mlp_pong);
}

// ----------------------------------------------------------------------------
// Stage 5A Complete Orchestrator: mlp_tiled_sparse_infer_mod()
// Composes [Mod 5A.1] -> [Mod 5A.2] -> [Mod 5A.3] -> [Mod 5A.4]
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int mlp_tiled_sparse_infer_mod(
    const uint8_t histo_u8[CPBW_K],
    float mlp_ping[100],
    float mlp_pong[50]
) {
    uint8_t nz_idx[CPBW_TW];
    float nz_val[CPBW_TW];
    // [Mod 5A.1]
    int nz_cnt = mlp_extract_nz(histo_u8, nz_idx, nz_val);
    // [Mod 5A.2]
    mlp_layer1_tiled(nz_cnt, nz_idx, nz_val, mlp_ping);
    // [Mod 5A.4 part 1: compact active L1 ReLU indices]
    uint8_t l1_idx[100];
    int l1_cnt = mlp_compact_l1_relu(mlp_ping, l1_idx);
    // [Mod 5A.3]
    mlp_layer2_tiled(mlp_ping, l1_cnt, l1_idx, mlp_pong);
    // [Mod 5A.4 part 2: L3 -> L4 in-register inference]
    return mlp_layer3_4_in_reg(mlp_pong);
}

// ----------------------------------------------------------------------------
// [Mod 5B.1] svc_uint8_sparse_dot()
// - Computes lossless integer squared Euclidean distance d_s^2 = ||x||^2 + ||v_s||^2 - 2 x^T v_s
//   over sparse non-zero BoW bins using uint8_t support vectors & uint16_t norms
//   (3.85x lossless Flash compression: 93.95 KB -> 28.18 KB, Ref [19])
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int svc_uint8_sparse_dot(
    int nz_cnt,
    const uint8_t nz_idx[CPBW_TW],
    const uint8_t nz_val[CPBW_TW],
    int x_norm2,
    int sv_idx
) {
    const uint8_t *sv = SVC_SV_U8[sv_idx];
    int dot = 0;
    for (int idx = 0; idx < nz_cnt; idx++) {
        dot += (int)nz_val[idx] * (int)sv[nz_idx[idx]];
    }
    return x_norm2 + (int)SVC_SV_NORM2[sv_idx] - 2 * dot;
}

// ----------------------------------------------------------------------------
// [Mod 5B.2] svc_horner_vote()
// - Evaluates Range-Reduced 4th-Order Horner RBF kernel K_tilde(gamma * d_s^2)
//   (0x expf, eliminating all 481 software expf calls) and accumulates OvO votes
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void svc_horner_vote(
    int sv_idx,
    int dist2_i,
    int end0,
    int end1,
    float *dec01,
    float *dec02,
    float *dec12
) {
    float kval = fast_recip_kernel_svc(SVC_GAMMA * (float)dist2_i);
    if (sv_idx < end0) {
        *dec01 += SVC_DUAL_COEF[0][sv_idx] * kval;
        *dec02 += SVC_DUAL_COEF[1][sv_idx] * kval;
    } else if (sv_idx < end1) {
        *dec01 += SVC_DUAL_COEF[0][sv_idx] * kval;
        *dec12 += SVC_DUAL_COEF[1][sv_idx] * kval;
    } else {
        *dec02 += SVC_DUAL_COEF[0][sv_idx] * kval;
        *dec12 += SVC_DUAL_COEF[1][sv_idx] * kval;
    }
}

// ----------------------------------------------------------------------------
// Stage 5B Complete Orchestrator: svc_horner_infer_mod()
// Composes [Mod 5B.1] & [Mod 5B.2] across 481 support vectors
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int svc_horner_infer_mod(
    const uint8_t histo_u8[CPBW_K]
) {
    uint8_t nz_idx[CPBW_TW];
    uint8_t nz_val[CPBW_TW];
    int nz_cnt = 0;
    int x_norm2 = 0;
    for (int k = 0; k < 50; k++) {
        int v = (int)histo_u8[k];
        if (v != 0) {
            nz_idx[nz_cnt] = (uint8_t)k;
            nz_val[nz_cnt] = (uint8_t)v;
            nz_cnt++;
            x_norm2 += v * v;
        }
    }
    int s0 = SVC_N_SUPPORT[0];
    int s1 = SVC_N_SUPPORT[1];
    int end0 = s0, end1 = s0 + s1;
    float dec01 = SVC_INTERCEPT[0];
    float dec02 = SVC_INTERCEPT[1];
    float dec12 = SVC_INTERCEPT[2];
    for (int s = 0; s < SVC_NUM_SV; s++) {
        // [Mod 5B.1]
        int dist2_i = svc_uint8_sparse_dot(nz_cnt, nz_idx, nz_val, x_norm2, s);
        // [Mod 5B.2]
        svc_horner_vote(s, dist2_i, end0, end1, &dec01, &dec02, &dec12);
    }
    int votes[3] = {0, 0, 0};
    if (dec01 > 0.0f) votes[0]++; else votes[1]++;
    if (dec02 > 0.0f) votes[0]++; else votes[2]++;
    if (dec12 > 0.0f) votes[1]++; else votes[2]++;
    int best_cls = 0;
    if (votes[1] > votes[best_cls]) best_cls = 1;
    if (votes[2] > votes[best_cls]) best_cls = 2;
    return best_cls;
}

// Standalone noinline wrappers for independent unit testing & cycle measurement
__attribute__((noinline))
int ut_mod5a_1_mlp_extract_nz(
    const uint8_t histo_u8[CPBW_K],
    uint8_t nz_idx[CPBW_TW],
    float nz_val[CPBW_TW]
) {
    return mlp_extract_nz(histo_u8, nz_idx, nz_val);
}

__attribute__((noinline))
void ut_mod5a_2_mlp_layer1_tiled(
    int nz_cnt,
    const uint8_t nz_idx[CPBW_TW],
    const float nz_val[CPBW_TW],
    float mlp_ping[100]
) {
    mlp_layer1_tiled(nz_cnt, nz_idx, nz_val, mlp_ping);
}

__attribute__((noinline))
void ut_mod5a_3_mlp_layer2_tiled(
    const float mlp_ping[100],
    int l1_cnt,
    const uint8_t l1_idx[100],
    float mlp_pong[50]
) {
    mlp_layer2_tiled(mlp_ping, l1_cnt, l1_idx, mlp_pong);
}

__attribute__((noinline))
int ut_mod5a_4_mlp_layer3_4_and_compact(
    const float mlp_ping[100],
    uint8_t l1_idx[100],
    int *out_l1_cnt,
    const float mlp_pong[50]
) {
    return mlp_layer3_4_and_compact(mlp_ping, l1_idx, out_l1_cnt, mlp_pong);
}

__attribute__((noinline))
int ut_mod5b_1_svc_uint8_sparse_dot(
    int nz_cnt,
    const uint8_t nz_idx[CPBW_TW],
    const uint8_t nz_val[CPBW_TW],
    int x_norm2,
    int sv_idx
) {
    return svc_uint8_sparse_dot(nz_cnt, nz_idx, nz_val, x_norm2, sv_idx);
}

__attribute__((noinline))
void ut_mod5b_2_svc_horner_vote(
    int sv_idx,
    int dist2_i,
    int end0,
    int end1,
    float *dec01,
    float *dec02,
    float *dec12
) {
    svc_horner_vote(sv_idx, dist2_i, end0, end1, dec01, dec02, dec12);
}

#endif // CPBW_STAGE5_CLS_H
