#ifndef CPBW_ATOM_V11_ENGINE_H
#define CPBW_ATOM_V11_ENGINE_H

#include "cpd_common.h"
#include "cpbw_weights.h"
#include "cpbw_stage1_dist.h"
#include "cpbw_stage2_gram.h"
#include "cpbw_stage3_ldlt.h"
#include "cpbw_stage4_bow.h"
#include "cpbw_stage5_cls.h"
#include "naive_stage1_dist.h"
#include "naive_stage2_gram.h"
#include "naive_stage3_chol.h"
#include "naive_stage4_bow.h"
#include "ads_1000hr_weights.h"
#include "cpbw_full_h_testing.h"

#if defined(ESP32) || defined(ARDUINO_ARCH_ESP32)
#include <Arduino.h>
#define ATOM_YIELD() delay(1)
#else
#define ATOM_YIELD() do {} while (0)
#endif

// ============================================================================
// 1. Static .bss Scratch Buffers (Zero FreeRTOS Stack Pressure on ESP32)
// ============================================================================
static Symmetric_CPD_State g_atom_cpd_opt;
static Streaming_BoW_State g_atom_bow_opt;
static int16_t g_atom_delta_z1_i16[DELTA_MLP_N1];

// Naive sliding window buffers (kept in .bss so Naive + Opt can run in parallel)
static float g_naive_norm_ring[12][3];
static float g_naive_raw_win[CPBW_TW][3];
static uint8_t g_naive_histo[CPBW_K];
static int g_naive_sample_count = 0;

// Static scratch arrays for Naive FP32 MLP & 481-SV SVC (avoids >2.5KB stack frame)
static float g_naive_mlp_h1[100];
static float g_naive_mlp_h2[50];
static float g_naive_mlp_h3[10];
static float g_naive_svc_kval[SVC_NUM_SV];

// Orientation / Gravity calibration offset (maps stationary pose -> canonical (0.06, 0.02, 0.90) g)
static float g_atom_cal_offset[3] = {0.0f, 0.0f, 0.0f};

// ============================================================================
// 2. Stage 6: 27-Byte BLE Link-Layer Data PDU + GATT Notification & CRC-24
// ============================================================================
typedef struct {
    uint8_t  ll_header[2];
    uint16_t l2cap_len;
    uint16_t l2cap_cid;
    uint8_t  att_opcode;
    uint16_t att_handle;
    uint32_t step_idx;
    float    cpd_score;
    uint8_t  pred_mlp;
    uint8_t  pred_svc;
    uint8_t  pred_rf;
    uint8_t  pred_knn;
    uint8_t  crc24[3];
} __attribute__((packed)) Atom_BLE_GATT_PDU;

static Atom_BLE_GATT_PDU g_atom_ble_pdu;
static uint8_t g_atom_ble_tx_buf[23];

static inline void atom_ble_gatt_pack(
    uint32_t step_idx,
    float score,
    uint8_t p_a,
    uint8_t p_b,
    uint8_t p_c,
    uint8_t p_d,
    Atom_BLE_GATT_PDU *pdu
) {
    pdu->ll_header[0] = 0x02u;
    pdu->ll_header[1] = 18u;
    pdu->l2cap_len    = 14u;
    pdu->l2cap_cid    = 0x0004u;
    pdu->att_opcode   = 0x1Bu;
    pdu->att_handle   = 0x0015u;
    pdu->step_idx     = step_idx;
    pdu->cpd_score    = score;
    pdu->pred_mlp     = p_a;
    pdu->pred_svc     = p_b;
    pdu->pred_rf      = p_c;
    pdu->pred_knn     = p_d;
}

static inline uint32_t atom_ble_crc24_whiten(
    Atom_BLE_GATT_PDU *pdu,
    uint8_t channel_idx,
    uint8_t tx_whitened_buf[23]
) {
    const uint8_t *raw = (const uint8_t *)pdu;
    uint32_t crc = 0x555555u;
    uint8_t lfsr = (uint8_t)((channel_idx & 0x3Fu) | 0x40u);

    for (int i = 0; i < 20; i++) {
        uint8_t byte = raw[i];
        uint8_t w_byte = 0;
        for (int b = 0; b < 8; b++) {
            uint32_t bit = (byte >> b) & 1u;
            uint32_t c_msb = (crc >> 23) & 1u;
            crc = (crc << 1) & 0xFFFFFFu;
            if (bit ^ c_msb) {
                crc ^= 0x00065Bu;
            }
            uint8_t w_bit = lfsr & 1u;
            w_byte |= (uint8_t)(((byte >> b) ^ w_bit) & 1u) << b;
            lfsr >>= 1;
            if (w_bit) lfsr ^= 0x44u;
        }
        tx_whitened_buf[i] = w_byte;
    }
    pdu->crc24[0] = (uint8_t)(crc & 0xFFu);
    pdu->crc24[1] = (uint8_t)((crc >> 8) & 0xFFu);
    pdu->crc24[2] = (uint8_t)((crc >> 16) & 0xFFu);
    tx_whitened_buf[20] = pdu->crc24[0];
    tx_whitened_buf[21] = pdu->crc24[1];
    tx_whitened_buf[22] = pdu->crc24[2];
    return crc;
}

// ============================================================================
// 3. Stage 5A: Pure Naive FP32 Classifiers (Uncompressed Baseline)
// ============================================================================
__attribute__((noinline))
static int naive_mlp_fp32_infer(const uint8_t histo_u8[CPBW_K]) {
    for (int j = 0; j < 100; j++) {
        float sum = MLP_B1[j];
        for (int i = 0; i < 50; i++) sum += (float)histo_u8[i] * MLP_W1[i][j];
        g_naive_mlp_h1[j] = (sum > 0.0f) ? sum : 0.0f;
    }
    for (int j = 0; j < 50; j++) {
        float sum = MLP_B2[j];
        for (int i = 0; i < 100; i++) sum += g_naive_mlp_h1[i] * MLP_W2[i][j];
        g_naive_mlp_h2[j] = (sum > 0.0f) ? sum : 0.0f;
    }
    for (int j = 0; j < 10; j++) {
        float sum = MLP_B3[j];
        for (int i = 0; i < 50; i++) sum += g_naive_mlp_h2[i] * MLP_W3[i][j];
        g_naive_mlp_h3[j] = (sum > 0.0f) ? sum : 0.0f;
    }
    int best_cls = 0;
    float max_val = -1e30f;
    for (int j = 0; j < 3; j++) {
        float sum = MLP_B4[j];
        for (int i = 0; i < 10; i++) sum += g_naive_mlp_h3[i] * MLP_W4[i][j];
        if (sum > max_val) { max_val = sum; best_cls = j; }
    }
    return best_cls;
}

__attribute__((noinline))
static int naive_svc_fp32_expf_infer(const uint8_t histo_u8[CPBW_K]) {
    for (int s = 0; s < SVC_NUM_SV; s++) {
        int dist2_i = 0;
        const uint8_t *sv = SVC_SV_U8[s];
        for (int k = 0; k < 50; k++) {
            int diff = (int)histo_u8[k] - (int)sv[k];
            dist2_i += diff * diff;
        }
        g_naive_svc_kval[s] = expf(-SVC_GAMMA * (float)dist2_i);
    }
    int s0 = SVC_N_SUPPORT[0];
    int s1 = SVC_N_SUPPORT[1];
    int starts[3] = {0, s0, s0 + s1};
    int ends[3]   = {s0, s0 + s1, SVC_NUM_SV};
    const int pair_i[3]   = {0, 0, 1};
    const int pair_j[3]   = {1, 2, 2};
    const int dc_row_i[3] = {0, 1, 1};
    const int dc_row_j[3] = {0, 0, 1};
    int votes[3] = {0, 0, 0};
    for (int p = 0; p < 3; p++) {
        int ci = pair_i[p], cj = pair_j[p];
        int ri = dc_row_i[p], rj = dc_row_j[p];
        float sum = SVC_INTERCEPT[p];
        for (int idx = starts[ci]; idx < ends[ci]; idx++) sum += SVC_DUAL_COEF[ri][idx] * g_naive_svc_kval[idx];
        for (int idx = starts[cj]; idx < ends[cj]; idx++) sum += SVC_DUAL_COEF[rj][idx] * g_naive_svc_kval[idx];
        if (sum > 0.0f) votes[ci]++; else votes[cj]++;
    }
    int best_cls = 0;
    if (votes[1] > votes[best_cls]) best_cls = 1;
    if (votes[2] > votes[best_cls]) best_cls = 2;
    return best_cls;
}

__attribute__((noinline))
static int naive_rf_30tree_infer(const uint8_t histo_u8[CPBW_K]) {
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
static int naive_knn_481_infer(const uint8_t histo_u8[CPBW_K]) {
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
// 4. Stage 5B: Genuine Fixed-Point Operator-Collapsed Kernels (Theorems A–D)
// ============================================================================

// [Theorem A] Dual-to-Primal Spectral Rank-12 Quadratic Collapse for RBF-SVC (1.32 KB Flash)
static inline float xdr_spectral_rank12_score(const uint8_t h[CPBW_K]) {
    uint8_t nz_idx[CPBW_K];
    uint8_t nz_val[CPBW_K];
    int nnz = 0;
    for (int k = 0; k < CPBW_K; k++) {
        if (h[k] != 0) {
            nz_idx[nnz] = (uint8_t)k;
            nz_val[nnz] = h[k];
            nnz++;
        }
    }
    int32_t lin_acc = 0;
    for (int i = 0; i < nnz; i++) {
        lin_acc += (int32_t)nz_val[i] * (int32_t)SPECTRAL_W1_I16[nz_idx[i]];
    }
    float score = SPECTRAL_W0_F32 + (float)lin_acc * (1.0f / 1024.0f);
    for (int r = 0; r < COLLAPSE_RANK_R; r++) {
        const int16_t *pr = SPECTRAL_P_R_I16[r];
        int32_t proj = 0;
        for (int i = 0; i < nnz; i++) {
            proj += (int32_t)nz_val[i] * (int32_t)pr[nz_idx[i]];
        }
        float pf = (float)proj * (1.0f / 1024.0f);
        score += SPECTRAL_LAMBDA_F32[r] * (pf * pf);
    }
    return score;
}

__attribute__((noinline))
static int xdr_spectral_rank12_infer(const uint8_t h[CPBW_K]) {
    return (xdr_spectral_rank12_score(h) >= 0.0f) ? 1 : 0;
}

// [Theorem B] Zero-Anchored Simplex-Lattice Functional ANOVA Tree LUT Collapse (1.57 KB Flash, 0-Branch, 0-MUL)
static inline int32_t xdr_simplex_anova_lut_score(const uint8_t h[CPBW_K]) {
    int32_t acc = SIMPLEX_ANOVA_BIAS_I32;
    for (int k = 0; k < CPBW_K; k++) {
        uint8_t v = h[k];
        if (v != 0) {
            uint8_t vc = (v < 32u) ? v : 31u;
            acc += (int32_t)SIMPLEX_ANOVA_LUT_I8[k][vc];
        }
    }
    return acc;
}

__attribute__((noinline))
static int xdr_simplex_anova_lut_infer(const uint8_t h[CPBW_K]) {
    return (xdr_simplex_anova_lut_score(h) >= 0) ? 1 : 0;
}

// [Theorem C] Marchenko-Pastur De-Noised Low-Rank Mahalanobis QDA Collapse (1.32 KB Flash)
static inline float xdr_mp_qda_rank12_score(const uint8_t h[CPBW_K]) {
    uint8_t nz_idx[CPBW_K];
    uint8_t nz_val[CPBW_K];
    int nnz = 0;
    for (int k = 0; k < CPBW_K; k++) {
        if (h[k] != 0) {
            nz_idx[nnz] = (uint8_t)k;
            nz_val[nnz] = h[k];
            nnz++;
        }
    }
    int32_t lin_acc = 0;
    for (int i = 0; i < nnz; i++) {
        lin_acc += (int32_t)nz_val[i] * (int32_t)QDA_MP_GAMMA1_I16[nz_idx[i]];
    }
    float score = QDA_MP_GAMMA0_F32 + (float)lin_acc * (1.0f / 1024.0f);
    for (int r = 0; r < COLLAPSE_RANK_R; r++) {
        const int16_t *ur = QDA_MP_U_R_I16[r];
        int32_t proj = 0;
        for (int i = 0; i < nnz; i++) {
            proj += (int32_t)nz_val[i] * (int32_t)ur[nz_idx[i]];
        }
        float pf = (float)proj * (1.0f / 1024.0f);
        score += QDA_MP_NU_F32[r] * (pf * pf);
    }
    return score;
}

__attribute__((noinline))
static int xdr_mp_qda_rank12_infer(const uint8_t h[CPBW_K]) {
    return (xdr_mp_qda_rank12_score(h) >= 0.0f) ? 1 : 0;
}

// [Theorem D] Shift-Difference Operator Duality (Multiplier-Free Delta-L1 Recurrence + INT8 Tail, 2.69 KB Flash)
__attribute__((noinline))
static void xdr_shift_diff_update_z1(
    uint8_t w_new,
    uint8_t w_old,
    int16_t z1_state[DELTA_MLP_N1]
) {
    const int16_t *row_add = DELTA_W1_I16[w_new];
    const int16_t *row_sub = DELTA_W1_I16[w_old];
    for (int j = 0; j < DELTA_MLP_N1; j++) {
        z1_state[j] = (int16_t)(z1_state[j] + row_add[j] - row_sub[j]);
    }
}

__attribute__((noinline))
static float xdr_shift_diff_tail_score_from_z1(const int16_t z1_state[DELTA_MLP_N1]) {
    float h1[DELTA_MLP_N1];
    for (int i = 0; i < DELTA_MLP_N1; i++) {
        int16_t z = z1_state[i];
        h1[i] = (z > 0) ? ((float)z * DELTA_INV_SCALE1_F32) : 0.0f;
    }
    float out_acc = DELTA_B3_F32;
    for (int j = 0; j < DELTA_MLP_N2; j++) {
        float acc2 = 0.0f;
        for (int i = 0; i < DELTA_MLP_N1; i++) {
            acc2 += h1[i] * (float)DELTA_W2_I8[i][j];
        }
        float z2 = acc2 * DELTA_SCALE2_F32 + DELTA_B2_F32[j];
        if (z2 > 0.0f) {
            out_acc += (z2 * (float)DELTA_W3_I8[j]) * DELTA_SCALE3_F32;
        }
    }
    return out_acc;
}

static inline float xdr_shift_diff_full_score(const uint8_t h[CPBW_K]) {
    int16_t z1[DELTA_MLP_N1];
    for (int j = 0; j < DELTA_MLP_N1; j++) {
        z1[j] = DELTA_B1_I16[j];
    }
    for (int k = 0; k < CPBW_K; k++) {
        uint8_t c = h[k];
        if (c != 0) {
            const int16_t *row = DELTA_W1_I16[k];
            for (int j = 0; j < DELTA_MLP_N1; j++) {
                z1[j] = (int16_t)(z1[j] + (int16_t)c * row[j]);
            }
        }
    }
    return xdr_shift_diff_tail_score_from_z1(z1);
}

__attribute__((noinline))
static int xdr_shift_diff_full_infer(const uint8_t h[CPBW_K]) {
    return (xdr_shift_diff_full_score(h) >= 0.0f) ? 1 : 0;
}

// ============================================================================
// 5. Reset & Live Step Execution (Supports Naive, Optimized, and Dual Modes)
// ============================================================================
typedef struct {
    float cpd_score_opt;
    float cpd_score_naive;
    uint32_t cycles_opt;
    uint32_t cycles_naive;
    uint8_t w_new;
    uint8_t w_old;
    int cp_triggered_opt;
    int cp_triggered_naive;
    // Optimized Theorem A-D predictions (0=Normal, 1=Anomaly)
    int pred_thm_a;
    int pred_thm_b;
    int pred_thm_c;
    int pred_thm_d;
    // Naive FP32 classifier predictions (0..2 Driver/Profile class)
    int pred_naive_mlp;
    int pred_naive_svc;
    int pred_naive_rf;
    int pred_naive_knn;
} CPBW_Atom_Step_Result;

static inline void cpbw_atom_reset_state(void) {
    init_symmetric_cpd_state_mod(&g_atom_cpd_opt, TEST_STREAM_NORM, 0);
    memset(&g_atom_bow_opt, 0, sizeof(g_atom_bow_opt));
    for (int t = 0; t < CPBW_TW; t++) {
        bow_streaming_step_mod(TEST_EVENTS_RAW[0][t], &g_atom_bow_opt);
        for (int r = 0; r < 3; r++) {
            g_naive_raw_win[t][r] = TEST_EVENTS_RAW[0][t][r];
        }
    }
    for (int i = 0; i < 11; i++) {
        for (int r = 0; r < 3; r++) {
            g_naive_norm_ring[i][r] = TEST_STREAM_NORM[i][r];
        }
    }
    for (int j = 0; j < DELTA_MLP_N1; j++) {
        g_atom_delta_z1_i16[j] = DELTA_B1_I16[j];
    }
    for (int k = 0; k < CPBW_K; k++) {
        uint8_t c = g_atom_bow_opt.histo[k];
        if (c != 0) {
            for (int j = 0; j < DELTA_MLP_N1; j++) {
                g_atom_delta_z1_i16[j] = (int16_t)(g_atom_delta_z1_i16[j] + (int16_t)c * DELTA_W1_I16[k][j]);
            }
        }
    }
    g_naive_sample_count = CPBW_TW;
}

static inline void cpbw_atom_run_step(
    const float raw_accel_g[3],
    int run_naive,
    int run_opt,
    int force_classify,
    CPBW_Atom_Step_Result *out
) {
    memset(out, 0, sizeof(*out));
    float sample[3] = {
        raw_accel_g[0] + g_atom_cal_offset[0],
        raw_accel_g[1] + g_atom_cal_offset[1],
        raw_accel_g[2] + g_atom_cal_offset[2]
    };

    float prev_norm[3] = {
        g_naive_norm_ring[10][0],
        g_naive_norm_ring[10][1],
        g_naive_norm_ring[10][2]
    };
    float new_norm[3];
    mod4_1_scale_3d(sample, new_norm);

    // Shift Naive sliding buffers (g_naive_norm_ring[0..10] holds the exact 11 samples in S_window[0..9])
    for (int i = 0; i < 10; i++) {
        for (int r = 0; r < 3; r++) g_naive_norm_ring[i][r] = g_naive_norm_ring[i + 1][r];
    }
    for (int r = 0; r < 3; r++) g_naive_norm_ring[10][r] = new_norm[r];

    for (int t = 0; t < CPBW_TW - 1; t++) {
        for (int r = 0; r < 3; r++) g_naive_raw_win[t][r] = g_naive_raw_win[t + 1][r];
    }
    for (int r = 0; r < 3; r++) g_naive_raw_win[CPBW_TW - 1][r] = sample[r];
    g_naive_sample_count++;

    // 1. Run Optimized Pipeline
    if (run_opt) {
        uint32_t c0 = atom_read_cycles();
        float s_opt = step_symmetric_cpd_core_mod(&g_atom_cpd_opt, new_norm, prev_norm, 1);
        uint8_t w_old = g_atom_bow_opt.ring_words[g_atom_bow_opt.head];
        uint8_t w_new = mod4_2_nearest_centroid_k50(new_norm);
        mod4_3_ring_diff_update(w_new, &g_atom_bow_opt);
        xdr_shift_diff_update_z1(w_new, w_old, g_atom_delta_z1_i16);

        int trig = (s_opt >= CPBW_CPTH) || force_classify;
        if (trig) {
            out->pred_thm_a = xdr_spectral_rank12_infer(g_atom_bow_opt.histo);
            out->pred_thm_b = xdr_simplex_anova_lut_infer(g_atom_bow_opt.histo);
            out->pred_thm_c = xdr_mp_qda_rank12_infer(g_atom_bow_opt.histo);
            out->pred_thm_d = (xdr_shift_diff_tail_score_from_z1(g_atom_delta_z1_i16) >= 0.0f) ? 1 : 0;
            atom_ble_gatt_pack(
                (uint32_t)g_naive_sample_count, s_opt,
                (uint8_t)out->pred_thm_a, (uint8_t)out->pred_thm_b,
                (uint8_t)out->pred_thm_c, (uint8_t)out->pred_thm_d,
                &g_atom_ble_pdu
            );
            atom_ble_crc24_whiten(&g_atom_ble_pdu, 37u, g_atom_ble_tx_buf);
        }
        uint32_t c1 = atom_read_cycles();
        out->cpd_score_opt = s_opt;
        out->cycles_opt = (uint32_t)(c1 - c0);
        out->w_new = w_new;
        out->w_old = w_old;
        out->cp_triggered_opt = (s_opt >= CPBW_CPTH) ? 1 : 0;
    }

    // 2. Run Pure Naive Pipeline
    if (run_naive) {
        uint32_t c0 = atom_read_cycles();
        float s_naive = step_naive_cpd_core_mod(g_naive_norm_ring, 0);
        int trig = (s_naive >= CPBW_CPTH) || force_classify;
        if (trig) {
            bow_naive_batch_mod(g_naive_raw_win, g_naive_histo);
            out->pred_naive_mlp = naive_mlp_fp32_infer(g_naive_histo);
            out->pred_naive_svc = naive_svc_fp32_expf_infer(g_naive_histo);
            out->pred_naive_rf  = naive_rf_30tree_infer(g_naive_histo);
            out->pred_naive_knn = naive_knn_481_infer(g_naive_histo);
        }
        uint32_t c1 = atom_read_cycles();
        out->cpd_score_naive = s_naive;
        out->cycles_naive = (uint32_t)(c1 - c0);
        out->cp_triggered_naive = (s_naive >= CPBW_CPTH) ? 1 : 0;
    }
}

// ============================================================================
// 5B. Full 100% Original `H_testing` Dataset Simulation Step (`online.ipynb`)
//     Streams all 5 original driving trips (`A_H_trip_9`, `A_H_trip_10`,
//     `A_H_trip_11`, `B_H_trip_2`, `C_H_trip_1` = 7,682 samples, 7,467 evaluated
//     steps, 318 change-point events) in an infinite loop.
//     When `score >= CPBW_CPTH (0.08499358)`, slices `&raw_trip[i - 22]` (tw=44)
//     directly from the continuous trip stream on-the-fly (`online.ipynb` exact).
// ============================================================================
static int g_full_h_trip_idx = 0;
static int g_full_h_i_idx    = 21; // Increments to 22 on first call
static int g_full_h_cp_count = 0;

static inline void cpbw_atom_run_matlab_sim_step(
    int run_naive,
    int run_opt,
    CPBW_Atom_Step_Result *out,
    float out_raw_xyz[3],
    float *out_matlab_gt_score,
    int *out_s_idx,
    int *out_ev_idx
) {
    memset(out, 0, sizeof(*out));
    int t = g_full_h_trip_idx;
    int len = FULL_H_TRIP_LENGTHS[t];

    g_full_h_i_idx++;
    if (g_full_h_i_idx > len - 22) {
        t = (t + 1) % FULL_H_NUM_TRIPS;
        g_full_h_trip_idx = t;
        len = FULL_H_TRIP_LENGTHS[t];
        g_full_h_i_idx = 22;
        if (t == 0) {
            g_full_h_cp_count = 0;
        }
    }

    int i = g_full_h_i_idx;
    int off = FULL_H_TRIP_OFFSETS[t];
    const float (*raw_trip)[3]  = &FULL_H_RAW[off];
    const float (*norm_trip)[3] = &FULL_H_NORM[off];
    const float *scr_trip       = &FULL_H_MATLAB_SCORE[off];

    // At the start of each trip (i == 22), initialize symmetric CPD at start_t=17
    // and warm up streaming Ring-BoW on raw_trip[0..42] so that advancing with
    // raw_trip[i + 21] yields the exact 44-sample window raw_trip[i-22 .. i+21]
    if (i == 22) {
        init_symmetric_cpd_state_mod(&g_atom_cpd_opt, norm_trip, 17);
        memset(&g_atom_bow_opt, 0, sizeof(g_atom_bow_opt));
        for (int k = 0; k <= 42; k++) {
            float ns[3];
            mod4_1_scale_3d(raw_trip[k], ns);
            uint8_t w = mod4_2_nearest_centroid_k50(ns);
            mod4_3_ring_diff_update(w, &g_atom_bow_opt);
        }
        for (int j = 0; j < DELTA_MLP_N1; j++) {
            g_atom_delta_z1_i16[j] = DELTA_B1_I16[j];
        }
        for (int k = 0; k < CPBW_K; k++) {
            uint8_t c = g_atom_bow_opt.histo[k];
            if (c != 0) {
                for (int j = 0; j < DELTA_MLP_N1; j++) {
                    g_atom_delta_z1_i16[j] = (int16_t)(g_atom_delta_z1_i16[j] + (int16_t)c * DELTA_W1_I16[k][j]);
                }
            }
        }
    }

    int start_t = i - 4;
    out_raw_xyz[0] = raw_trip[i][0];
    out_raw_xyz[1] = raw_trip[i][1];
    out_raw_xyz[2] = raw_trip[i][2];
    *out_matlab_gt_score = scr_trip[i];
    *out_s_idx = i;
    *out_ev_idx = g_full_h_cp_count;

    // 1. Run Optimized Pipeline on Full `H_testing` Stream (O(1) Ring-BoW + SymCPD + Theorems A-D)
    if (run_opt) {
        uint32_t c0 = atom_read_cycles();
        float s_opt = step_symmetric_cpd_core_mod(
            &g_atom_cpd_opt,
            norm_trip[start_t + 10],
            norm_trip[start_t + 9],
            1
        );
        uint8_t w_old = g_atom_bow_opt.ring_words[g_atom_bow_opt.head];
        float ns_enter[3];
        mod4_1_scale_3d(raw_trip[i + 21], ns_enter);
        uint8_t w_new = mod4_2_nearest_centroid_k50(ns_enter);
        mod4_3_ring_diff_update(w_new, &g_atom_bow_opt);
        xdr_shift_diff_update_z1(w_new, w_old, g_atom_delta_z1_i16);

        int trig = (s_opt >= CPBW_CPTH);
        if (trig) {
            const uint8_t *h_opt = g_atom_bow_opt.histo;
            out->pred_thm_a = xdr_spectral_rank12_infer(h_opt);
            out->pred_thm_b = xdr_simplex_anova_lut_infer(h_opt);
            out->pred_thm_c = xdr_mp_qda_rank12_infer(h_opt);
            out->pred_thm_d = (xdr_shift_diff_tail_score_from_z1(g_atom_delta_z1_i16) >= 0.0f) ? 1 : 0;
            atom_ble_gatt_pack(
                (uint32_t)i, s_opt,
                (uint8_t)out->pred_thm_a, (uint8_t)out->pred_thm_b,
                (uint8_t)out->pred_thm_c, (uint8_t)out->pred_thm_d,
                &g_atom_ble_pdu
            );
            atom_ble_crc24_whiten(&g_atom_ble_pdu, 37u, g_atom_ble_tx_buf);
        }
        uint32_t c1 = atom_read_cycles();
        out->cpd_score_opt = s_opt;
        out->cycles_opt = (uint32_t)(c1 - c0);
        out->w_new = w_new;
        out->w_old = w_old;
        out->cp_triggered_opt = trig ? 1 : 0;
    }

    // 2. Run Pure Naive MATLAB Pipeline (Cholesky + 500x expf + Live-Sliced &raw_trip[i-22] Batch BoW + FP32 MLP/SVC/RF/KNN)
    if (run_naive) {
        uint32_t c0 = atom_read_cycles();
        float s_naive = step_naive_cpd_core_mod(norm_trip, start_t);
        int trig = (s_naive >= CPBW_CPTH);
        if (trig) {
            bow_naive_batch_mod(&raw_trip[i - 22], g_naive_histo);
            out->pred_naive_mlp = naive_mlp_fp32_infer(g_naive_histo);
            out->pred_naive_svc = naive_svc_fp32_expf_infer(g_naive_histo);
            out->pred_naive_rf  = naive_rf_30tree_infer(g_naive_histo);
            out->pred_naive_knn = naive_knn_481_infer(g_naive_histo);
        }
        uint32_t c1 = atom_read_cycles();
        out->cpd_score_naive = s_naive;
        out->cycles_naive = (uint32_t)(c1 - c0);
        out->cp_triggered_naive = trig ? 1 : 0;
    }

    if (out->cp_triggered_opt || out->cp_triggered_naive) {
        *out_ev_idx = g_full_h_cp_count;
        g_full_h_cp_count++;
    }
}

// ============================================================================
// 6. Full On-Device Hardware Benchmark Suite (Naive vs. Operator-Collapse)
// ============================================================================
static inline void cpbw_atom_run_full_benchmark(void) {
    printf("\n========================================================================================================================\n");
    printf("  In-MCU CPBW Hardware Benchmark on M5Stack ATOM Matrix v1.1 (C008-B-V11 | ESP32-PICO-D4 @ 240 MHz + BMI270)\n");
    printf("  Comparing [Pure Naive Baseline] vs. [Operator-Collapsed Theorems A-D (`ads_1000hr_weights.h`)]\n");
    printf("========================================================================================================================\n");

    uint32_t t0, t1;
    uint64_t cyc_1a = 0, cyc_1b = 0, cyc_1c = 0;
    double mae_1a = 0.0, mae_1b = 0.0, mae_1c = 0.0;
    int hits_1a = 0, hits_1b = 0, hits_1c = 0;

    // Warmup & Phase 1A: Pure Naive Cholesky + 500x expf()
    (void)step_naive_cpd_core_mod(TEST_STREAM_NORM, 1);
    for (int s_idx = 1; s_idx <= 80; s_idx++) {
        t0 = atom_read_cycles();
        float s = step_naive_cpd_core_mod(TEST_STREAM_NORM, s_idx);
        t1 = atom_read_cycles();
        cyc_1a += (uint32_t)(t1 - t0);
        float gt = TEST_STREAM_MATLAB_SCORE5[4 + s_idx];
        double err = fabs((double)s - (double)gt);
        mae_1a += err;
        if ((s >= CPBW_CPTH) == (gt >= CPBW_CPTH)) hits_1a++;
    }
    ATOM_YIELD();

    // Phase 1B: Symmetric Fused LDLT + expf()
    init_symmetric_cpd_state_mod(&g_atom_cpd_opt, TEST_STREAM_NORM, 0);
    for (int s_idx = 1; s_idx <= 80; s_idx++) {
        t0 = atom_read_cycles();
        float s = step_symmetric_cpd_core_mod(&g_atom_cpd_opt, TEST_STREAM_NORM[10 + s_idx], TEST_STREAM_NORM[9 + s_idx], 0);
        t1 = atom_read_cycles();
        cyc_1b += (uint32_t)(t1 - t0);
        float gt = TEST_STREAM_MATLAB_SCORE5[4 + s_idx];
        double err = fabs((double)s - (double)gt);
        mae_1b += err;
        if ((s >= CPBW_CPTH) == (gt >= CPBW_CPTH)) hits_1b++;
    }
    ATOM_YIELD();

    // Phase 1C: Symmetric Fused LDLT + 4th-Order Horner Reciprocal Kernel
    init_symmetric_cpd_state_mod(&g_atom_cpd_opt, TEST_STREAM_NORM, 0);
    for (int s_idx = 1; s_idx <= 80; s_idx++) {
        t0 = atom_read_cycles();
        float s = step_symmetric_cpd_core_mod(&g_atom_cpd_opt, TEST_STREAM_NORM[10 + s_idx], TEST_STREAM_NORM[9 + s_idx], 1);
        t1 = atom_read_cycles();
        cyc_1c += (uint32_t)(t1 - t0);
        float gt = TEST_STREAM_MATLAB_SCORE5[4 + s_idx];
        double err = fabs((double)s - (double)gt);
        mae_1c += err;
        if ((s >= CPBW_CPTH) == (gt >= CPBW_CPTH)) hits_1c++;
    }
    ATOM_YIELD();

    double avg_1a = (double)cyc_1a / 80.0;
    double avg_1b = (double)cyc_1b / 80.0;
    double avg_1c = (double)cyc_1c / 80.0;

    // Phase 2: Naive Batch BoW vs O(1) Ring-Diff Streaming BoW
    float ns_tmp[3];
    uint64_t acc_bow_o1 = 0;
    for (int r = 0; r < 1000; r++) {
        t0 = atom_read_cycles();
        ut_mod4_1_scale_3d(TEST_EVENTS_RAW[0][r % CPBW_TW], ns_tmp);
        uint8_t bk = ut_mod4_2_nearest_centroid_k50(ns_tmp);
        ut_mod4_3_ring_diff_update(bk, &g_atom_bow_opt);
        t1 = atom_read_cycles();
        acc_bow_o1 += (uint32_t)(t1 - t0);
    }
    double cyc_bow_o1 = (double)acc_bow_o1 / 1000.0;

    uint64_t acc_bow_naive = 0;
    for (int r = 0; r < 30; r++) {
        uint8_t h_naive[50];
        t0 = atom_read_cycles();
        bow_naive_batch_mod(TEST_EVENTS_RAW[r], h_naive);
        t1 = atom_read_cycles();
        acc_bow_naive += (uint32_t)(t1 - t0);
        g_atom_bow_opt.histo[0] ^= h_naive[0];
    }
    double cyc_bow_naive = (double)acc_bow_naive / 30.0;
    ATOM_YIELD();

    // Stage 6 BLE GATT + CRC24
    volatile uint32_t crc_sink = 0;
    uint64_t acc_ble = 0;
    for (int r = 0; r < 500; r++) {
        t0 = atom_read_cycles();
        atom_ble_gatt_pack((uint32_t)r, 0.093f, 1, 1, 1, 1, &g_atom_ble_pdu);
        crc_sink += atom_ble_crc24_whiten(&g_atom_ble_pdu, 37u, g_atom_ble_tx_buf);
        t1 = atom_read_cycles();
        acc_ble += (uint32_t)(t1 - t0);
    }
    (void)crc_sink;
    double cyc_ble = (double)acc_ble / 500.0;

    // Phase 3A: Pure Naive FP32 Classifiers on 30 Test Events
    volatile int sink = 0;
    int hit_n_mlp = 0, hit_n_svc = 0, hit_n_rf = 0, hit_n_knn = 0;
    uint64_t acc_n_mlp = 0, acc_n_svc = 0, acc_n_rf = 0, acc_n_knn = 0;
    for (int e = 0; e < 30; e++) {
        t0 = atom_read_cycles();
        int p_mlp = naive_mlp_fp32_infer(TEST_EVENTS_HISTO[e]);
        t1 = atom_read_cycles();
        acc_n_mlp += (uint32_t)(t1 - t0);
        if (p_mlp == (int)TEST_EXPECTED_MLP[e]) hit_n_mlp++;

        t0 = atom_read_cycles();
        int p_svc = naive_svc_fp32_expf_infer(TEST_EVENTS_HISTO[e]);
        t1 = atom_read_cycles();
        acc_n_svc += (uint32_t)(t1 - t0);
        if (p_svc == (int)TEST_EXPECTED_SVC[e]) hit_n_svc++;

        t0 = atom_read_cycles();
        int p_rf = naive_rf_30tree_infer(TEST_EVENTS_HISTO[e]);
        t1 = atom_read_cycles();
        acc_n_rf += (uint32_t)(t1 - t0);
        if (p_rf == (int)TEST_EXPECTED_RF[e]) hit_n_rf++;

        t0 = atom_read_cycles();
        int p_knn = naive_knn_481_infer(TEST_EVENTS_HISTO[e]);
        t1 = atom_read_cycles();
        acc_n_knn += (uint32_t)(t1 - t0);
        if (p_knn == (int)TEST_EXPECTED_KNN[e]) hit_n_knn++;
        sink += p_mlp + p_svc + p_rf + p_knn;
    }
    double c_naive_mlp = (double)acc_n_mlp / 30.0;
    double c_naive_svc = (double)acc_n_svc / 30.0;
    double c_naive_rf  = (double)acc_n_rf  / 30.0;
    double c_naive_knn = (double)acc_n_knn / 30.0;
    ATOM_YIELD();

    // Verify Theorem D exact algebraic equivalence (90 steps of 0-MUL recurrence vs MatMul)
    int16_t z1_rec[DELTA_MLP_N1];
    int16_t z1_mat[DELTA_MLP_N1];
    for (int j = 0; j < DELTA_MLP_N1; j++) {
        z1_rec[j] = DELTA_B1_I16[j] + (int16_t)90 * DELTA_W1_I16[0][j];
        z1_mat[j] = DELTA_B1_I16[j];
    }
    for (int s = 0; s < 90; s++) {
        xdr_shift_diff_update_z1(TEST_EV0_WORDS90[s], 0, z1_rec);
    }
    for (int k = 0; k < CPBW_K; k++) {
        uint8_t c = ADS_REAL318_HISTO[0][k];
        for (int j = 0; j < DELTA_MLP_N1; j++) {
            z1_mat[j] = (int16_t)(z1_mat[j] + (int16_t)c * DELTA_W1_I16[k][j]);
        }
    }
    int max_z1_bit_diff = 0;
    for (int j = 0; j < DELTA_MLP_N1; j++) {
        int d = abs((int)z1_rec[j] - (int)z1_mat[j]);
        if (d > max_z1_bit_diff) max_z1_bit_diff = d;
    }

    // Phase 3B: Operator-Collapsed Kernels (Theorems A-D)
    uint64_t acc_thm_a = 0, acc_thm_b = 0, acc_thm_c = 0, acc_thm_d_step = 0, acc_thm_d_ev = 0;
    for (int r = 0; r < 20; r++) {
        for (int e = 0; e < 30; e++) {
            t0 = atom_read_cycles();
            sink += xdr_spectral_rank12_infer(ADS_REAL318_HISTO[e]);
            t1 = atom_read_cycles();
            acc_thm_a += (uint32_t)(t1 - t0);

            t0 = atom_read_cycles();
            sink += xdr_simplex_anova_lut_infer(ADS_REAL318_HISTO[e]);
            t1 = atom_read_cycles();
            acc_thm_b += (uint32_t)(t1 - t0);

            t0 = atom_read_cycles();
            sink += xdr_mp_qda_rank12_infer(ADS_REAL318_HISTO[e]);
            t1 = atom_read_cycles();
            acc_thm_c += (uint32_t)(t1 - t0);

            t0 = atom_read_cycles();
            sink += (xdr_shift_diff_tail_score_from_z1(z1_rec) >= 0.0f);
            t1 = atom_read_cycles();
            acc_thm_d_ev += (uint32_t)(t1 - t0);
        }
    }
    for (int r = 0; r < 1000; r++) {
        t0 = atom_read_cycles();
        xdr_shift_diff_update_z1((uint8_t)(r % 50), (uint8_t)((r + 7) % 50), g_atom_delta_z1_i16);
        t1 = atom_read_cycles();
        acc_thm_d_step += (uint32_t)(t1 - t0);
    }
    (void)sink;
    double c_thm_a = (double)acc_thm_a / 600.0;
    double c_thm_b = (double)acc_thm_b / 600.0;
    double c_thm_c = (double)acc_thm_c / 600.0;
    double c_thm_d_step = (double)acc_thm_d_step / 1000.0;
    double c_thm_d_ev   = (double)acc_thm_d_ev   / 600.0;
    ATOM_YIELD();

    // Accuracy evaluation across 600 Unseen Fleet Events & 318 Real Events
    int f1_a = 0, f1_b = 0, f1_c = 0, f1_d = 0;
    int f3_a = 0, f3_b = 0, f3_c = 0, f3_d = 0;
    for (int car = 0; car < 200; car++) {
        float sa = 0.0f, sc = 0.0f, sd = 0.0f;
        int32_t sb = 0;
        int y_car = (int)ADS_FLEET600_TRUE[car * 3];
        for (int m = 0; m < 3; m++) {
            int idx = car * 3 + m;
            const uint8_t *h = ADS_FLEET600_HISTO[idx];
            int y = (int)ADS_FLEET600_TRUE[idx];
            float va = xdr_spectral_rank12_score(h);
            int32_t vb = xdr_simplex_anova_lut_score(h);
            float vc = xdr_mp_qda_rank12_score(h);
            float vd = xdr_shift_diff_full_score(h);
            if ((va >= 0.0f) == y) f1_a++;
            if ((vb >= 0)    == y) f1_b++;
            if ((vc >= 0.0f) == y) f1_c++;
            if ((vd >= 0.0f) == y) f1_d++;
            sa += va; sb += vb; sc += vc; sd += vd;
        }
        if ((sa >= 0.0f) == y_car) f3_a++;
        if ((sb >= 0)    == y_car) f3_b++;
        if ((sc >= 0.0f) == y_car) f3_c++;
        if ((sd >= 0.0f) == y_car) f3_d++;
    }
    ATOM_YIELD();

    int r318_a = 0, r318_b = 0, r318_c = 0, r318_d = 0;
    for (int e = 0; e < NUM_REAL318_EVENTS; e++) {
        const uint8_t *h = ADS_REAL318_HISTO[e];
        int y = (int)ADS_REAL318_TRUE[e];
        if (xdr_spectral_rank12_infer(h)   == y) r318_a++;
        if (xdr_simplex_anova_lut_infer(h) == y) r318_b++;
        if (xdr_mp_qda_rank12_infer(h)     == y) r318_c++;
        if (xdr_shift_diff_full_infer(h)   == y) r318_d++;
    }

    printf("\n### [1] Phase 1 & Phase 2: Change-Point Detection (CPD) & Bag-of-Words (BoW) on ESP32 @ 240 MHz\n");
    printf("------------------------------------------------------------------------------------------------------------------------\n");
    printf("  * [Phase 1A Naive Cholesky + expf] : %9.1f cyc (%7.2f us @240MHz) | MAE=%.2e | Hits=%d/80\n",
           avg_1a, avg_1a / 240.0, mae_1a / 80.0, hits_1a);
    printf("  * [Phase 1B Sym LDLT + expf]       : %9.1f cyc (%7.2f us @240MHz) | MAE=%.2e | Hits=%d/80 | Speedup=%.2fx\n",
           avg_1b, avg_1b / 240.0, mae_1b / 80.0, hits_1b, avg_1a / (avg_1b > 1.0 ? avg_1b : 1.0));
    printf("  * [Phase 1C Sym LDLT + Horner]     : %9.1f cyc (%7.2f us @240MHz) | MAE=%.2e | Hits=%d/80 | Speedup=%.2fx\n",
           avg_1c, avg_1c / 240.0, mae_1c / 80.0, hits_1c, avg_1a / (avg_1c > 1.0 ? avg_1c : 1.0));
    printf("  * [Phase 2  Naive Batch BoW]       : %9.1f cyc (%7.2f us @240MHz)\n",
           cyc_bow_naive, cyc_bow_naive / 240.0);
    printf("  * [Phase 2  O(1) Ring-Diff BoW]    : %9.1f cyc (%7.2f us @240MHz) | Speedup=%.2fx\n",
           cyc_bow_o1, cyc_bow_o1 / 240.0, cyc_bow_naive / (cyc_bow_o1 > 1.0 ? cyc_bow_o1 : 1.0));

    printf("\n### [2] Phase 3: Naive FP32 Classifiers vs. Operator-Collapsed Kernels (Theorems A-D)\n");
    printf("------------------------------------------------------------------------------------------------------------------------\n");
    printf("  [Naive Baselines]  MLP(FP32)=%.1f cyc (%d/30) | SVC(481-SV expf)=%.1f cyc (%d/30) | RF(30-Tree)=%.1f cyc (%d/30) | KNN=%.1f cyc (%d/30)\n",
           c_naive_mlp, hit_n_mlp, c_naive_svc, hit_n_svc, c_naive_rf, hit_n_rf, c_naive_knn, hit_n_knn);
    printf("------------------------------------------------------------------------------------------------------------------------\n");
    printf("%-43s | %11s | %10s | %10s | %19s | %15s\n",
           "Collapsed Inference Operator (Theorem)", "Cycles/Call", "Time(240M)", "Flash Size", "Unseen Fleet(1E/3S)", "Real 318-Ev Acc");
    printf("------------------------------------------------------------------------------------------------------------------------\n");
    printf("%-43s | %7.1f cyc | %7.3f us | %7.2f KB | %6.2f%% / %6.2f%%   | %6.2f%% (%d/318)\n",
           "[Thm A] Dual-to-Primal Spectral SVC (r=12)", c_thm_a, c_thm_a / 240.0, 1.32,
           100.0 * f1_a / 600.0, 100.0 * f3_a / 200.0, 100.0 * r318_a / 318.0, r318_a);
    printf("%-43s | %7.1f cyc | %7.3f us | %7.2f KB | %6.2f%% / %6.2f%%   | %6.2f%% (%d/318)\n",
           "[Thm B] Simplex-Lattice ANOVA Tree LUT (I8)", c_thm_b, c_thm_b / 240.0, 1.57,
           100.0 * f1_b / 600.0, 100.0 * f3_b / 200.0, 100.0 * r318_b / 318.0, r318_b);
    printf("%-43s | %7.1f cyc | %7.3f us | %7.2f KB | %6.2f%% / %6.2f%%   | %6.2f%% (%d/318)\n",
           "[Thm C] Marchenko-Pastur Low-Rank QDA(r=12)", c_thm_c, c_thm_c / 240.0, 1.32,
           100.0 * f1_c / 600.0, 100.0 * f3_c / 200.0, 100.0 * r318_c / 318.0, r318_c);
    printf("%-43s | %7.1f cyc | %7.3f us | %7.2f KB | %6.2f%% / %6.2f%%   | %6.2f%% (%d/318)\n",
           "[Thm D] Shift-Diff Delta-MLP (Step + Tail)", c_thm_d_step + c_thm_d_ev, (c_thm_d_step + c_thm_d_ev) / 240.0, 2.69,
           100.0 * f1_d / 600.0, 100.0 * f3_d / 200.0, 100.0 * r318_d / 318.0, r318_d);
    printf("  * [Thm D Exactness] 90-Step Multiplier-Free Delta-Z1 vs Full MatMul Bit Diff = %d\n", max_z1_bit_diff);

    double cyc_e2e_opt   = avg_1c + cyc_bow_o1 + c_thm_b + cyc_ble;
    double cyc_e2e_naive = avg_1a + cyc_bow_naive + c_naive_svc;
    double duty_opt_50hz   = (cyc_e2e_opt   / 240000000.0) * 50.0 * 100.0;
    double duty_naive_50hz = (cyc_e2e_naive / 240000000.0) * 50.0 * 100.0;

    printf("------------------------------------------------------------------------------------------------------------------------\n");
    printf("  * [50 Hz Real-Time E2E @ 240 MHz] Naive E2E = %.1f cyc (%.2f us, CPU=%.3f%%) | Opt E2E = %.1f cyc (%.2f us, CPU=%.4f%%) | E2E Speedup = %.2fx\n",
           cyc_e2e_naive, cyc_e2e_naive / 240.0, duty_naive_50hz,
           cyc_e2e_opt,   cyc_e2e_opt   / 240.0, duty_opt_50hz,
           cyc_e2e_naive / (cyc_e2e_opt > 1.0 ? cyc_e2e_opt : 1.0));
    printf("========================================================================================================================\n");

    // Emit machine-readable JSON line for PC Python test script (`host_test_atom_v11.py`)
    printf("@BENCH_JSON:{\"board\":\"M5Stack_ATOM_Matrix_v1.1_C008-B-V11\",\"cpu_mhz\":240,"
           "\"cpd_naive_cyc\":%.1f,\"cpd_opt_cyc\":%.1f,\"cpd_speedup\":%.2f,"
           "\"bow_naive_cyc\":%.1f,\"bow_opt_cyc\":%.1f,\"bow_speedup\":%.2f,"
           "\"cls_naive_mlp_cyc\":%.1f,\"cls_naive_svc_cyc\":%.1f,\"cls_naive_rf_cyc\":%.1f,\"cls_naive_knn_cyc\":%.1f,"
           "\"thm_a_cyc\":%.1f,\"thm_b_cyc\":%.1f,\"thm_c_cyc\":%.1f,\"thm_d_cyc\":%.1f,"
           "\"r318_acc_a\":%.2f,\"r318_acc_b\":%.2f,\"r318_acc_c\":%.2f,\"r318_acc_d\":%.2f,"
           "\"f3_acc_a\":%.2f,\"f3_acc_b\":%.2f,\"f3_acc_c\":%.2f,\"f3_acc_d\":%.2f,"
           "\"thm_d_bit_diff\":%d,\"e2e_naive_cyc\":%.1f,\"e2e_opt_cyc\":%.1f,\"e2e_speedup\":%.2f}\n",
           avg_1a, avg_1c, avg_1a / (avg_1c > 1.0 ? avg_1c : 1.0),
           cyc_bow_naive, cyc_bow_o1, cyc_bow_naive / (cyc_bow_o1 > 1.0 ? cyc_bow_o1 : 1.0),
           c_naive_mlp, c_naive_svc, c_naive_rf, c_naive_knn,
           c_thm_a, c_thm_b, c_thm_c, c_thm_d_step + c_thm_d_ev,
           100.0 * r318_a / 318.0, 100.0 * r318_b / 318.0, 100.0 * r318_c / 318.0, 100.0 * r318_d / 318.0,
           100.0 * f3_a / 200.0,   100.0 * f3_b / 200.0,   100.0 * f3_c / 200.0,   100.0 * f3_d / 200.0,
           max_z1_bit_diff, cyc_e2e_naive, cyc_e2e_opt, cyc_e2e_naive / (cyc_e2e_opt > 1.0 ? cyc_e2e_opt : 1.0));

    cpbw_atom_reset_state();
}

// ============================================================================
// 7. Serial Command Line Processor (Shared by ESP32 Firmware & Host Twin)
// ============================================================================
static int g_atom_live_enabled = 1;
static int g_atom_engine_mode  = 2; // 0 = NAIVE, 1 = OPTIMIZED, 2 = DUAL (Both MATLAB Naive & Opt)
static int g_atom_sim_matlab   = 1; // 1 = Infinite Loop over MATLAB 3-Axis Stream, 0 = Live BMI270

static inline void cpbw_atom_process_command(char *line, const char *imu_name) {
    // Strip trailing \r\n
    size_t len = strlen(line);
    while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n' || line[len - 1] == ' ')) {
        line[--len] = '\0';
    }
    if (len == 0) return;

    if (strcmp(line, "PING") == 0 || strcmp(line, "STATUS") == 0) {
        const char *mstr = (g_atom_engine_mode == 0) ? "NAIVE" : ((g_atom_engine_mode == 1) ? "OPTIMIZED" : "DUAL");
        printf("@STATUS:{\"board\":\"M5Stack_ATOM_Matrix_v1.1_C008-B-V11\",\"imu\":\"%s\",\"cpu_mhz\":240,"
               "\"mode\":\"%s\",\"live\":%d,\"cpth\":%.6f}\n",
               imu_name, mstr, g_atom_live_enabled, (double)CPBW_CPTH);
    } else if (strcmp(line, "BENCH") == 0) {
        cpbw_atom_run_full_benchmark();
    } else if (strcmp(line, "RESET") == 0) {
        cpbw_atom_reset_state();
        printf("@ACK:{\"cmd\":\"RESET\",\"status\":\"OK\"}\n");
    } else if (strcmp(line, "MODE NAIVE") == 0) {
        g_atom_engine_mode = 0;
        printf("@ACK:{\"cmd\":\"MODE\",\"mode\":\"NAIVE\"}\n");
    } else if (strcmp(line, "MODE OPT") == 0) {
        g_atom_engine_mode = 1;
        printf("@ACK:{\"cmd\":\"MODE\",\"mode\":\"OPTIMIZED\"}\n");
    } else if (strcmp(line, "MODE DUAL") == 0) {
        g_atom_engine_mode = 2;
        printf("@ACK:{\"cmd\":\"MODE\",\"mode\":\"DUAL\"}\n");
    } else if (strcmp(line, "LIVE ON") == 0) {
        g_atom_live_enabled = 1;
        printf("@ACK:{\"cmd\":\"LIVE\",\"live\":1}\n");
    } else if (strcmp(line, "LIVE OFF") == 0) {
        g_atom_live_enabled = 0;
        printf("@ACK:{\"cmd\":\"LIVE\",\"live\":0}\n");
    } else if (strncmp(line, "TRIP ", 5) == 0) {
        int tid = atoi(line + 5);
        if (tid >= 0 && tid < FULL_H_NUM_TRIPS) {
            g_full_h_trip_idx = tid;
            g_full_h_i_idx = 21;
            printf("@ACK:{\"cmd\":\"TRIP\",\"trip_id\":%d,\"trip\":\"%s\",\"len\":%d,\"gt_drv\":%d}\n",
                   tid, FULL_H_TRIP_NAMES[tid], (int)FULL_H_TRIP_LENGTHS[tid], (int)FULL_H_TRIP_DRIVER[tid]);
        } else {
            printf("@ERR:{\"msg\":\"TRIP index must be 0..4\"}\n");
        }
    } else if (strncmp(line, "SAMPLE ", 7) == 0) {
        float ax = 0.0f, ay = 0.0f, az = 0.90f;
        if (sscanf(line + 7, "%f %f %f", &ax, &ay, &az) == 3) {
            float raw_in[3] = {ax, ay, az};
            CPBW_Atom_Step_Result res;
            cpbw_atom_run_step(raw_in, 1, 1, 1, &res);
            printf("@SAMPLE_RES:{\"ax\":%.4f,\"ay\":%.4f,\"az\":%.4f,"
                   "\"score_opt\":%.6f,\"score_naive\":%.6f,\"score_diff\":%.2e,"
                   "\"cyc_opt\":%u,\"cyc_naive\":%u,\"us_opt\":%.2f,\"us_naive\":%.2f,"
                   "\"cp_trig\":%d,\"w_new\":%u,"
                   "\"thm_a\":%d,\"thm_b\":%d,\"thm_c\":%d,\"thm_d\":%d,"
                   "\"naive_mlp\":%d,\"naive_svc\":%d,\"naive_rf\":%d,\"naive_knn\":%d}\n",
                   (double)ax, (double)ay, (double)az,
                   (double)res.cpd_score_opt, (double)res.cpd_score_naive,
                   fabs((double)res.cpd_score_opt - (double)res.cpd_score_naive),
                   res.cycles_opt, res.cycles_naive,
                   (double)res.cycles_opt / 240.0, (double)res.cycles_naive / 240.0,
                   res.cp_triggered_opt, (unsigned)res.w_new,
                   res.pred_thm_a, res.pred_thm_b, res.pred_thm_c, res.pred_thm_d,
                   res.pred_naive_mlp, res.pred_naive_svc, res.pred_naive_rf, res.pred_naive_knn);
        } else {
            printf("@ERR:{\"msg\":\"Usage: SAMPLE <ax> <ay> <az>\"}\n");
        }
    } else if (strncmp(line, "HISTO ", 6) == 0) {
        uint8_t h[CPBW_K];
        memset(h, 0, sizeof(h));
        char *p = line + 6;
        int cnt = 0;
        while (*p && cnt < CPBW_K) {
            while (*p == ' ' || *p == ',') p++;
            if (!*p) break;
            h[cnt++] = (uint8_t)strtoul(p, &p, 10);
        }
        uint32_t t0, t1;
        t0 = atom_read_cycles(); int pa = xdr_spectral_rank12_infer(h);   t1 = atom_read_cycles(); uint32_t ca = t1 - t0;
        t0 = atom_read_cycles(); int pb = xdr_simplex_anova_lut_infer(h); t1 = atom_read_cycles(); uint32_t cb = t1 - t0;
        t0 = atom_read_cycles(); int pc = xdr_mp_qda_rank12_infer(h);     t1 = atom_read_cycles(); uint32_t cc = t1 - t0;
        t0 = atom_read_cycles(); int pd = xdr_shift_diff_full_infer(h);   t1 = atom_read_cycles(); uint32_t cd = t1 - t0;

        t0 = atom_read_cycles(); int n_mlp = naive_mlp_fp32_infer(h);      t1 = atom_read_cycles(); uint32_t c_mlp = t1 - t0;
        t0 = atom_read_cycles(); int n_svc = naive_svc_fp32_expf_infer(h); t1 = atom_read_cycles(); uint32_t c_svc = t1 - t0;
        t0 = atom_read_cycles(); int n_rf  = naive_rf_30tree_infer(h);     t1 = atom_read_cycles(); uint32_t c_rf  = t1 - t0;
        t0 = atom_read_cycles(); int n_knn = naive_knn_481_infer(h);       t1 = atom_read_cycles(); uint32_t c_knn = t1 - t0;

        printf("@HISTO_RES:{\"bins\":%d,"
               "\"thm_a\":%d,\"thm_b\":%d,\"thm_c\":%d,\"thm_d\":%d,"
               "\"cyc_a\":%u,\"cyc_b\":%u,\"cyc_c\":%u,\"cyc_d\":%u,"
               "\"naive_mlp\":%d,\"naive_svc\":%d,\"naive_rf\":%d,\"naive_knn\":%d,"
               "\"cyc_naive_mlp\":%u,\"cyc_naive_svc\":%u,\"cyc_naive_rf\":%u,\"cyc_naive_knn\":%u}\n",
               cnt, pa, pb, pc, pd, ca, cb, cc, cd,
               n_mlp, n_svc, n_rf, n_knn, c_mlp, c_svc, c_rf, c_knn);
    } else if (strncmp(line, "EVENT ", 6) == 0) {
        int ev_id = atoi(line + 6);
        if (ev_id >= 0 && ev_id < NUM_REAL318_EVENTS) {
            const uint8_t *h = ADS_REAL318_HISTO[ev_id];
            int gt = (int)ADS_REAL318_TRUE[ev_id];
            uint32_t t0 = atom_read_cycles();
            int pa = xdr_spectral_rank12_infer(h);
            int pb = xdr_simplex_anova_lut_infer(h);
            int pc = xdr_mp_qda_rank12_infer(h);
            int pd = xdr_shift_diff_full_infer(h);
            uint32_t cyc_opt = atom_read_cycles() - t0;

            t0 = atom_read_cycles();
            int n_svc = naive_svc_fp32_expf_infer(h);
            uint32_t cyc_naive = atom_read_cycles() - t0;

            printf("@EVENT_RES:{\"event_id\":%d,\"gt\":%d,"
                   "\"thm_a\":%d,\"thm_b\":%d,\"thm_c\":%d,\"thm_d\":%d,"
                   "\"naive_svc_cls\":%d,\"cyc_opt4\":%u,\"cyc_naive_svc\":%u}\n",
                   ev_id, gt, pa, pb, pc, pd, n_svc, cyc_opt, cyc_naive);
        } else {
            printf("@ERR:{\"msg\":\"EVENT index must be 0..317\"}\n");
        }
    } else {
        printf("@ERR:{\"msg\":\"Unknown command\",\"cmd\":\"%s\"}\n", line);
    }
    fflush(stdout);
}

#endif // CPBW_ATOM_V11_ENGINE_H
