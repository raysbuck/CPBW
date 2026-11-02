#ifndef V3_STAGE5_ULTRA4_CLS_H
#define V3_STAGE5_ULTRA4_CLS_H

#include "cpd_common.h"
#include "cpbw_weights.h"
#include "v3_ble64k_weights.h"

// ============================================================================
// Version 3 Stage 5 (Phase 3): Ultra-Compressed All-4-Models Suite (11.74 KB Total!)
// 1. [Model 1: MLP — 2.68 KB (15.60x)] Structured Channel Pruning (52, 26)
//    + GPTQ Layer-wise Reconstruction (ICLR'23) + 4-Bit K-Means LUT (ICLR'16+ICML'24)
// 2. [Model 2: SVC — 4.31 KB (22.68x)] Reduced-Set Basis (M=120, ICML'13/ICML'96)
//    + 16-Bit CSC + INT8 OvO Linear Heads + Horner-RBF Kernel
// 3. [Model 3: RF  — 3.88 KB (159.7x)] ICML'04 15-Tree + CVPR'15 Dead-Branch Pruned
//    (1,313 Nodes) + 24-Bit (3-Byte uint8_t[3]) Implicit-Left Node Packing
// 4. [Model 4: KNN — 0.88 KB (354.0x)] IEEE TIT'72 Reduced Nearest Neighbor (P=30)
//    + 16-Bit CSC 5-NN
// ============================================================================

#ifndef RELU_POS
#define RELU_POS(x) ((x) > 0.0f ? (x) : 0.0f)
#endif

// ----------------------------------------------------------------------------
// [Mod 5A.1] v3_mlp_gptq4_l1()
// - Evaluates pruned Layer 1 (50 -> 52) over non-zero BoW bins using 4-bit
//   packed K-Means codebook V3_MLP_CB1_F32[16] and Q11 int16 scale/bias (1x / Event)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void v3_mlp_gptq4_l1(
    const uint8_t histo_u8[50],
    float h1_out[V3_MLP_N1]
) {
    uint8_t nz_idx[50];
    float nz_val[50];
    int nz_cnt = 0;
    for (int i = 0; i < 50; i++) {
        if (histo_u8[i] != 0) {
            nz_idx[nz_cnt] = (uint8_t)i;
            nz_val[nz_cnt] = (float)histo_u8[i];
            nz_cnt++;
        }
    }
    for (int jb = 0; jb < (V3_MLP_N1 / 2); jb++) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int k = 0; k < nz_cnt; k++) {
            float xv = nz_val[k];
            uint8_t pk = V3_MLP_P1_U4[nz_idx[k]][jb];
            a0 += xv * V3_MLP_CB1_F32[pk & 0x0Fu];
            a1 += xv * V3_MLP_CB1_F32[pk >> 4];
        }
        int j0 = jb << 1, j1 = j0 + 1;
        float s0 = (float)V3_MLP_SC1_I16[j0] * V3_MLP_SB_INV_SCALE;
        float b0 = (float)V3_MLP_B1_I16[j0]  * V3_MLP_SB_INV_SCALE;
        float s1 = (float)V3_MLP_SC1_I16[j1] * V3_MLP_SB_INV_SCALE;
        float b1 = (float)V3_MLP_B1_I16[j1]  * V3_MLP_SB_INV_SCALE;
        h1_out[j0] = RELU_POS(a0 * s0 + b0);
        h1_out[j1] = RELU_POS(a1 * s1 + b1);
    }
}

// ----------------------------------------------------------------------------
// [Mod 5A.2] v3_mlp_gptq4_l234()
// - Evaluates pruned Layers 2 (52 -> 26), 3 (26 -> 10), and 4 (10 -> 3) with
//   active ReLU skipping and 4-bit K-Means LUT + Q11 int16 scale/bias (1x / Event)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int v3_mlp_gptq4_l234(
    const float h1_in[V3_MLP_N1],
    float h2_buf[V3_MLP_N2]
) {
    uint8_t l1_idx[V3_MLP_N1];
    int l1_cnt = 0;
    for (int i = 0; i < V3_MLP_N1; i++) {
        if (h1_in[i] > 0.0f) l1_idx[l1_cnt++] = (uint8_t)i;
    }
    for (int jb = 0; jb < (V3_MLP_N2 / 2); jb++) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int k = 0; k < l1_cnt; k++) {
            int i = l1_idx[k];
            float xv = h1_in[i];
            uint8_t pk = V3_MLP_P2_U4[i][jb];
            a0 += xv * V3_MLP_CB2_F32[pk & 0x0Fu];
            a1 += xv * V3_MLP_CB2_F32[pk >> 4];
        }
        int j0 = jb << 1, j1 = j0 + 1;
        float s0 = (float)V3_MLP_SC2_I16[j0] * V3_MLP_SB_INV_SCALE;
        float b0 = (float)V3_MLP_B2_I16[j0]  * V3_MLP_SB_INV_SCALE;
        float s1 = (float)V3_MLP_SC2_I16[j1] * V3_MLP_SB_INV_SCALE;
        float b1 = (float)V3_MLP_B2_I16[j1]  * V3_MLP_SB_INV_SCALE;
        h2_buf[j0] = RELU_POS(a0 * s0 + b0);
        h2_buf[j1] = RELU_POS(a1 * s1 + b1);
    }

    float h3[10];
    for (int jb = 0; jb < 5; jb++) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = 0; i < V3_MLP_N2; i++) {
            float xv = h2_buf[i];
            if (xv > 0.0f) {
                uint8_t pk = V3_MLP_P3_U4[i][jb];
                a0 += xv * V3_MLP_CB3_F32[pk & 0x0Fu];
                a1 += xv * V3_MLP_CB3_F32[pk >> 4];
            }
        }
        int j0 = jb << 1, j1 = j0 + 1;
        float s0 = (float)V3_MLP_SC3_I16[j0] * V3_MLP_SB_INV_SCALE;
        float b0 = (float)V3_MLP_B3_I16[j0]  * V3_MLP_SB_INV_SCALE;
        float s1 = (float)V3_MLP_SC3_I16[j1] * V3_MLP_SB_INV_SCALE;
        float b1 = (float)V3_MLP_B3_I16[j1]  * V3_MLP_SB_INV_SCALE;
        h3[j0] = RELU_POS(a0 * s0 + b0);
        h3[j1] = RELU_POS(a1 * s1 + b1);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    for (int i = 0; i < 10; i++) {
        float xv = h3[i];
        uint8_t pk0 = V3_MLP_P4_U4[i][0];
        uint8_t pk1 = V3_MLP_P4_U4[i][1];
        o0 += xv * V3_MLP_CB4_F32[pk0 & 0x0Fu];
        o1 += xv * V3_MLP_CB4_F32[pk0 >> 4];
        o2 += xv * V3_MLP_CB4_F32[pk1 & 0x0Fu];
    }
    o0 = o0 * ((float)V3_MLP_SC4_I16[0] * V3_MLP_SB_INV_SCALE) + ((float)V3_MLP_B4_I16[0] * V3_MLP_SB_INV_SCALE);
    o1 = o1 * ((float)V3_MLP_SC4_I16[1] * V3_MLP_SB_INV_SCALE) + ((float)V3_MLP_B4_I16[1] * V3_MLP_SB_INV_SCALE);
    o2 = o2 * ((float)V3_MLP_SC4_I16[2] * V3_MLP_SB_INV_SCALE) + ((float)V3_MLP_B4_I16[2] * V3_MLP_SB_INV_SCALE);
    int best_cls = 0;
    float max_v = o0;
    if (o1 > max_v) { max_v = o1; best_cls = 1; }
    if (o2 > max_v) { best_cls = 2; }
    return best_cls;
}

static inline __attribute__((always_inline)) int v3_mlp_ultra_infer(
    const uint8_t histo_u8[50],
    float h1_buf[V3_MLP_N1],
    float h2_buf[V3_MLP_N2]
) {
    v3_mlp_gptq4_l1(histo_u8, h1_buf);
    return v3_mlp_gptq4_l234(h1_buf, h2_buf);
}

// ----------------------------------------------------------------------------
// [Mod 5B.1] v3_svc_rset_csc16_dot()
// - Evaluates sparse inner product against M=120 Reduced-Set Support Vectors
//   encoded in 16-bit CSC: (val << 9) | sv_idx (1x / Event)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int v3_svc_rset_csc16_dot(
    const uint8_t histo_u8[50],
    uint16_t dot_rset[V3_SVC_M_SV]
) {
    for (int s = 0; s < V3_SVC_M_SV; s++) dot_rset[s] = 0;
    int x_norm2 = 0;
    for (int k = 0; k < 50; k++) {
        uint32_t xv = histo_u8[k];
        if (xv != 0) {
            x_norm2 += (int)(xv * xv);
            int start = V3_SVC_CSC_COL_PTR[k];
            int end   = V3_SVC_CSC_COL_PTR[k + 1];
            for (int p = start; p < end; p++) {
                uint32_t entry = V3_SVC_CSC_ENTRIES[p];
                dot_rset[entry & 0x1FFu] += (uint16_t)(xv * (entry >> 9));
            }
        }
    }
    return x_norm2;
}

// ----------------------------------------------------------------------------
// [Mod 5B.2] v3_svc_rset_int8_horner_vote()
// - Evaluates Horner-RBF kernel across M=120 Reduced-Set SVs (instead of 481!)
//   with INT8 OvO linear heads V3_SVC_COEF_I8[120][3] (1x / Event)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int v3_svc_rset_int8_horner_vote(
    int x_norm2,
    const uint16_t dot_rset[V3_SVC_M_SV]
) {
    float acc01 = 0.0f, acc02 = 0.0f, acc12 = 0.0f;
    for (int s = 0; s < V3_SVC_M_SV; s++) {
        int dist2_i = x_norm2 + (int)V3_SVC_NORM2[s] - 2 * (int)dot_rset[s];
        float kv = fast_recip_kernel_svc(SVC_GAMMA * (float)dist2_i);
        const int8_t *c = V3_SVC_COEF_I8[s];
        acc01 += (float)c[0] * kv;
        acc02 += (float)c[1] * kv;
        acc12 += (float)c[2] * kv;
    }
    float dec01 = acc01 * V3_SVC_SCALE_F32[0] + V3_SVC_BIAS_F32[0];
    float dec02 = acc02 * V3_SVC_SCALE_F32[1] + V3_SVC_BIAS_F32[1];
    float dec12 = acc12 * V3_SVC_SCALE_F32[2] + V3_SVC_BIAS_F32[2];
    int votes[3] = {0, 0, 0};
    if (dec01 > 0.0f) votes[0]++; else votes[1]++;
    if (dec02 > 0.0f) votes[0]++; else votes[2]++;
    if (dec12 > 0.0f) votes[1]++; else votes[2]++;
    int best_cls = 0;
    if (votes[1] > votes[best_cls]) best_cls = 1;
    if (votes[2] > votes[best_cls]) best_cls = 2;
    return best_cls;
}

static inline __attribute__((always_inline)) int v3_svc_ultra_infer(
    const uint8_t histo_u8[50]
) {
    uint16_t dot_rset[V3_SVC_M_SV];
    int x_norm2 = v3_svc_rset_csc16_dot(histo_u8, dot_rset);
    return v3_svc_rset_int8_horner_vote(x_norm2, dot_rset);
}

// ----------------------------------------------------------------------------
// [Mod 5C.1] v3_rf_deadprune_24b_infer()
// - ICML'04 15-Tree + CVPR'15 Reachability Dead-Branch Pruned (1,313 Nodes)
//   + 24-Bit (3-Byte uint8_t[3]) Implicit-Left Node Packing (3.88 KB Flash!)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int v3_rf_deadprune_24b_infer(
    const uint8_t histo_u8[50]
) {
    uint32_t p0_sum = 0, p1_sum = 0, p2_sum = 0;
    for (int t = 0; t < V3_RF_NUM_TREES; t++) {
        const uint8_t (*tree)[3] = &V3_RF_NODES_24B[V3_RF_OFFSETS[t]];
        int idx = 0;
        while (1) {
            const uint8_t *b = tree[idx];
            uint32_t word24 = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16);
            if (word24 & 0x800000u) {
                uint32_t p0 = word24 & 0x3FFu;
                uint32_t p1 = (word24 >> 10) & 0x3FFu;
                uint32_t p2 = 1023u - p0 - p1;
                p0_sum += p0;
                p1_sum += p1;
                p2_sum += p2;
                break;
            }
            uint32_t feat   = (word24 >> 9) & 0x3Fu;
            uint32_t thresh = (word24 >> 15) & 0x3Fu;
            idx = (histo_u8[feat] <= thresh) ? (idx + 1) : (int)(word24 & 0x1FFu);
        }
    }
    int best_cls = 0;
    uint32_t max_p = p0_sum;
    if (p1_sum > max_p) { max_p = p1_sum; best_cls = 1; }
    if (p2_sum > max_p) { best_cls = 2; }
    return best_cls;
}

// ----------------------------------------------------------------------------
// [Mod 5D.1] v3_knn_rnn_csc16_infer()
// - IEEE TIT'72 Reduced Nearest Neighbor (P=30 Prototypes) + 16-Bit CSC 5-NN
//   (896 Bytes = 0.88 KB Flash — 354.0x Compression vs. FP32!)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int v3_knn_rnn_csc16_infer(
    const uint8_t histo_u8[50]
) {
    uint16_t dot_p[V3_KNN_NUM_PROTO];
    for (int p = 0; p < V3_KNN_NUM_PROTO; p++) dot_p[p] = 0;
    int x_norm2 = 0;
    for (int k = 0; k < 50; k++) {
        uint32_t xv = histo_u8[k];
        if (xv != 0) {
            x_norm2 += (int)(xv * xv);
            int start = V3_KNN_CSC_COL_PTR[k];
            int end   = V3_KNN_CSC_COL_PTR[k + 1];
            for (int idx = start; idx < end; idx++) {
                uint32_t entry = V3_KNN_CSC_ENTRIES[idx];
                dot_p[entry & 0x1FFu] += (uint16_t)(xv * (entry >> 9));
            }
        }
    }
    int best_d[5] = {0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF};
    int best_y[5] = {0, 0, 0, 0, 0};
    for (int p = 0; p < V3_KNN_NUM_PROTO; p++) {
        int d2 = x_norm2 + (int)V3_KNN_NORM2[p] - 2 * (int)dot_p[p];
        if (d2 < best_d[4]) {
            int pos = 4;
            while (pos > 0 && d2 < best_d[pos - 1]) {
                best_d[pos] = best_d[pos - 1];
                best_y[pos] = best_y[pos - 1];
                pos--;
            }
            best_d[pos] = d2;
            best_y[pos] = V3_KNN_Y[p];
        }
    }
    int votes[3] = {0, 0, 0};
    for (int i = 0; i < 5; i++) votes[best_y[i]]++;
    int best_cls = 0;
    if (votes[1] > votes[best_cls]) best_cls = 1;
    if (votes[2] > votes[best_cls]) best_cls = 2;
    return best_cls;
}

// Standalone noinline wrappers for unit testing & cycle measurement
__attribute__((noinline))
void ut_v3_mod5a_1_mlp_gptq4_l1(const uint8_t histo_u8[50], float h1_out[V3_MLP_N1]) {
    v3_mlp_gptq4_l1(histo_u8, h1_out);
}

__attribute__((noinline))
int ut_v3_mod5a_2_mlp_gptq4_l234(const float h1_in[V3_MLP_N1], float h2_buf[V3_MLP_N2]) {
    return v3_mlp_gptq4_l234(h1_in, h2_buf);
}

__attribute__((noinline))
int ut_v3_mod5b_1_svc_rset_csc16_dot(const uint8_t histo_u8[50], uint16_t dot_rset[V3_SVC_M_SV]) {
    return v3_svc_rset_csc16_dot(histo_u8, dot_rset);
}

__attribute__((noinline))
int ut_v3_mod5b_2_svc_rset_int8_horner_vote(int x_norm2, const uint16_t dot_rset[V3_SVC_M_SV]) {
    return v3_svc_rset_int8_horner_vote(x_norm2, dot_rset);
}

__attribute__((noinline))
int ut_v3_mod5c_1_rf_deadprune_24b_infer(const uint8_t histo_u8[50]) {
    return v3_rf_deadprune_24b_infer(histo_u8);
}

__attribute__((noinline))
int ut_v3_mod5d_1_knn_rnn_csc16_infer(const uint8_t histo_u8[50]) {
    return v3_knn_rnn_csc16_infer(histo_u8);
}

#endif // V3_STAGE5_ULTRA4_CLS_H
