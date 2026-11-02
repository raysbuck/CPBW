#define ENFORCE_BLE_38KB_FLASH_IMAGE
#define EXCLUDE_BENCHMARK_TEST_VECTORS
#include "v3_stage6_ble_top_isr.h"
#include "ads_1000hr_weights.h"

int printf(const char *fmt, ...) { (void)fmt; return 0; }
void exit(int status) { (void)status; while (1); }
void *memset(void *s, int c, size_t n) {
    uint8_t *p = (uint8_t *)s;
    while (n--) *p++ = (uint8_t)c;
    return s;
}
void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n--) *d++ = *s++;
    return dst;
}
float expf(float x) { return fast_recip_kernel(-x); }
float sqrtf(float x) {
    float r;
    __asm volatile("vsqrt.f32 %0, %1" : "=t"(r) : "t"(x));
    return r;
}

static Symmetric_CPD_State g_st_cpd;
static Streaming_BoW_State g_st_bow;
static int16_t g_delta_z1_i16[DELTA_MLP_N1];
static BLE_GATT_Driver_PDU g_ble_pdu;
static uint8_t g_ble_tx_buf[23];

__attribute__((used, noinline))
int xdr_spectral_rank12_fw(const uint8_t h[CPBW_K]) {
    int32_t lin_acc = 0;
    for (int k = 0; k < CPBW_K; k++) {
        lin_acc += (int32_t)h[k] * (int32_t)SPECTRAL_W1_I16[k];
    }
    float score = SPECTRAL_W0_F32 + (float)lin_acc * (1.0f / 1024.0f);
    for (int r = 0; r < COLLAPSE_RANK_R; r++) {
        int32_t proj = 0;
        for (int k = 0; k < CPBW_K; k++) {
            proj += (int32_t)h[k] * (int32_t)SPECTRAL_P_R_I16[r][k];
        }
        float pf = (float)proj * (1.0f / 1024.0f);
        score += SPECTRAL_LAMBDA_F32[r] * (pf * pf);
    }
    return (score >= 0.0f) ? 1 : 0;
}

__attribute__((used, noinline))
int xdr_simplex_anova_lut_fw(const uint8_t h[CPBW_K]) {
    int32_t acc = SIMPLEX_ANOVA_BIAS_I32;
    for (int k = 0; k < CPBW_K; k++) {
        uint8_t v = h[k];
        if (v != 0) {
            uint8_t vc = (v < 32u) ? v : 31u;
            acc += (int32_t)SIMPLEX_ANOVA_LUT_I8[k][vc];
        }
    }
    return (acc >= 0) ? 1 : 0;
}

__attribute__((used, noinline))
int xdr_mp_qda_rank12_fw(const uint8_t h[CPBW_K]) {
    int32_t lin_acc = 0;
    for (int k = 0; k < CPBW_K; k++) {
        lin_acc += (int32_t)h[k] * (int32_t)QDA_MP_GAMMA1_I16[k];
    }
    float score = QDA_MP_GAMMA0_F32 + (float)lin_acc * (1.0f / 1024.0f);
    for (int r = 0; r < COLLAPSE_RANK_R; r++) {
        int32_t proj = 0;
        for (int k = 0; k < CPBW_K; k++) {
            proj += (int32_t)h[k] * (int32_t)QDA_MP_U_R_I16[r][k];
        }
        float pf = (float)proj * (1.0f / 1024.0f);
        score += QDA_MP_NU_F32[r] * (pf * pf);
    }
    return (score >= 0.0f) ? 1 : 0;
}

__attribute__((used, noinline))
int xdr_shift_diff_mlp_fw(uint8_t w_new, uint8_t w_old, int16_t z1_state[DELTA_MLP_N1]) {
    for (int j = 0; j < DELTA_MLP_N1; j++) {
        z1_state[j] = (int16_t)(z1_state[j] + DELTA_W1_I16[w_new][j] - DELTA_W1_I16[w_old][j]);
    }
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
    return (out_acc >= 0.0f) ? 1 : 0;
}

void _start(void) {
    volatile uint8_t ble_keep = BLE_STACK_RODATA_IMAGE[0];
    float raw_in[3] = {0.1f, -0.2f, 0.05f};
    float ns[3];
    mod4_1_scale_3d(raw_in, ns);
    uint8_t w_new = mod4_2_nearest_centroid_k50(ns);
    uint8_t w_old = g_st_bow.ring_words[g_st_bow.head];
    mod4_3_ring_diff_update(w_new, &g_st_bow);
    float score = step_symmetric_cpd_core_mod(&g_st_cpd, ns, ns, 1);
    int p_a = xdr_spectral_rank12_fw(g_st_bow.histo);
    int p_b = xdr_simplex_anova_lut_fw(g_st_bow.histo);
    int p_c = xdr_mp_qda_rank12_fw(g_st_bow.histo);
    int p_d = xdr_shift_diff_mlp_fw(w_new, w_old, g_delta_z1_i16);
    ble_gatt_pack_notify_pdu(1u, score, (uint8_t)p_a, (uint8_t)p_b, (uint8_t)p_c, (uint8_t)p_d, &g_ble_pdu);
    volatile uint32_t crc = ble_ll_crc24_and_whiten(&g_ble_pdu, 37u, g_ble_tx_buf);
    (void)ble_keep;
    (void)crc;
    while (1);
}
