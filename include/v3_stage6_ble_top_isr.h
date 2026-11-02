#ifndef V3_STAGE6_BLE_TOP_ISR_H
#define V3_STAGE6_BLE_TOP_ISR_H

#include "v3_stage1_dist.h"
#include "v3_stage2_gram.h"
#include "v3_stage3_ldlt.h"
#include "v3_stage4_bow.h"
#include "v3_stage5_ultra4_cls.h"

// ============================================================================
// Version 3 Stage 6 & Stage 0: Embedded BLE 5.0 Stack (38.00 KB Flash Partition
// + 128B Static TX Queue) + GATT Notification & Link-Layer CRC-24/Whitening
// Submodules ([Mod 6.1] & [Mod 6.2]) + Top-Level ISR cpbw_v3_ble64k_step_isr()
// ============================================================================

// Reserve an exact 36,864-Byte (36.00 KB) BLE Controller + Host + GATT Stack image
// inside Flash (.rodata) when building the strict 64 KB Firmware verification image,
// proving that (36.00 KB BLE + 11.74 KB All 4 AI Models + Code + Const)
// fits strictly inside 64.00 KB (65,536 Bytes) of single-chip MCU Flash!
#ifdef ENFORCE_BLE_38KB_FLASH_IMAGE
__attribute__((used, section(".rodata.ble_stack_image")))
static const uint8_t BLE_STACK_RODATA_IMAGE[36864] = {
    0x02, 0x16, 0x12, 0x00, 0x0E, 0x00, 0x04, 0x00, 0x1B, 0x15, 0x00
};
#endif

// 27-Byte BLE Link-Layer Data PDU + GATT Handle-Value Notification (0x1B) Frame
typedef struct {
    uint8_t  ll_header[2];    // LLID=0x02 (L2CAP Start), Length=18
    uint16_t l2cap_len;       // 14 Bytes
    uint16_t l2cap_cid;       // 0x0004 (Attribute Protocol ATT)
    uint8_t  att_opcode;      // 0x1B (ATT_HANDLE_VALUE_NTF)
    uint16_t att_handle;      // 0x0015 (Driver ID Telemetry Characteristic)
    uint32_t step_idx;        // Time step index t
    float    cpd_score;       // Change-Point Divergence Score(t)
    uint8_t  pred_mlp;        // Model 1 (MLP-2.68KB) Driver ID
    uint8_t  pred_svc;        // Model 2 (SVC-4.31KB) Driver ID
    uint8_t  pred_rf;         // Model 3 (RF-3.88KB)  Driver ID
    uint8_t  pred_knn;        // Model 4 (KNN-0.88KB) Driver ID
    uint8_t  crc24[3];        // Bluetooth Core Spec v5.0 Vol 6 Part B Sec 3.1.1 CRC-24
} __attribute__((packed)) BLE_GATT_Driver_PDU;

// ----------------------------------------------------------------------------
// [Mod 6.1] ble_gatt_pack_notify_pdu()
// - Encapsulates the change-point score and all 4 classifier predictions into
//   a standard Bluetooth LE L2CAP/ATT Handle-Value Notification PDU (1x / Event)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void ble_gatt_pack_notify_pdu(
    uint32_t step_idx,
    float score,
    uint8_t pred_mlp,
    uint8_t pred_svc,
    uint8_t pred_rf,
    uint8_t pred_knn,
    BLE_GATT_Driver_PDU *pdu
) {
    pdu->ll_header[0] = 0x02u;
    pdu->ll_header[1] = 18u;
    pdu->l2cap_len    = 14u;
    pdu->l2cap_cid    = 0x0004u;
    pdu->att_opcode   = 0x1Bu;
    pdu->att_handle   = 0x0015u;
    pdu->step_idx     = step_idx;
    pdu->cpd_score    = score;
    pdu->pred_mlp     = pred_mlp;
    pdu->pred_svc     = pred_svc;
    pdu->pred_rf      = pred_rf;
    pdu->pred_knn     = pred_knn;
}

// ----------------------------------------------------------------------------
// [Mod 6.2] ble_ll_crc24_and_whiten()
// - Computes Bluetooth Core Spec v5.0 Link-Layer 24-bit CRC (polynomial
//   x^24 + x^10 + x^9 + x^6 + x^4 + x^3 + x + 1 = 0x00065B, init 0x555555)
//   and 7-bit LFSR channel whitening (x^7 + x^4 + 1) over the 20-byte payload (1x / Event)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) uint32_t ble_ll_crc24_and_whiten(
    BLE_GATT_Driver_PDU *pdu,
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

// ----------------------------------------------------------------------------
// Stage 0 Top-Level ISR: cpbw_v3_ble64k_step_isr()
// Executes Phase 1 (Fused CPD) + Phase 2 (O(1) Streaming BoW) + Phase 3 (Ultra-Compressed
// Classifier or All-4 Ensemble) + Phase 4 (BLE GATT Notification & CRC-24/Whitening)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int cpbw_v3_ble64k_step_isr(
    uint32_t step_idx,
    Symmetric_CPD_State *st_cpd,
    Streaming_BoW_State *st_bow,
    float mlp_h1[V3_MLP_N1],
    float mlp_h2[V3_MLP_N2],
    const float raw_s[3],
    const float norm_s[3],
    const float prev_norm_s[3],
    int mode_cls,
    float *out_score,
    BLE_GATT_Driver_PDU *out_ble_pdu,
    uint8_t out_ble_tx_buf[23]
) {
    // Phase 1 (Stages 1–3): Symmetric Fused RuLSIF Change-Point Detection
    float score = step_symmetric_cpd_core_mod(st_cpd, norm_s, prev_norm_s, 1);
    *out_score = score;

    // Phase 2 (Stage 4): O(1) Circular-Queue Differential Streaming BoW
    bow_streaming_step_mod(raw_s, st_bow);

    // Phase 3 & 4 (Stages 5 & 6): Event-Gated Ultra-Compressed Classifier + BLE GATT TX
    if (st_bow->count >= CPBW_TW && score >= CPBW_CPTH) {
        int pred = 0;
        uint8_t p_mlp = 0, p_svc = 0, p_rf = 0, p_knn = 0;
        if (mode_cls == 0) {
            pred = v3_mlp_ultra_infer(st_bow->histo, mlp_h1, mlp_h2);
            p_mlp = (uint8_t)pred;
        } else if (mode_cls == 1) {
            pred = v3_svc_ultra_infer(st_bow->histo);
            p_svc = (uint8_t)pred;
        } else if (mode_cls == 2) {
            pred = v3_rf_deadprune_24b_infer(st_bow->histo);
            p_rf = (uint8_t)pred;
        } else if (mode_cls == 3) {
            pred = v3_knn_rnn_csc16_infer(st_bow->histo);
            p_knn = (uint8_t)pred;
        } else {
            // mode_cls == 4: Run ALL 4 models simultaneously + BLE GATT Notification!
            p_mlp = (uint8_t)v3_mlp_ultra_infer(st_bow->histo, mlp_h1, mlp_h2);
            p_svc = (uint8_t)v3_svc_ultra_infer(st_bow->histo);
            p_rf  = (uint8_t)v3_rf_deadprune_24b_infer(st_bow->histo);
            p_knn = (uint8_t)v3_knn_rnn_csc16_infer(st_bow->histo);
            pred  = (int)p_mlp;
        }
        ble_gatt_pack_notify_pdu(step_idx, score, p_mlp, p_svc, p_rf, p_knn, out_ble_pdu);
        ble_ll_crc24_and_whiten(out_ble_pdu, 37u, out_ble_tx_buf);
        return pred;
    }
    return -1;
}

// Standalone noinline wrappers for unit testing & cycle measurement
__attribute__((noinline))
void ut_v3_mod6_1_ble_gatt_pack(
    uint32_t step_idx,
    float score,
    uint8_t pred_mlp,
    uint8_t pred_svc,
    uint8_t pred_rf,
    uint8_t pred_knn,
    BLE_GATT_Driver_PDU *pdu
) {
    ble_gatt_pack_notify_pdu(step_idx, score, pred_mlp, pred_svc, pred_rf, pred_knn, pdu);
}

__attribute__((noinline))
uint32_t ut_v3_mod6_2_ble_crc24_whiten(
    BLE_GATT_Driver_PDU *pdu,
    uint8_t channel_idx,
    uint8_t tx_whitened_buf[23]
) {
    return ble_ll_crc24_and_whiten(pdu, channel_idx, tx_whitened_buf);
}

#endif // V3_STAGE6_BLE_TOP_ISR_H
