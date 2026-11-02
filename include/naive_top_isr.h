#ifndef NAIVE_TOP_ISR_H
#define NAIVE_TOP_ISR_H

#include "naive_stage1_dist.h"
#include "naive_stage2_gram.h"
#include "naive_stage3_chol.h"
#include "naive_stage4_bow.h"
#include "naive_stage5_topconf_cls.h"

// ============================================================================
// Stage 0 Top-Level Step Entry Point: cpbw_naive_topconf_step_isr()
// Composes:
// - Phase 1 (Stages 1–3): Modularized Pure Naive CPD (step_naive_cpd_core_mod)
// - Phase 2 (Stage 4):    Modularized Pure Naive Batch BoW (bow_naive_batch_mod)
// - Phase 3 (Stage 5):    Top-Conference Compressed Classifiers (mode_cls = 0..3):
//     * mode_cls = 0: [Method 1] CVPR'18 Per-Channel INT8 MLP (11.56 KB Flash)
//     * mode_cls = 1: [Method 2] ICLR'16 + ICML'24 4-Bit K-Means LUT MLP (6.67 KB Flash)
//     * mode_cls = 2: [Method 3] KDD'06 + ISCA'16 CSC-16 + INT16 SVC (13.55 KB Flash)
//     * mode_cls = 3: [Method 4] ICML'04 Pruned 15-Tree 32b Implicit-Left RF (23.30 KB Flash)
// ============================================================================
static inline __attribute__((always_inline)) int cpbw_naive_topconf_step_isr(
    const float norm_stream[][3],
    int start_t,
    const float raw_win[CPBW_TW][3],
    uint8_t histo_buf[CPBW_K],
    float mlp_h1_buf[100],
    float mlp_h2_buf[50],
    int mode_cls,
    float *out_score
) {
    // Phase 1 (Stages 1–3): Pure Naive MATLAB-Exact Cholesky CPD
    float score = step_naive_cpd_core_mod(norm_stream, start_t);
    *out_score = score;

    // Phase 2 & Phase 3: Event-Triggered Batch BoW + Top-Conference Compressed Classifier
    if (score >= CPBW_CPTH) {
        bow_naive_batch_mod(raw_win, histo_buf);
        if (mode_cls == 0) {
            return mlp_naive_int8_mod(histo_buf, mlp_h1_buf, mlp_h2_buf);
        } else if (mode_cls == 1) {
            return mlp_naive_lut4_mod(histo_buf, mlp_h1_buf, mlp_h2_buf);
        } else if (mode_cls == 2) {
            return svc_naive_csc16_expf_mod(histo_buf);
        } else {
            return rf_packed32_ensemble_infer(histo_buf);
        }
    }
    return -1;
}

#endif // NAIVE_TOP_ISR_H
