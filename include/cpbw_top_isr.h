#ifndef CPBW_TOP_ISR_H
#define CPBW_TOP_ISR_H

#include "cpbw_stage1_dist.h"
#include "cpbw_stage2_gram.h"
#include "cpbw_stage3_ldlt.h"
#include "cpbw_stage4_bow.h"
#include "cpbw_stage5_cls.h"

// ============================================================================
// Stage 0 Top-Level ISR Entry Point: cpbw_step_isr() — Eq. (1)
// Event-Driven Asymmetric 3-Phase Coupled Streaming Operator:
// - Normal Step (~95%): Phase 1 (98,738.5c) + Phase 2 (1,828.1c) = 100,566.6 cyc (0.559 ms)
// - Event Step (~5%, Score >= cpth): Triggers Phase 3 Classifier:
//     * In-Vehicle Mode (mode_svc=0): Sparse+Tiled MLP (+13,148.4c -> 113,715.0 cyc = 0.632 ms)
//     * Cross-Vehicle Mode (mode_svc=1): Horner-RBF SVC (+24,452.5c -> 125,019.1 cyc = 0.695 ms)
// ============================================================================
static inline __attribute__((always_inline)) int cpbw_step_isr(
    Symmetric_CPD_State *st_cpd,
    Streaming_BoW_State *st_bow,
    float mlp_ping[100],
    float mlp_pong[50],
    const float raw_s[3],
    const float norm_s[3],
    const float prev_norm_s[3],
    int mode_svc,
    float *out_score
) {
    // Phase 1 (Stages 1–3): Symmetric Fused RuLSIF Change-Point Detection
    float score = step_symmetric_cpd_core_mod(st_cpd, norm_s, prev_norm_s, 1);
    *out_score = score;

    // Phase 2 (Stage 4): O(1) Circular-Queue Differential Streaming BoW
    bow_streaming_step_mod(raw_s, st_bow);

    // Phase 3 (Stage 5): Event-Gated Dual Classifier Engine (0 Event Lag)
    if (st_bow->count >= CPBW_TW && score >= CPBW_CPTH) {
        if (mode_svc == 0) {
            return mlp_tiled_sparse_infer_mod(st_bow->histo, mlp_ping, mlp_pong);
        } else {
            return svc_horner_infer_mod(st_bow->histo);
        }
    }
    return -1; // Normal step: enter WFI low-power sleep
}

#endif // CPBW_TOP_ISR_H
