#ifndef CPBW_STAGE4_BOW_H
#define CPBW_STAGE4_BOW_H

#include "cpd_common.h"
#include "cpbw_weights.h"

// ============================================================================
// Stage 4 (Phase 2): O(1) Window-Length-Invariant Circular-Queue Differential
// Streaming Bag-of-Words State Machine (Theorem 4 — Eq. 12–13)
// Static .bss State: ring_words[44] (44B) + histo[50] (50B) + head/count (2B) = 96 B
// ============================================================================
typedef struct {
    uint8_t ring_words[CPBW_TW]; // 44 Bytes: circular buffer of recent codeword IDs
    uint8_t histo[CPBW_K];       // 50 Bytes: live sliding BoW histogram
    uint8_t head;                // 1 Byte: circular buffer write index
    uint8_t count;               // 1 Byte: warmup sample counter
} Streaming_BoW_State;

// ----------------------------------------------------------------------------
// [Mod 4.1] mod4_1_scale_3d()
// - Multiplies incoming 3D accelerometer sample by precomputed reciprocals
//   CPBW_INV_MAX_ABS[3] (3x VMUL.F32 = 6.0 cyc, 0x VDIV.F32, saves 42 cyc)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void mod4_1_scale_3d(
    const float sample[3],
    float norm_s[3]
) {
    norm_s[0] = sample[0] * CPBW_INV_MAX_ABS[0];
    norm_s[1] = sample[1] * CPBW_INV_MAX_ABS[1];
    norm_s[2] = sample[2] * CPBW_INV_MAX_ABS[2];
}

// ----------------------------------------------------------------------------
// [Mod 4.2] mod4_2_nearest_centroid_k50()
// - Scans K=50 centroids in Flash CPBW_CODEBOOK[50][3] using 7 FPU registers
//   (S9–S15, 0 Stack) to find nearest codeword w_new in {0, ..., K-1}
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) uint8_t mod4_2_nearest_centroid_k50(
    const float norm_s[3]
) {
    float nx = norm_s[0], ny = norm_s[1], nz = norm_s[2];
    float min_d = 1e30f;
    uint8_t best_k = 0;
    for (uint8_t k = 0; k < CPBW_K; k++) {
        float dx = nx - CPBW_CODEBOOK[k][0];
        float dy = ny - CPBW_CODEBOOK[k][1];
        float dz = nz - CPBW_CODEBOOK[k][2];
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < min_d) {
            min_d = d2;
            best_k = k;
        }
    }
    return best_k;
}

// ----------------------------------------------------------------------------
// [Mod 4.3] mod4_3_ring_diff_update()
// - Performs O(1) circular buffer head-tail differential histogram update:
//   histo[w_old]--, histo[best_k]++, ring_words[head] = best_k (15.2 cyc)
// - 100% Bit-Exact vs. Batch BoW, strictly O(1) invariant to window length w
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void mod4_3_ring_diff_update(
    uint8_t best_k,
    Streaming_BoW_State *st
) {
    uint8_t h = st->head;
    if (st->count >= CPBW_TW) {
        uint8_t w_old = st->ring_words[h];
        st->histo[w_old]--;
    } else {
        st->count++;
    }
    st->ring_words[h] = best_k;
    st->histo[best_k]++;
    h++;
    if (h >= CPBW_TW) h = 0;
    st->head = h;
}

// ----------------------------------------------------------------------------
// Stage 4 Complete Step Orchestrator: bow_streaming_step_mod()
// Composes [Mod 4.1] -> [Mod 4.2] -> [Mod 4.3]
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void bow_streaming_step_mod(
    const float sample[3],
    Streaming_BoW_State *st
) {
    float norm_s[3];
    // [Mod 4.1]
    mod4_1_scale_3d(sample, norm_s);
    // [Mod 4.2]
    uint8_t best_k = mod4_2_nearest_centroid_k50(norm_s);
    // [Mod 4.3]
    mod4_3_ring_diff_update(best_k, st);
}

// Standalone noinline wrappers for independent unit testing & cycle measurement
__attribute__((noinline))
void ut_mod4_1_scale_3d(const float sample[3], float norm_s[3]) {
    mod4_1_scale_3d(sample, norm_s);
}

__attribute__((noinline))
uint8_t ut_mod4_2_nearest_centroid_k50(const float norm_s[3]) {
    return mod4_2_nearest_centroid_k50(norm_s);
}

__attribute__((noinline))
void ut_mod4_3_ring_diff_update(uint8_t best_k, Streaming_BoW_State *st) {
    mod4_3_ring_diff_update(best_k, st);
}

#endif // CPBW_STAGE4_BOW_H
