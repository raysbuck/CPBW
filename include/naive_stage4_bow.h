#ifndef NAIVE_STAGE4_BOW_H
#define NAIVE_STAGE4_BOW_H

#include "cpd_common.h"
#include "cpbw_weights.h"

// ============================================================================
// Stage 4 (Phase 2 — Pure Naive Batch BoW Modularized):
// Per-Sample 3D Division Normalization, Nearest-Centroid K=50 Search, and
// Batch Window Histogram Accumulation (3 Independent Submodules)
// ============================================================================

// ----------------------------------------------------------------------------
// [Mod 4.1] naive_div_normalize_3d()
// - Normalizes a 3D accelerometer sample using 3 hardware divisions VDIV.F32
//   norm_s[r] = raw_s[r] / CPBW_MAX_ABS[r] (44x / Event)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void naive_div_normalize_3d(
    const float raw_s[3],
    float norm_s[3]
) {
    norm_s[0] = raw_s[0] / CPBW_MAX_ABS[0];
    norm_s[1] = raw_s[1] / CPBW_MAX_ABS[1];
    norm_s[2] = raw_s[2] / CPBW_MAX_ABS[2];
}

// ----------------------------------------------------------------------------
// [Mod 4.2] naive_nearest_centroid_k50()
// - Scans K=50 centroids in CPBW_CODEBOOK[50][3] to find nearest codeword ID
//   (44x / Event across the tw=44 window)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) uint8_t naive_nearest_centroid_k50(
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
// [Mod 4.3] naive_bincount_histo50()
// - Clears histo_out[50] to 0 and accumulates codeword counts across the
//   entire tw=44 window words[44] into uint8_t histo_out[50] (1x / Event)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void naive_bincount_histo50(
    const uint8_t words[CPBW_TW],
    uint8_t histo_out[CPBW_K]
) {
    for (int k = 0; k < CPBW_K; k++) histo_out[k] = 0;
    for (int t = 0; t < CPBW_TW; t++) {
        histo_out[words[t]]++;
    }
}

// ----------------------------------------------------------------------------
// Stage 4 Complete Modularized Naive Batch BoW Orchestrator: bow_naive_batch_mod()
// Composes [Mod 4.1] (44x) -> [Mod 4.2] (44x) -> [Mod 4.3] (1x)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void bow_naive_batch_mod(
    const float raw_win[CPBW_TW][3],
    uint8_t histo_out[CPBW_K]
) {
    uint8_t words[CPBW_TW];
    for (int t = 0; t < CPBW_TW; t++) {
        float norm_s[3];
        // [Mod 4.1]
        naive_div_normalize_3d(raw_win[t], norm_s);
        // [Mod 4.2]
        words[t] = naive_nearest_centroid_k50(norm_s);
    }
    // [Mod 4.3]
    naive_bincount_histo50(words, histo_out);
}

// Standalone noinline wrappers for unit testing & cycle measurement
__attribute__((noinline))
void ut_naive_mod4_1_div_normalize_3d(const float raw_s[3], float norm_s[3]) {
    naive_div_normalize_3d(raw_s, norm_s);
}

__attribute__((noinline))
uint8_t ut_naive_mod4_2_nearest_centroid_k50(const float norm_s[3]) {
    return naive_nearest_centroid_k50(norm_s);
}

__attribute__((noinline))
void ut_naive_mod4_3_bincount_histo50(
    const uint8_t words[CPBW_TW],
    uint8_t histo_out[CPBW_K]
) {
    naive_bincount_histo50(words, histo_out);
}

#endif // NAIVE_STAGE4_BOW_H
