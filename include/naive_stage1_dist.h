#ifndef NAIVE_STAGE1_DIST_H
#define NAIVE_STAGE1_DIST_H

#include "cpd_common.h"
#include "cpbw_weights.h"

// ============================================================================
// Stage 1 (Phase 1 Front-End — Pure Naive Modularized):
// Hankel Delay-Embedding Window Extraction, Full 45-Pair Distance Recomputation,
// and Bubble-Sort Median Bandwidth Estimation (3 Independent Submodules)
// ============================================================================

// ----------------------------------------------------------------------------
// [Mod 1.1] naive_extract_hankel_5x6()
// - Extracts forward window Y_t[5][6] and backward window Y_tn[5][6] directly
//   from the normalized 3-axis accelerometer stream at time step start_t (1x / Step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void naive_extract_hankel_5x6(
    const float norm_stream[][3],
    int start_t,
    float Y_t[5][6],
    float Y_tn[5][6]
) {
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
}

// ----------------------------------------------------------------------------
// [Mod 1.2] naive_pairwise_dist_10x10()
// - Concatenates xMed = [x_nu; x_de] (10x6) and recomputes all 45 upper-triangular
//   6D squared Euclidean distances from scratch (2x / Step: once for pe1, once for pe2)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int naive_pairwise_dist_10x10(
    const float x_nu[5][6],
    const float x_de[5][6],
    float pos_dists[45]
) {
    float xMed[10][6];
    for (int i = 0; i < 5; i++) {
        for (int r = 0; r < 6; r++) {
            xMed[i][r]     = x_nu[i][r];
            xMed[5 + i][r] = x_de[i][r];
        }
    }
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
    return pos_cnt;
}

// ----------------------------------------------------------------------------
// [Mod 1.3] naive_bubble_sort_median_bw()
// - Sorts positive pairwise distances via standard O(N^2) Bubble Sort and
//   evaluates Gaussian kernel bandwidth med = sqrtf(0.5f * med_dist) (2x / Step)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float naive_bubble_sort_median_bw(
    float pos_dists[45],
    int pos_cnt
) {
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
    return med;
}

// Standalone noinline wrappers for unit testing & cycle measurement
__attribute__((noinline))
void ut_naive_mod1_1_extract_hankel(
    const float norm_stream[][3],
    int start_t,
    float Y_t[5][6],
    float Y_tn[5][6]
) {
    naive_extract_hankel_5x6(norm_stream, start_t, Y_t, Y_tn);
}

__attribute__((noinline))
int ut_naive_mod1_2_pairwise_dist(
    const float x_nu[5][6],
    const float x_de[5][6],
    float pos_dists[45]
) {
    return naive_pairwise_dist_10x10(x_nu, x_de, pos_dists);
}

__attribute__((noinline))
float ut_naive_mod1_3_bubble_median(float pos_dists[45], int pos_cnt) {
    return naive_bubble_sort_median_bw(pos_dists, pos_cnt);
}

#endif // NAIVE_STAGE1_DIST_H
