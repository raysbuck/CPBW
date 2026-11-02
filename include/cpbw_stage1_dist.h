#ifndef CPBW_STAGE1_DIST_H
#define CPBW_STAGE1_DIST_H

#include "cpd_common.h"
#include "cpbw_weights.h"

// ============================================================================
// Stage 1 (Phase 1 Front-End): 2D Sliding Distance Matrix Shift-Reuse &
// Permutation-Invariant Shared Median Bandwidth (Theorem 1 — Eq. 3–5)
// Static .bss State: S_window[10][6] (240B) + D_all[10][10] (400B) = 640 Bytes
// ============================================================================
typedef struct {
    float S_window[10][6]; // 240 Bytes: Y_t = S_window[0..4], Y_tn = S_window[5..9]
    float D_all[10][10];   // 400 Bytes: full 10x10 squared distance matrix
} Symmetric_CPD_State;

static inline void init_symmetric_cpd_state_mod(Symmetric_CPD_State *st, const float norm_stream[][3], int start_t) {
    for (int i = 0; i < 10; i++) {
        int t = start_t + i;
        for (int r = 0; r < 3; r++) {
            st->S_window[i][r]     = norm_stream[t][r];
            st->S_window[i][3 + r] = norm_stream[t + 1][r];
        }
    }
    for (int i = 0; i < 10; i++) {
        st->D_all[i][i] = 0.0f;
        for (int j = i + 1; j < 10; j++) {
            float d2 = 0.0f;
            for (int r = 0; r < 6; r++) {
                float diff = st->S_window[i][r] - st->S_window[j][r];
                d2 += diff * diff;
            }
            st->D_all[i][j] = d2;
            st->D_all[j][i] = d2;
        }
    }
}

// ----------------------------------------------------------------------------
// [Mod 1.1] slide_and_dist_10x10()
// - Shifts 10x6 Hankel delay-embedding window left by 1 sample
// - Reuses interior 9x9 = 81 pairwise distances via diagonal shift D[i][j] = D[i+1][j+1]
// - Computes only 2n - 1 = 9 new 6D squared Euclidean distances (saves 91.0% vs Naive 100)
// - Extracts upper-triangular positive distances pos_dists[0..pos_cnt-1] (45 pairs)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) int slide_and_dist_10x10(
    Symmetric_CPD_State *st,
    const float prev_s[3],
    const float new_s[3],
    float pos_dists[45]
) {
    for (int i = 0; i < 9; i++) {
        for (int r = 0; r < 6; r++) {
            st->S_window[i][r] = st->S_window[i + 1][r];
        }
        for (int j = 0; j < 9; j++) {
            st->D_all[i][j] = st->D_all[i + 1][j + 1];
        }
    }
    for (int r = 0; r < 3; r++) {
        st->S_window[9][r]     = prev_s[r];
        st->S_window[9][3 + r] = new_s[r];
    }
    const float *s_new = st->S_window[9];
    st->D_all[9][9] = 0.0f;
    for (int i = 0; i < 9; i++) {
        const float *s_old = st->S_window[i];
        float d2 = 0.0f;
        for (int r = 0; r < 6; r++) {
            float diff = s_new[r] - s_old[r];
            d2 += diff * diff;
        }
        st->D_all[9][i] = d2;
        st->D_all[i][9] = d2;
    }

    int pos_cnt = 0;
    for (int i = 0; i < 10; i++) {
        for (int j = i + 1; j < 10; j++) {
            float d2 = st->D_all[i][j];
            if (d2 > 0.0f) {
                pos_dists[pos_cnt++] = d2;
            }
        }
    }
    return pos_cnt;
}

// ----------------------------------------------------------------------------
// [Mod 1.2] mod1_2_compute_median_bw()
// - Sorts positive pairwise distances (N=45) in-place via insertion sort
// - Computes shared kernel bandwidth med = sqrtf(0.5f * med_dist) (1x VSQRT.F32)
// - Shared identically by forward pe1(Y_t||Y_tn) and backward pe2(Y_tn||Y_t)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) float mod1_2_compute_median_bw(
    float pos_dists[45],
    int pos_cnt
) {
    float med_dist = compute_median_positive(pos_dists, pos_cnt);
    float med = sqrtf(0.5f * med_dist);
    if (med < 1e-4f) med = 1.0f;
    return med;
}

// ----------------------------------------------------------------------------
// [Mod 1.3] extract_subblocks()
// - Extracts the four 5x5 squared-distance sub-blocks from D_all[10][10]:
//   pe1 uses (D_nu, D_de) = (D_tt, D_tn); pe2 uses (D_nu, D_de) = (D_nn, D_nt)
// ----------------------------------------------------------------------------
static inline __attribute__((always_inline)) void extract_subblocks(
    const float D_all[10][10],
    float D_tt[5][5],
    float D_nn[5][5],
    float D_tn[5][5],
    float D_nt[5][5]
) {
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            D_tt[i][j] = D_all[i][j];
            D_nn[i][j] = D_all[5 + i][5 + j];
            D_tn[i][j] = D_all[i][5 + j];
            D_nt[i][j] = D_all[5 + i][j];
        }
    }
}

// Standalone noinline wrappers for independent unit testing & cycle measurement
__attribute__((noinline))
int ut_mod1_1_slide_and_dist_10x10(
    Symmetric_CPD_State *st,
    const float prev_s[3],
    const float new_s[3],
    float pos_dists[45]
) {
    return slide_and_dist_10x10(st, prev_s, new_s, pos_dists);
}

__attribute__((noinline))
float ut_mod1_2_compute_median_bw(float pos_dists[45], int pos_cnt) {
    return mod1_2_compute_median_bw(pos_dists, pos_cnt);
}

__attribute__((noinline))
void ut_mod1_3_extract_subblocks(
    const float D_all[10][10],
    float D_tt[5][5],
    float D_nn[5][5],
    float D_tn[5][5],
    float D_nt[5][5]
) {
    extract_subblocks(D_all, D_tt, D_nn, D_tn, D_nt);
}

#endif // CPBW_STAGE1_DIST_H
