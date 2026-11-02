#!/usr/bin/env python3
"""
Step 1: Export trained CPBW (BoW + MLP / SVC / RF / KNN) weights, real test windows,
exact MATLAB ground-truth CPD stream (`Avis_H_trip_10.csv` + `A_H_score_10.csv`),
and scaling metadata across (tw, K) into C header `cpbw_weights.h`.
All weights are declared `static const` to reside in MCU Flash (.rodata) with 0 SRAM footprint.
"""
import sys
import os
import csv
import glob
import warnings
import joblib
import numpy as np

warnings.filterwarnings('ignore')
DI_ONLINE_DIR = os.environ.get('DI_ONLINE_DIR', os.path.abspath(os.path.join(os.path.dirname(__file__), '../../DI_Online')))
sys.path.insert(0, DI_ONLINE_DIR)
import sklearn.ensemble
import sklearn.tree._tree as _tree
import sklearn.metrics._dist_metrics as _dm

class DummyTree:
    def __init__(self, *args, **kwargs):
        pass
    def __setstate__(self, state):
        self.state = state

_tree.Tree = DummyTree
if not hasattr(_dm, 'EuclideanDistance'):
    _dm.EuclideanDistance = _dm.EuclideanDistance64

PKL_PATH = DI_ONLINE_DIR + '/models/driver_identification/H_44_50.pkl'
TEST_DIR = DI_ONLINE_DIR + '/data/H_testing'
SCORE_DIR = DI_ONLINE_DIR + '/data/H_scores'
NORM_TRIP10 = os.environ.get('DI_MASTER_DIR', os.path.join(DI_ONLINE_DIR, '../DI_master')) + '/data/H_car/normalized/Avis_H_trip_10.csv'
RAW_TRIP10 = DI_ONLINE_DIR + '/data/H_testing/A_H_trip_10.csv'
SCR_TRIP10 = DI_ONLINE_DIR + '/data/H_scores/A_H_score_10.csv'
SCR15_TRIP10 = os.environ.get('DI_MASTER_DIR', os.path.join(DI_ONLINE_DIR, '../DI_master')) + '/data/H_car/scores/Ax_Ay_Az/window_15s_2_a09/Avis_H_trip_10.csv'
OUT_HEADER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cpbw_weights.h')

print(f"Loading {PKL_PATH} ...")
m = joblib.load(PKL_PATH)

tw = int(m['params']['tw'])
K = int(m['params']['K'])
cpth = float(m['cpth'])
maxAbs = np.array([m['maxAbs']['Ax'], m['maxAbs']['Ay'], m['maxAbs']['Az']], dtype=np.float32)
inv_maxAbs = (1.0 / maxAbs).astype(np.float32)
centers = m['codebook'].cluster.cluster_centers_.astype(np.float32)

mlp = m['models']['MLP']
svc = m['models']['SVC']
rf  = m['models']['RF']
knn = m['models']['KNN']

# Collect all 318 change-point events from H_testing
events_raw = []
events_histo = []
events_true = []
events_mlp_pred = []
events_svc_pred = []
events_rf_pred = []
events_knn_pred = []

def rf_predict_proba_one(x_histo):
    probs = np.zeros(3, dtype=np.float32)
    for t in rf.estimators_:
        nodes = t.tree_.state['nodes']
        vals = t.tree_.state['values']
        idx = 0
        while nodes[idx]['left_child'] != -1:
            feat = nodes[idx]['feature']
            thresh = int(np.floor(nodes[idx]['threshold']))
            if int(x_histo[feat]) <= thresh:
                idx = nodes[idx]['left_child']
            else:
                idx = nodes[idx]['right_child']
        v = vals[idx][0]
        probs += (v / v.sum()).astype(np.float32)
    return int(np.argmax(probs))

for f in sorted(glob.glob(f'{TEST_DIR}/*.csv')):
    base = os.path.basename(f)
    driver, car, _, trip = base.replace('.csv', '').split('_')
    true_label = list(m['le'].classes_).index(driver)
    with open(f) as fp:
        raw = np.array([[float(row['Ax']), float(row['Ay']), float(row['Az'])] for row in csv.DictReader(fp)], dtype=np.float32)
    sf = f'{SCORE_DIR}/{driver}_{car}_score_{trip}.csv'
    with open(sf) as fp:
        scr = np.array([float(row['score']) for row in csv.DictReader(fp)], dtype=np.float32)
    for i in range(tw // 2, len(scr) - tw // 2 + 1):
        if scr[i] >= cpth:
            win_raw = raw[i - tw // 2 : i + tw // 2]
            win_nor = win_raw * inv_maxAbs[None, :]
            dists = ((win_nor[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            words = np.argmin(dists, axis=1)
            histo = np.bincount(words, minlength=K).astype(np.float32)
            events_raw.append(win_raw)
            events_histo.append(histo.astype(np.uint8))
            events_true.append(true_label)
            events_mlp_pred.append(int(mlp.predict(histo.reshape(1, -1))[0]))
            events_svc_pred.append(int(svc.predict(histo.reshape(1, -1))[0]))
            events_rf_pred.append(rf_predict_proba_one(histo))
            events_knn_pred.append(int(knn.predict(histo.reshape(1, -1))[0]))

total_events = len(events_raw)
print(f"Collected {total_events} real test events across H_testing trips.")

# Select 30 evenly spaced events across all 3 drivers for in-MCU verification
N_TEST_EVENTS = 30
sel_idx = np.linspace(0, total_events - 1, N_TEST_EVENTS, dtype=int)

# Extract first 100 samples of Avis_H_trip_10.csv (normalized) and A_H_trip_10.csv (raw)
# along with exact MATLAB ground-truth scores from A_H_score_10.csv (contains 8 CP events!)
STREAM_LEN = 100
with open(NORM_TRIP10) as fp:
    trip10_norm = np.array([[float(r['Ax']), float(r['Ay']), float(r['Az'])] for r in csv.DictReader(fp)], dtype=np.float32)[:STREAM_LEN]
with open(RAW_TRIP10) as fp:
    trip10_raw = np.array([[float(r['Ax']), float(r['Ay']), float(r['Az'])] for r in csv.DictReader(fp)], dtype=np.float32)[:STREAM_LEN]
with open(SCR_TRIP10) as fp:
    trip10_scr5 = np.array([float(r['score']) for r in csv.DictReader(fp)], dtype=np.float32)[:STREAM_LEN]
with open(SCR15_TRIP10) as fp:
    trip10_scr15 = np.array([float(r['score']) for r in csv.DictReader(fp)], dtype=np.float32)[:STREAM_LEN]

def fmt_f32_1d(arr):
    return "{ " + ", ".join(f"{float(x):.8e}f" for x in arr) + " }"

def fmt_f32_2d(arr):
    rows = [fmt_f32_1d(r) for r in arr]
    return "{\n    " + ",\n    ".join(rows) + "\n}"

with open(OUT_HEADER, 'w') as out:
    out.write("#ifndef CPBW_WEIGHTS_H\n#define CPBW_WEIGHTS_H\n\n")
    out.write("#include <stdint.h>\n\n")
    out.write(f"#define CPBW_TW {tw}\n")
    out.write(f"#define CPBW_K {K}\n")
    out.write(f"#define CPBW_CPTH {cpth:.8e}f\n")
    out.write(f"#define NUM_TEST_EVENTS {N_TEST_EVENTS}\n")
    out.write(f"#define STREAM_LEN {STREAM_LEN}\n\n")

    out.write(f"static const float CPBW_MAX_ABS[3] = {fmt_f32_1d(maxAbs)};\n")
    out.write(f"static const float CPBW_INV_MAX_ABS[3] = {fmt_f32_1d(inv_maxAbs)};\n\n")
    out.write(f"static const float CPBW_CODEBOOK[{K}][3] = {fmt_f32_2d(centers)};\n\n")

    # 1. MLP Weights: 50 -> 100 -> 50 -> 10 -> 3
    W1, W2, W3, W4 = [c.astype(np.float32) for c in mlp.coefs_]
    b1, b2, b3, b4 = [b.astype(np.float32) for b in mlp.intercepts_]
    out.write(f"static const float MLP_W1[50][100] = {fmt_f32_2d(W1)};\n")
    out.write(f"static const float MLP_B1[100] = {fmt_f32_1d(b1)};\n")
    out.write(f"static const float MLP_W2[100][50] = {fmt_f32_2d(W2)};\n")
    out.write(f"static const float MLP_B2[50] = {fmt_f32_1d(b2)};\n")
    out.write(f"static const float MLP_W3[50][10] = {fmt_f32_2d(W3)};\n")
    out.write(f"static const float MLP_B3[10] = {fmt_f32_1d(b3)};\n")
    out.write(f"static const float MLP_W4[10][3] = {fmt_f32_2d(W4)};\n")
    out.write(f"static const float MLP_B4[3] = {fmt_f32_1d(b4)};\n\n")

    # 2. SVC Weights
    n_sv = svc.support_vectors_.shape[0]
    sv_u8 = np.round(svc.support_vectors_).astype(np.uint8)
    sv_norm2 = np.sum(sv_u8.astype(np.uint32) ** 2, axis=1).astype(np.uint16)
    dual_coef = svc.dual_coef_.astype(np.float32)
    intercept = svc.intercept_.astype(np.float32)
    n_support = svc.n_support_.astype(np.int32)
    gamma = float(svc._gamma)

    out.write(f"#define SVC_NUM_SV {n_sv}\n")
    out.write(f"#define SVC_GAMMA {gamma:.8e}f\n")
    out.write(f"static const int32_t SVC_N_SUPPORT[3] = {{ {n_support[0]}, {n_support[1]}, {n_support[2]} }};\n")
    out.write(f"static const float SVC_INTERCEPT[3] = {fmt_f32_1d(intercept)};\n")
    out.write(f"static const uint16_t SVC_SV_NORM2[{n_sv}] = {{ " + ", ".join(str(x) for x in sv_norm2) + " };\n")
    out.write(f"static const uint8_t SVC_SV_U8[{n_sv}][50] = {{\n")
    for r in sv_u8:
        out.write("    { " + ", ".join(str(int(x)) for x in r) + " },\n")
    out.write("};\n")
    out.write(f"static const float SVC_DUAL_COEF[2][{n_sv}] = {fmt_f32_2d(dual_coef)};\n\n")

    # 3. Random Forest Compact Nodes
    out.write("#define RF_NUM_TREES 200\n")
    out.write("typedef struct {\n    int16_t left;\n    int16_t right;\n    uint8_t feat;\n    uint8_t thresh;\n    uint8_t p0;\n    uint8_t p1;\n} RF_Node;\n\n")

    tree_offsets = []
    all_nodes_str = []
    cur_off = 0
    for t in rf.estimators_:
        tree_offsets.append(cur_off)
        nodes = t.tree_.state['nodes']
        vals = t.tree_.state['values']
        cur_off += len(nodes)
        for idx in range(len(nodes)):
            lc = int(nodes[idx]['left_child'])
            rc = int(nodes[idx]['right_child'])
            ft = int(nodes[idx]['feature']) if lc != -1 else 0
            th = int(np.clip(np.floor(nodes[idx]['threshold']), 0, 255)) if lc != -1 else 0
            v = vals[idx][0]
            s = float(v.sum())
            p0 = int(np.round(255.0 * v[0] / s)) if s > 0 else 0
            p1 = int(np.round(255.0 * v[1] / s)) if s > 0 else 0
            if p0 + p1 > 255:
                p1 = 255 - p0
            all_nodes_str.append(f"{{ {lc}, {rc}, {ft}, {th}, {p0}, {p1} }}")

    out.write(f"#define RF_TOTAL_NODES {cur_off}\n")
    out.write("static const uint32_t RF_TREE_OFFSETS[200] = { " + ", ".join(str(x) for x in tree_offsets) + " };\n")
    out.write(f"static const RF_Node RF_NODES[{cur_off}] = {{\n    ")
    for i in range(0, len(all_nodes_str), 6):
        out.write(", ".join(all_nodes_str[i:i+6]) + ",\n    ")
    out.write("\n};\n\n")

    # 4. KNN Training Set (1578 x 50 uint8)
    knn_X = np.round(knn._fit_X).astype(np.uint8)
    knn_y = knn._y.astype(np.uint8)
    n_knn = knn_X.shape[0]
    out.write(f"#define KNN_NUM_TRAIN {n_knn}\n")
    out.write(f"static const uint8_t KNN_Y_U8[{n_knn}] = {{ " + ", ".join(str(int(x)) for x in knn_y) + " };\n")
    out.write(f"static const uint8_t KNN_X_U8[{n_knn}][50] = {{\n")
    for r in knn_X:
        out.write("    { " + ", ".join(str(int(x)) for x in r) + " },\n")
    out.write("};\n\n")

    # 5. Test Events
    out.write(f"static const float TEST_EVENTS_RAW[{N_TEST_EVENTS}][{tw}][3] = {{\n")
    for idx in sel_idx:
        out.write("  {\n")
        for row in events_raw[idx]:
            out.write(f"    {{ {row[0]:.8e}f, {row[1]:.8e}f, {row[2]:.8e}f }},\n")
        out.write("  },\n")
    out.write("};\n\n")

    out.write(f"static const uint8_t TEST_EVENTS_HISTO[{N_TEST_EVENTS}][{K}] = {{\n")
    for idx in sel_idx:
        out.write("    { " + ", ".join(str(int(x)) for x in events_histo[idx]) + " },\n")
    out.write("};\n\n")

    out.write(f"static const uint8_t TEST_EVENTS_TRUE[{N_TEST_EVENTS}] = {{ " + ", ".join(str(events_true[i]) for i in sel_idx) + " };\n")
    out.write(f"static const uint8_t TEST_EXPECTED_MLP[{N_TEST_EVENTS}] = {{ " + ", ".join(str(events_mlp_pred[i]) for i in sel_idx) + " };\n")
    out.write(f"static const uint8_t TEST_EXPECTED_SVC[{N_TEST_EVENTS}] = {{ " + ", ".join(str(events_svc_pred[i]) for i in sel_idx) + " };\n")
    out.write(f"static const uint8_t TEST_EXPECTED_RF[{N_TEST_EVENTS}] = {{ " + ", ".join(str(events_rf_pred[i]) for i in sel_idx) + " };\n")
    out.write(f"static const uint8_t TEST_EXPECTED_KNN[{N_TEST_EVENTS}] = {{ " + ", ".join(str(events_knn_pred[i]) for i in sel_idx) + " };\n\n")

    # 6. Continuous Real Driving Stream (100 samples of A_H_trip_10 / Avis_H_trip_10) + Exact MATLAB H_scores
    out.write(f"static const float TEST_STREAM_NORM[{STREAM_LEN}][3] = {fmt_f32_2d(trip10_norm)};\n\n")
    out.write(f"static const float TEST_STREAM_RAW[{STREAM_LEN}][3] = {fmt_f32_2d(trip10_raw)};\n\n")
    out.write(f"static const float TEST_STREAM_MATLAB_SCORE5[{STREAM_LEN}] = {fmt_f32_1d(trip10_scr5)};\n\n")
    out.write(f"static const float TEST_STREAM_MATLAB_SCORE15[{STREAM_LEN}] = {fmt_f32_1d(trip10_scr15)};\n\n")

    out.write("#endif // CPBW_WEIGHTS_H\n")

print(f"Successfully generated {OUT_HEADER} ({os.path.getsize(OUT_HEADER) / 1024:.1f} KB)")
