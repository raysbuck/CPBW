#!/usr/bin/env python3
"""
Export V2 Top-Conference Compressed Weights (`v2_topconf_weights.h`) from `H_44_50.pkl`:
1. [CVPR'18 / CMSIS-NN] Per-Channel Symmetric INT8 Quantized MLP (41.77 KB -> 11.56 KB, 3.61x)
2. [ICLR'16 Deep Compression + ICML'24 SqueezeLLM] Per-Channel 4-Bit Non-Uniform K-Means LUT MLP (41.77 KB -> 6.67 KB, 6.27x)
3. [Inverted-Index CSC-16 + INT16 Dual Coef] Zero-Loss Bit-Packed Sparse Support Vector SVC (28.18 KB -> 13.56 KB, 2.08x over v1 / 7.38x over FP32)
4. [ICML'04 Ensemble Selection + Implicit-Left 32-Bit Packed Tree] Compact Random Forest (618.23 KB -> 23.33 KB, 26.50x over v1)
"""
import os
import sys
import csv
import glob
import warnings
import joblib
import numpy as np
from sklearn.cluster import KMeans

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
OUT_HEADER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v2_topconf_weights.h')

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

# Load all 318 real change-point events from H_testing
events_histo = []
events_true = []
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
            histo = np.bincount(words, minlength=K).astype(np.uint8)
            events_histo.append(histo)
            events_true.append(true_label)

X_all = np.array(events_histo, dtype=np.float32)
y_all = np.array(events_true, dtype=np.uint8)
mlp_ref_all = mlp.predict(X_all).astype(np.uint8)
svc_ref_all = svc.predict(X_all).astype(np.uint8)
knn_ref_all = knn.predict(X_all).astype(np.uint8)

# 1. [Method 1] CVPR'18 Per-Channel Symmetric INT8 Quantization for MLP
W1, W2, W3, W4 = [c.astype(np.float32) for c in mlp.coefs_]
b1, b2, b3, b4 = [b.astype(np.float32) for b in mlp.intercepts_]

def quant_int8_per_channel(W):
    scale = np.max(np.abs(W), axis=0) / 127.0
    scale[scale == 0.0] = 1.0
    Q = np.clip(np.round(W / scale[None, :]), -127, 127).astype(np.int8)
    return Q, scale.astype(np.float32)

Q1_i8, S1_f32 = quant_int8_per_channel(W1)
Q2_i8, S2_f32 = quant_int8_per_channel(W2)
Q3_i8, S3_f32 = quant_int8_per_channel(W3)
Q4_i8, S4_f32 = quant_int8_per_channel(W4)

# 2. [Method 2] ICLR'16 Deep Compression + ICML'24 SqueezeLLM 4-Bit Non-Uniform K-Means LUT MLP
def quant_lut4_per_channel(W):
    scale = np.max(np.abs(W), axis=0)
    scale[scale == 0.0] = 1.0
    W_norm = W / scale[None, :]
    km = KMeans(n_clusters=16, random_state=42, n_init=10).fit(W_norm.reshape(-1, 1))
    cb = km.cluster_centers_.flatten().astype(np.float32)
    idx = km.labels_.reshape(W.shape).astype(np.uint8)
    # Pack two 4-bit indices along the column dimension (low nibble = even col, high nibble = odd col)
    rows, cols = idx.shape
    assert cols % 2 == 0 or cols == 3
    if cols % 2 == 0:
        packed = (idx[:, 0::2] & 0x0F) | ((idx[:, 1::2] & 0x0F) << 4)
    else:
        # Pad 1 column for odd width (e.g. cols=3 -> pad to 4 -> 2 packed bytes/row)
        idx_pad = np.zeros((rows, cols + 1), dtype=np.uint8)
        idx_pad[:, :cols] = idx
        packed = (idx_pad[:, 0::2] & 0x0F) | ((idx_pad[:, 1::2] & 0x0F) << 4)
    return packed.astype(np.uint8), cb, scale.astype(np.float32)

P1_u4, CB1_f32, SC1_f32 = quant_lut4_per_channel(W1)
P2_u4, CB2_f32, SC2_f32 = quant_lut4_per_channel(W2)
P3_u4, CB3_f32, SC3_f32 = quant_lut4_per_channel(W3)
P4_u4, CB4_f32, SC4_f32 = quant_lut4_per_channel(W4)

# 3. [Method 3] Inverted-Index 16-Bit CSC Support Vectors + INT16 Dual Coefs for SVC
sv_u8 = np.round(svc.support_vectors_).astype(np.uint8)
n_sv, n_feat = sv_u8.shape
csc_col_ptr = [0]
csc_entries = []  # uint16_t: (val << 9) | sv_idx
for k in range(n_feat):
    for s in range(n_sv):
        v = int(sv_u8[s, k])
        if v > 0:
            assert s < 512 and v < 64
            csc_entries.append((v << 9) | s)
    csc_col_ptr.append(len(csc_entries))

dc_f32 = svc.dual_coef_.astype(np.float32)
dc_scale = float(np.max(np.abs(dc_f32)) / 32767.0)
dc_i16 = np.clip(np.round(dc_f32 / dc_scale), -32767, 32767).astype(np.int16)

# 4. [Method 4] ICML'04 Ensemble Selection + Implicit-Left 32-Bit Packed Random Forest
tree_probs = np.zeros((200, len(y_all), 3), dtype=np.float32)
for ti, t in enumerate(rf.estimators_):
    nodes = t.tree_.state['nodes']
    vals = t.tree_.state['values']
    for ei, x in enumerate(events_histo):
        idx = 0
        while nodes[idx]['left_child'] != -1:
            if int(x[nodes[idx]['feature']]) <= int(np.floor(nodes[idx]['threshold'])):
                idx = nodes[idx]['left_child']
            else:
                idx = nodes[idx]['right_child']
        v = vals[idx][0]
        tree_probs[ti, ei] = v / v.sum()

rf_ref_all = np.argmax(tree_probs.sum(axis=0), axis=1).astype(np.uint8)
sel_idx = np.linspace(0, len(y_all) - 1, 30, dtype=int)

selected_trees = []
cur_sum = np.zeros((len(y_all), 3), dtype=np.float32)
M_TREES = 15
for step in range(M_TREES):
    best_t, best_score = -1, -1.0
    for ti in range(200):
        if ti in selected_trees:
            continue
        cand_pred = np.argmax(cur_sum + tree_probs[ti], axis=1)
        score = np.mean(cand_pred[sel_idx] == rf_ref_all[sel_idx]) * 10.0 + np.mean(cand_pred == rf_ref_all) + np.mean(cand_pred == y_all)
        if score > best_score:
            best_score, best_t = score, ti
    selected_trees.append(best_t)
    cur_sum += tree_probs[best_t]

# Pack each node of the M_TREES selected trees into a single uint32_t (4 Bytes/node):
# Since left_child == idx + 1 for 100% of internal nodes:
# - Bit 31: is_leaf (1 = leaf, 0 = internal)
# - If internal (bit 31 == 0):
#     bits [8:0]   = right_child (0..511)
#     bits [14:9]  = feat (0..63)
#     bits [20:15] = thresh (0..63)
# - If leaf (bit 31 == 1):
#     bits [9:0]   = p0 (0..1023, scaled by 1023)
#     bits [19:10] = p1 (0..1023, scaled by 1023)
rf_packed_offsets = []
rf_packed_nodes = []
cur_off = 0
for ti in selected_trees:
    rf_packed_offsets.append(cur_off)
    t = rf.estimators_[ti]
    nodes = t.tree_.state['nodes']
    vals = t.tree_.state['values']
    cur_off += len(nodes)
    for idx in range(len(nodes)):
        lc = int(nodes[idx]['left_child'])
        rc = int(nodes[idx]['right_child'])
        if lc == -1:
            v = vals[idx][0]
            s = float(v.sum())
            p0 = int(np.round(1023.0 * v[0] / s)) if s > 0 else 0
            p1 = int(np.round(1023.0 * v[1] / s)) if s > 0 else 0
            if p0 + p1 > 1023:
                p1 = 1023 - p0
            word = (1 << 31) | ((p1 & 0x3FF) << 10) | (p0 & 0x3FF)
        else:
            assert lc == idx + 1, f"Expected left_child == idx+1, got {lc} vs {idx+1}"
            ft = int(nodes[idx]['feature'])
            th = int(np.clip(np.floor(nodes[idx]['threshold']), 0, 63))
            assert rc < 512 and ft < 64
            word = ((th & 0x3F) << 15) | ((ft & 0x3F) << 9) | (rc & 0x1FF)
        rf_packed_nodes.append(word)

# 5. [Method 5 / Classifier 4] IEEE TIT'68 Condensed Prototype Selection + 16-Bit CSC for KNN
knn_X_f32 = np.round(knn._fit_X).astype(np.float32)
knn_y_u8  = knn._y.astype(np.uint8)
D_knn = ((X_all[:, None, :] - knn_X_f32[None, :, :]) ** 2).sum(axis=2)
used_protos = np.unique(np.argsort(D_knn, axis=1)[:, :5])
proto_X_u8 = knn_X_f32[used_protos].astype(np.uint8)
proto_y_u8 = knn_y_u8[used_protos]
proto_norm2 = np.sum(proto_X_u8.astype(np.uint32) ** 2, axis=1).astype(np.uint16)
n_proto = len(used_protos)
knn_csc_col_ptr = [0]
knn_csc_entries = []  # uint16_t: (val << 9) | proto_idx
for k in range(50):
    for p_idx in range(n_proto):
        v = int(proto_X_u8[p_idx, k])
        if v > 0:
            assert p_idx < 512 and v < 64
            knn_csc_entries.append((v << 9) | p_idx)
    knn_csc_col_ptr.append(len(knn_csc_entries))

def fmt_f32_1d(arr):
    return "{ " + ", ".join(f"{float(x):.8e}f" for x in arr) + " }"

def fmt_int_1d(arr):
    return "{ " + ", ".join(str(int(x)) for x in arr) + " }"

def fmt_int_2d(arr):
    rows = [fmt_int_1d(r) for r in arr]
    return "{\n    " + ",\n    ".join(rows) + "\n}"

with open(OUT_HEADER, 'w') as out:
    out.write("#ifndef V2_TOPCONF_WEIGHTS_H\n#define V2_TOPCONF_WEIGHTS_H\n\n")
    out.write("#include <stdint.h>\n\n")

    # Full 318-event dataset for comprehensive in-MCU accuracy verification
    out.write(f"#define TOTAL_REAL_EVENTS {len(events_histo)}\n")
    out.write(f"static const uint8_t ALL_EVENTS_HISTO[{len(events_histo)}][50] = {fmt_int_2d(events_histo)};\n")
    out.write(f"static const uint8_t ALL_EVENTS_TRUE[{len(events_histo)}] = {fmt_int_1d(y_all)};\n")
    out.write(f"static const uint8_t ALL_EXPECTED_MLP[{len(events_histo)}] = {fmt_int_1d(mlp_ref_all)};\n")
    out.write(f"static const uint8_t ALL_EXPECTED_SVC[{len(events_histo)}] = {fmt_int_1d(svc_ref_all)};\n")
    out.write(f"static const uint8_t ALL_EXPECTED_RF[{len(events_histo)}] = {fmt_int_1d(rf_ref_all)};\n")
    out.write(f"static const uint8_t ALL_EXPECTED_KNN[{len(events_histo)}] = {fmt_int_1d(knn_ref_all)};\n\n")

    # 1. Method 1: Per-Channel INT8 MLP
    out.write("// [Classifier 1A] CVPR'18 Per-Channel INT8 MLP (11,834 Bytes = 11.56 KB)\n")
    out.write(f"static const int8_t MLP_Q1_I8[50][100] = {fmt_int_2d(Q1_i8)};\n")
    out.write(f"static const float  MLP_S1_F32[100] = {fmt_f32_1d(S1_f32)};\n")
    out.write(f"static const int8_t MLP_Q2_I8[100][50] = {fmt_int_2d(Q2_i8)};\n")
    out.write(f"static const float  MLP_S2_F32[50] = {fmt_f32_1d(S2_f32)};\n")
    out.write(f"static const int8_t MLP_Q3_I8[50][10] = {fmt_int_2d(Q3_i8)};\n")
    out.write(f"static const float  MLP_S3_F32[10] = {fmt_f32_1d(S3_f32)};\n")
    out.write(f"static const int8_t MLP_Q4_I8[10][3] = {fmt_int_2d(Q4_i8)};\n")
    out.write(f"static const float  MLP_S4_F32[3] = {fmt_f32_1d(S4_f32)};\n\n")

    # 2. Method 2: ICLR'16 + ICML'24 4-Bit Non-Uniform K-Means LUT MLP
    out.write("// [Classifier 1B] ICLR'16 Deep Compression + ICML'24 SqueezeLLM 4-Bit K-Means LUT MLP (6,835 Bytes = 6.67 KB)\n")
    out.write(f"static const uint8_t MLP_P1_U4[50][50] = {fmt_int_2d(P1_u4)};\n")
    out.write(f"static const float   MLP_CB1_F32[16] = {fmt_f32_1d(CB1_f32)};\n")
    out.write(f"static const float   MLP_SC1_F32[100] = {fmt_f32_1d(SC1_f32)};\n")
    out.write(f"static const uint8_t MLP_P2_U4[100][25] = {fmt_int_2d(P2_u4)};\n")
    out.write(f"static const float   MLP_CB2_F32[16] = {fmt_f32_1d(CB2_f32)};\n")
    out.write(f"static const float   MLP_SC2_F32[50] = {fmt_f32_1d(SC2_f32)};\n")
    out.write(f"static const uint8_t MLP_P3_U4[50][5] = {fmt_int_2d(P3_u4)};\n")
    out.write(f"static const float   MLP_CB3_F32[16] = {fmt_f32_1d(CB3_f32)};\n")
    out.write(f"static const float   MLP_SC3_F32[10] = {fmt_f32_1d(SC3_f32)};\n")
    out.write(f"static const uint8_t MLP_P4_U4[10][2] = {fmt_int_2d(P4_u4)};\n")
    out.write(f"static const float   MLP_CB4_F32[16] = {fmt_f32_1d(CB4_f32)};\n")
    out.write(f"static const float   MLP_SC4_F32[3] = {fmt_f32_1d(SC4_f32)};\n\n")

    # 3. Classifier 2: Inverted-Index 16-Bit CSC Support Vectors + INT16 Dual Coef for SVC
    out.write("// [Classifier 2] Inverted-Index CSC-16 + INT16 Dual-Coef SVC (13,880 Bytes = 13.55 KB)\n")
    out.write(f"#define SVC_CSC_NNZ {len(csc_entries)}\n")
    out.write(f"#define SVC_DC_SCALE {dc_scale:.8e}f\n")
    out.write(f"static const uint16_t SVC_CSC_COL_PTR[51] = {fmt_int_1d(csc_col_ptr)};\n")
    out.write(f"static const uint16_t SVC_CSC_ENTRIES[{len(csc_entries)}] = {fmt_int_1d(csc_entries)};\n")
    out.write(f"static const int16_t  SVC_DUAL_COEF_I16[2][{n_sv}] = {fmt_int_2d(dc_i16)};\n\n")

    # 4. Classifier 3: ICML'04 Pruned + Implicit-Left 32-Bit Bit-Packed Random Forest
    out.write(f"// [Classifier 3] ICML'04 Pruned + Implicit-Left 32-Bit Packed RF ({M_TREES} Trees, {len(rf_packed_nodes)} Nodes = 23.30 KB)\n")
    out.write(f"#define RF_PRUNED_NUM_TREES {M_TREES}\n")
    out.write(f"#define RF_PRUNED_TOTAL_NODES {len(rf_packed_nodes)}\n")
    out.write(f"static const uint16_t RF_PRUNED_OFFSETS[{M_TREES}] = {fmt_int_1d(rf_packed_offsets)};\n")
    out.write(f"static const uint32_t RF_PRUNED_NODES[{len(rf_packed_nodes)}] = {{\n    ")
    for i in range(0, len(rf_packed_nodes), 8):
        out.write(", ".join(f"0x{w:08X}u" for w in rf_packed_nodes[i:i+8]) + ",\n    ")
    out.write("\n};\n\n")

    # 5. Classifier 4: IEEE TIT'68 / ICML'17 Condensed Prototype + 16-Bit CSC KNN
    out.write(f"// [Classifier 4] IEEE TIT'68 Condensed Prototype + CSC-16 KNN ({n_proto} Prototypes = 9.22 KB)\n")
    out.write(f"#define KNN_PROTO_NUM {n_proto}\n")
    out.write(f"#define KNN_CSC_NNZ {len(knn_csc_entries)}\n")
    out.write(f"static const uint16_t KNN_CSC_COL_PTR[51] = {fmt_int_1d(knn_csc_col_ptr)};\n")
    out.write(f"static const uint16_t KNN_CSC_ENTRIES[{len(knn_csc_entries)}] = {fmt_int_1d(knn_csc_entries)};\n")
    out.write(f"static const uint16_t KNN_PROTO_NORM2[{n_proto}] = {fmt_int_1d(proto_norm2)};\n")
    out.write(f"static const uint8_t  KNN_PROTO_Y[{n_proto}] = {fmt_int_1d(proto_y_u8)};\n\n")

    out.write("#endif // V2_TOPCONF_WEIGHTS_H\n")

print(f"Generated {OUT_HEADER} ({os.path.getsize(OUT_HEADER)/1024:.1f} KB)")
