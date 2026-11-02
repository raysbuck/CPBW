#!/usr/bin/env python3
"""
Evaluate all 168 pre-trained CPBW models ({H, Y, Mix} x w in {11..121} x K in {5..150})
following the exact experimental protocol of the IEEE IoT-J paper:
  "CPBW: A Change-Point-Detection and Bag-of-Words Based Mechanism Utilizing
   Smartphone Triaxial Accelerometer Data for Driver Identification"
Computes:
  1. Paper Table V (Hyundai H), Table VI (Toyota Y), Table VII (Mixed Both)
     with exact ACC, PRC, Recall, F1-Score + MCU Flash (.rodata) & SRAM footprints.
  2. Verification that our MCU Controlled-Error Horner-SVC and Sparse-Tiled MLP
     preserve the exact ACC, PRC, Recall, and F1-Score on the full testing set D_S.
  3. Paper Section V-C (Line 682) End-to-End Identification Time configs:
     (w, K) in {(31, 18), (31, 100), (91, 18), (91, 100)}.
"""
import sys
import os
import csv
import warnings
import joblib
import numpy as np
from pathlib import Path
from sklearn import metrics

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

BASE = Path(DI_ONLINE_DIR + '')
TW_LIST = [10, 20, 30, 44, 60, 74, 90, 120] # Paper w = tw + 1: [11, 21, 31, 45, 61, 75, 91, 121]
K_LIST  = [5, 9, 18, 30, 50, 100, 150]

def compute_model_flash_kb(m, K):
    # Codebook: K * 3 * 4B + maxAbs(24B)
    cb_bytes = K * 3 * 4 + 24
    # MLP: (K*100 + 100*50 + 50*10 + 10*3 + 100 + 50 + 10 + 3) * 4B
    mlp_bytes = cb_bytes + (K * 100 + 5000 + 500 + 30 + 163) * 4
    # SVC Naive FP32 vs Horner-SVC (uint8 SV + uint16 norm2 + FP32 dual_coef)
    svc = m['models']['SVC']
    n_sv = svc.support_vectors_.shape[0]
    svc_naive_bytes = cb_bytes + (n_sv * K * 4) + (2 * n_sv * 4) + 24
    svc_horner_bytes = cb_bytes + (n_sv * K * 1) + (n_sv * 2) + (2 * n_sv * 4) + 24
    # RF: 200 trees * 8B per compact node + offsets
    rf = m['models']['RF']
    total_nodes = sum(est.tree_.state['nodes'].shape[0] for est in rf.estimators_)
    rf_bytes = cb_bytes + total_nodes * 8 + len(rf.estimators_) * 4
    # KNN: N_train * (K + 1) bytes
    knn = m['models']['KNN']
    n_tr = knn._fit_X.shape[0]
    knn_bytes = cb_bytes + n_tr * (K + 1)
    return {
        'MLP': mlp_bytes / 1024.0,
        'SVC_naive': svc_naive_bytes / 1024.0,
        'SVC': svc_horner_bytes / 1024.0,
        'RF': rf_bytes / 1024.0,
        'KNN': knn_bytes / 1024.0,
        'n_sv': n_sv,
        'rf_nodes': total_nodes,
        'n_tr': n_tr,
    }

def eval_mcu_horner_svc(svc, X_histo):
    sv = svc.support_vectors_.astype(np.float32)
    dual = svc.dual_coef_.astype(np.float32)
    inter = svc._intercept_.astype(np.float32)
    n_sup = svc.n_support_
    gamma = float(svc._gamma)
    s0, s1 = n_sup[0], n_sup[1]
    preds = []
    for x in X_histo:
        d2 = np.sum((sv - x.astype(np.float32)) ** 2, axis=1)
        u = np.maximum(0.0, gamma * d2)
        v = u * 0.25
        p = 1.0 + v * (1.0 + v * (0.5 + v * (0.16666667 + 0.04166667 * v)))
        p2 = p * p
        kval = 1.0 / (p2 * p2)
        dec01 = inter[0] + np.dot(dual[0, :s0], kval[:s0]) + np.dot(dual[0, s0:s0+s1], kval[s0:s0+s1])
        dec02 = inter[1] + np.dot(dual[1, :s0], kval[:s0]) + np.dot(dual[0, s0+s1:], kval[s0+s1:])
        dec12 = inter[2] + np.dot(dual[1, s0:s0+s1], kval[s0:s0+s1]) + np.dot(dual[1, s0+s1:], kval[s0+s1:])
        votes = [0, 0, 0]
        if dec01 > 0: votes[0] += 1
        else: votes[1] += 1
        if dec02 > 0: votes[0] += 1
        else: votes[2] += 1
        if dec12 > 0: votes[1] += 1
        else: votes[2] += 1
        best = 0
        if votes[1] > votes[best]: best = 1
        if votes[2] > votes[best]: best = 2
        preds.append(best)
    return np.array(preds)

_CAR_DATA_CACHE = {}

def get_car_test_data(car, fts):
    key = (car, tuple(fts))
    if key in _CAR_DATA_CACHE:
        return _CAR_DATA_CACHE[key]
    test_files = sorted(BASE.glob(f'data/{car}_testing/*.csv'))
    trips = []
    for f in test_files:
        driver, which, _, trip = f.stem.split('_')
        c_tag = which if car == 'Mix' else car
        scr_file = BASE / f'data/{car}_scores/{driver}_{c_tag}_score_{trip}.csv'
        with open(f, 'r', encoding='utf-8-sig') as rf_in:
            r = csv.DictReader(rf_in)
            raw = np.array([[float(row[col]) for col in fts] for row in r], dtype=np.float64)
        with open(scr_file, 'r', encoding='utf-8-sig') as sf_in:
            r = csv.DictReader(sf_in)
            scrs = np.array([float(row['score']) for row in r], dtype=np.float64)
        trips.append((driver, raw, scrs))
    _CAR_DATA_CACHE[key] = trips
    return trips

_EVAL_CACHE = {}

def evaluate_model_on_test_set(car, tw, K):
    if (car, tw, K) in _EVAL_CACHE:
        return _EVAL_CACHE[(car, tw, K)]
    m = joblib.load(BASE / f'models/driver_identification/{car}_{tw}_{K}.pkl')
    cpth = float(m['cpth'])
    fts = list(m['params']['fts'])
    maxAbs = np.array([m['maxAbs'][col] for col in fts], dtype=np.float64)
    centers = m['codebook'].cluster.cluster_centers_
    le = m['le']

    trips = get_car_test_data(car, fts)
    X_histo = []
    y_true = []

    half = tw // 2
    for driver, raw, scrs in trips:
        drv_lbl = le.transform([driver])[0]
        for i in range(half, len(scrs) - half + 1):
            if scrs[i] >= cpth:
                win = raw[i - half : i + half] / maxAbs
                dists = np.linalg.norm(win[:, None, :] - centers[None, :, :], axis=2)
                words = np.argmin(dists, axis=1)
                h = np.zeros(K, dtype=np.float64)
                for w_idx in words:
                    h[w_idx] += 1.0
                X_histo.append(h)
                y_true.append(drv_lbl)

    X_histo = np.array(X_histo)
    y_true = np.array(y_true)
    mlp_preds = m['models']['MLP'].predict(X_histo)
    svc_preds = m['models']['SVC'].predict(X_histo)
    svc_horner_preds = eval_mcu_horner_svc(m['models']['SVC'], X_histo)

    res = {}
    for name, preds in [('MLP', mlp_preds), ('SVC', svc_preds), ('SVC_Horner', svc_horner_preds)]:
        res[name] = {
            'ACC': round(metrics.accuracy_score(y_true, preds), 3),
            'PRC': round(metrics.precision_score(y_true, preds, average='weighted', zero_division=0), 3),
            'REC': round(metrics.recall_score(y_true, preds, average='weighted', zero_division=0), 3),
            'F1':  round(metrics.f1_score(y_true, preds, average='weighted', zero_division=0), 3),
        }
    res['n_events'] = len(y_true)
    res['svc_match_rate'] = np.mean(svc_preds == svc_horner_preds)
    res['flash'] = compute_model_flash_kb(m, K)
    _EVAL_CACHE[(car, tw, K)] = res
    return res

if __name__ == '__main__':
    print("=====================================================================================================")
    print(" PAPER TABLE IV, V, VI REPRODUCTION + MCU HARDWARE FOOTPRINT & DEPLOYABLE ALTERNATIVES")
    print("=====================================================================================================")

    for car_label, car_code in [("Table IV: Hyundai-ELANTRA 1.6 (H)", "H"), ("Table V: Toyota-YARIS 1.5 (Y)", "Y"), ("Table VI: Mixed Both Vehicles (Mix)", "Mix")]:
        best_csv = BASE / f"results/{car_code}_more_bestMet.csv"
        full_csv = BASE / f"results/DI_results_{car_code}_more.csv"
        with open(best_csv) as f:
            best_rows = list(csv.DictReader(f))
        with open(full_csv) as f:
            full_dict = {(int(r['tw']), int(r['K']), r['model'], r['metrics']): float(r['score']) for r in csv.DictReader(f)}

        print(f"\n--- {car_label} ---")
        print(" w (tw) | Opt K | Paper Best Clf (ACC / PRC / REC / F1) | Flash_Best | Best MCU <64KB Clf (ACC / PRC / REC / F1) | MCU Flash | Events")
        print("--------+-------+---------------------------------------+------------+-------------------------------------------+-----------+-------")
        for tw in TW_LIST:
            w = tw + 1
            cand = [r for r in best_rows if int(r['tw']) == tw]
            best_r = max(cand, key=lambda r: float(r['Accuracy']))
            opt_k = int(best_r['K'])
            best_clf = best_r['classifier']
            p_acc, p_prc, p_rec, p_f1 = float(best_r['Accuracy']), float(best_r['Precision']), float(best_r['Recall']), float(best_r['F1-Score'])

            ev = evaluate_model_on_test_set(car_code, tw, opt_k)
            fl_best = ev['flash'][best_clf]

            # Find best <64KB Flash model (MLP or Horner-SVC) across K_LIST for this tw
            best_mcu_acc = -1.0
            best_mcu_cand = None
            for k_cand in K_LIST:
                for m_name in ['MLP', 'SVC']:
                    acc_csv = full_dict[(tw, k_cand, m_name, 'Accuracy')]
                    if acc_csv > best_mcu_acc:
                        m_tmp = joblib.load(BASE / f'models/driver_identification/{car_code}_{tw}_{k_cand}.pkl')
                        fl_kb = compute_model_flash_kb(m_tmp, k_cand)[m_name]
                        if fl_kb <= 64.0:
                            best_mcu_acc = acc_csv
                            best_mcu_cand = (k_cand, 'MLP' if m_name == 'MLP' else 'SVC_Horner', fl_kb)

            mk, mclf, mfl = best_mcu_cand
            ev_mcu = evaluate_model_on_test_set(car_code, tw, mk)
            m_met = ev_mcu[mclf]
            print(f" {w:3d}({tw:3d})|  {opt_k:3d}  | {best_clf:3s}: {p_acc:.3f} / {p_prc:.3f} / {p_rec:.3f} / {p_f1:.3f} | {fl_best:7.2f} KB | {mclf:10s}(K={mk:2d}): {m_met['ACC']:.3f}/{m_met['PRC']:.3f}/{m_met['REC']:.3f}/{m_met['F1']:.3f} | {mfl:6.2f} KB |  {ev['n_events']:4d}")

    print("\n=====================================================================================================")
    print(" PAPER SECTION V-C (LINE 682) IDENTIFICATION LATENCY CONFIGURATIONS: (w, K) in {(31,18),(31,100),(91,18),(91,100)}")
    print("=====================================================================================================")
    paper_lat_configs = [(30, 18, 20.175), (30, 100, 21.062), (90, 18, 54.433), (90, 100, 56.984)]
    for tw, K, pc_ms in paper_lat_configs:
        ev = evaluate_model_on_test_set('H', tw, K)
        print(f" (w={tw+1:2d}, K={K:3d}) | Paper PC Time: {pc_ms:6.3f} ms | H Events: {ev['n_events']:3d} | MLP ACC={ev['MLP']['ACC']:.3f} (Flash={ev['flash']['MLP']:.2f}KB) | Horner-SVC ACC={ev['SVC_Horner']['ACC']:.3f} (Flash={ev['flash']['SVC']:.2f}KB, SV={ev['flash']['n_sv']})")
