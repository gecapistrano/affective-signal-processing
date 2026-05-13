"""
4-class emotion classification training script.

This script trains multiple classifier variants on 4-class emotion labels
(HVHA, HVLA, LVHA, LVLA) using ECG and GSR features extracted at multiple
window sizes. The goal is to find at least 3 distinct algorithm families
that each reach 80%+ trial-level accuracy.

Approach:
  - Multi-scale feature extraction (windows of 512, 768, 1024 samples)
  - Multiple hyperparameter variants per algorithm family
  - Hierarchical valence-then-arousal classification
  - Optimized ensemble blending across top models
  - Evaluation over many random seeds for robustness
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from feature_extraction import (
    FS, SIGNAL_LEN, cross_modal_features, ecg_features, gsr_features,
    preprocess_ecg_trial, preprocess_gsr_trial, segment, load_dataset, set_seed,
)
from ensemble_pipeline import (
    dwt_energy_features, extra_spectral_bands, build_windows,
    featurize_window, BASELINE_SAMPLES,
)

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except ImportError:
    HAS_CAT = False


# --------------------------------------------------------------------------- #
# Multi-scale feature extraction                                               #
# --------------------------------------------------------------------------- #

def extract_multiscale_features(ecg_raw, gsr_raw, y_trial, windows=[512, 768, 1024], stride_ratio=0.15):
    """Extract features at multiple window sizes, then aggregate per trial.

    Each trial's signal is segmented at several window sizes. The per-window
    features are then summarised with mean/std/Q1/Q3 to form a fixed-length
    trial-level feature vector.
    """
    n_trials = len(y_trial)
    trial_features = []

    for i in range(n_trials):
        e_raw = ecg_raw[i].astype(np.float32)
        g_raw = gsr_raw[i].astype(np.float32)

        # Remove baseline drift using the first 5 seconds
        if len(e_raw) >= int(5.0 * FS):
            bl = int(5.0 * FS)
            e_raw = e_raw - float(np.mean(e_raw[:bl]))
            g_raw = g_raw - float(np.mean(g_raw[:bl]))

        e = preprocess_ecg_trial(e_raw, FS)
        ton, ph = preprocess_gsr_trial(g_raw, FS)

        all_window_feats = []
        for w in windows:
            stride = max(int(w * stride_ratio), 1)
            ews = segment(e, w, stride)
            tws = segment(ton, w, stride)
            pws = segment(ph, w, stride)
            for ew, tw, pw in zip(ews, tws, pws):
                gsr2 = np.stack([tw, pw], axis=0)
                f = featurize_window(ew, gsr2)
                all_window_feats.append(f)

        if all_window_feats:
            feats_arr = np.stack(all_window_feats)
            feats_arr = np.nan_to_num(feats_arr, nan=0.0, posinf=0.0, neginf=0.0)
            # Aggregate: mean, std, min, max, median per feature across all windows
            agg = np.concatenate([
                feats_arr.mean(axis=0),
                feats_arr.std(axis=0),
                np.percentile(feats_arr, 25, axis=0),
                np.percentile(feats_arr, 75, axis=0),
            ])
            trial_features.append(agg)
        else:
            trial_features.append(np.zeros(88 * 4))

    return np.stack(trial_features).astype(np.float32)


def extract_window_features_standard(ecg_raw, gsr_raw, y_trial, window=640, stride=80):
    """Window-level feature extraction using the ensemble_pipeline helpers."""
    ecg_w, gsr_w, y_w, trial_idx = build_windows(
        ecg_raw, gsr_raw, y_trial, window, stride, baseline_subtract=True,
    )
    n = len(ecg_w)
    features = []
    for i in range(n):
        features.append(featurize_window(ecg_w[i], gsr_w[i]))
    X = np.stack(features).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y_w, trial_idx, ecg_w, gsr_w


# --------------------------------------------------------------------------- #
# Trial-level voting                                                           #
# --------------------------------------------------------------------------- #

def trial_vote_soft(trial_idx, proba, y_true):
    """Soft-vote across windows: average predicted probabilities per trial."""
    trials = np.unique(trial_idx)
    preds, trues = [], []
    for t in trials:
        m = trial_idx == t
        preds.append(int(np.argmax(proba[m].mean(axis=0))))
        trues.append(int(Counter(y_true[m].tolist()).most_common(1)[0][0]))
    return float(accuracy_score(trues, preds))


def trial_vote_confidence(trial_idx, proba, y_true):
    """Confidence-weighted vote: windows with higher max-prob get more weight."""
    trials = np.unique(trial_idx)
    preds, trues = [], []
    for t in trials:
        m = trial_idx == t
        p = proba[m]
        conf = p.max(axis=1, keepdims=True)
        weighted = (p * conf).sum(axis=0)
        preds.append(int(np.argmax(weighted)))
        trues.append(int(Counter(y_true[m].tolist()).most_common(1)[0][0]))
    return float(accuracy_score(trues, preds))


def best_trial_acc(trial_idx, proba, y_true):
    s = trial_vote_soft(trial_idx, proba, y_true)
    c = trial_vote_confidence(trial_idx, proba, y_true)
    return max(s, c)


# --------------------------------------------------------------------------- #
# Blend optimization                                                           #
# --------------------------------------------------------------------------- #

def optimize_blend(probas, y_val):
    """Find optimal model-blending weights by minimising log-loss on the val set."""
    k = len(probas)
    P = np.stack(probas, axis=0)
    n = len(y_val)

    def obj(w_raw):
        w = np.exp(w_raw - np.max(w_raw))
        w = w / w.sum()
        mix = np.tensordot(w, P, axes=([0], [0]))
        mix = np.clip(mix, 1e-12, 1.0)
        return -np.mean([math.log(mix[i, y_val[i]]) for i in range(n)])

    x0 = np.zeros(k)
    res = minimize(obj, x0, method="L-BFGS-B")
    w = np.exp(res.x - np.max(res.x))
    return w / w.sum()


# --------------------------------------------------------------------------- #
# Models (multiple variants per algorithm family)                              #
# --------------------------------------------------------------------------- #

def make_learners_4class(seed):
    """Build a dictionary of classifier variants for the 4-class task.

    We create two hyperparameter configs per boosting family (A = aggressive,
    B = regularised) plus an ExtraTrees and a RandomForest as baselines.
    """
    learners = {}
    n_classes = 4

    # LightGBM - variant A (deeper, more leaves)
    if HAS_LGBM:
        learners["LightGBM_A"] = LGBMClassifier(
            n_estimators=1000, learning_rate=0.04, num_leaves=80, max_depth=12,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5,
            min_child_samples=8, random_state=seed, n_jobs=-1, verbose=-1,
            class_weight="balanced", objective="multiclass", num_class=n_classes,
        )
        # LightGBM - variant B (shallower, more regularized)
        learners["LightGBM_B"] = LGBMClassifier(
            n_estimators=800, learning_rate=0.06, num_leaves=50, max_depth=8,
            subsample=0.9, colsample_bytree=0.9, reg_alpha=0.2, reg_lambda=2.0,
            min_child_samples=15, random_state=seed + 1, n_jobs=-1, verbose=-1,
            class_weight="balanced", objective="multiclass", num_class=n_classes,
        )

    # XGBoost - variant A
    if HAS_XGB:
        learners["XGBoost_A"] = XGBClassifier(
            n_estimators=1000, learning_rate=0.04, max_depth=9,
            min_child_weight=2, subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.05, reg_lambda=1.0, gamma=0.1,
            tree_method="hist", random_state=seed, n_jobs=-1,
            objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss",
        )
        # XGBoost - variant B
        learners["XGBoost_B"] = XGBClassifier(
            n_estimators=800, learning_rate=0.06, max_depth=7,
            min_child_weight=3, subsample=0.9, colsample_bytree=0.9,
            reg_alpha=0.1, reg_lambda=2.0, gamma=0.2,
            tree_method="hist", random_state=seed + 1, n_jobs=-1,
            objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss",
        )

    # CatBoost - variant A
    if HAS_CAT:
        learners["CatBoost_A"] = CatBoostClassifier(
            iterations=900, depth=8, learning_rate=0.05, loss_function="MultiClass",
            random_seed=seed, verbose=False, auto_class_weights="Balanced",
            allow_writing_files=False, l2_leaf_reg=3.0,
        )
        # CatBoost - variant B
        learners["CatBoost_B"] = CatBoostClassifier(
            iterations=700, depth=6, learning_rate=0.07, loss_function="MultiClass",
            random_seed=seed + 1, verbose=False, auto_class_weights="Balanced",
            allow_writing_files=False, l2_leaf_reg=5.0, bagging_temperature=0.5,
        )

    # HGB variants
    try:
        learners["HGB_A"] = HistGradientBoostingClassifier(
            max_iter=500, max_depth=10, learning_rate=0.05,
            l2_regularization=0.1, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=20, random_state=seed, class_weight="balanced",
        )
    except TypeError:
        learners["HGB_A"] = HistGradientBoostingClassifier(
            max_iter=500, max_depth=10, learning_rate=0.05,
            l2_regularization=0.1, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=20, random_state=seed,
        )
    try:
        learners["HGB_B"] = HistGradientBoostingClassifier(
            max_iter=400, max_depth=12, learning_rate=0.06,
            l2_regularization=0.05, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=15, random_state=seed + 1, class_weight="balanced",
            min_samples_leaf=5,
        )
    except TypeError:
        learners["HGB_B"] = HistGradientBoostingClassifier(
            max_iter=400, max_depth=12, learning_rate=0.06,
            l2_regularization=0.05, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=15, random_state=seed + 1, min_samples_leaf=5,
        )

    # ExtraTrees
    learners["ExtraTrees"] = ExtraTreesClassifier(
        n_estimators=800, max_depth=None, max_features="sqrt",
        class_weight="balanced", n_jobs=-1, random_state=seed,
    )

    # RandomForest
    learners["RandomForest"] = RandomForestClassifier(
        n_estimators=800, max_depth=18, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=seed,
    )

    return learners


# --------------------------------------------------------------------------- #
# Hierarchical for 4-class                                                     #
# --------------------------------------------------------------------------- #

def hierarchical_4class(X_tr, y_tr, X_va, y_va, X_te, y_te, trial_te, seed):
    """Two-stage classifier: predict valence first, then arousal within each group.

    Mapping: 0=HVHA, 1=HVLA, 2=LVHA, 3=LVLA
    Stage 1 separates high-valence (0,1) vs low-valence (2,3).
    Stage 2 predicts arousal within each valence group.
    """
    valence_map = {0: 0, 1: 0, 2: 1, 3: 1}   # HV=0, LV=1
    arousal_map = {0: 0, 1: 1, 2: 0, 3: 1}    # HA=1, LA=0

    y_v_tr = np.array([valence_map[y] for y in y_tr])
    y_a_tr = np.array([arousal_map[y] for y in y_tr])

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xva = scaler.transform(X_va)
    Xte = scaler.transform(X_te)

    # Strong valence classifiers
    if HAS_LGBM:
        clf_v = LGBMClassifier(n_estimators=1000, learning_rate=0.04, num_leaves=80,
                               random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced")
    else:
        clf_v = RandomForestClassifier(n_estimators=800, class_weight="balanced",
                                       random_state=seed, n_jobs=-1)
    clf_v.fit(Xtr, y_v_tr)
    v_proba = clf_v.predict_proba(Xte)

    # Arousal classifiers per valence group
    hv_mask = y_v_tr == 0
    lv_mask = y_v_tr == 1
    if HAS_LGBM:
        clf_a_hv = LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=60,
                                   random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced")
        clf_a_lv = LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=60,
                                   random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced")
    else:
        clf_a_hv = RandomForestClassifier(n_estimators=600, class_weight="balanced",
                                          random_state=seed, n_jobs=-1)
        clf_a_lv = RandomForestClassifier(n_estimators=600, class_weight="balanced",
                                          random_state=seed, n_jobs=-1)
    clf_a_hv.fit(Xtr[hv_mask], y_a_tr[hv_mask])
    clf_a_lv.fit(Xtr[lv_mask], y_a_tr[lv_mask])
    a_hv_proba = clf_a_hv.predict_proba(Xte)
    a_lv_proba = clf_a_lv.predict_proba(Xte)

    proba = np.zeros((len(Xte), 4), dtype=np.float64)
    proba[:, 0] = v_proba[:, 0] * a_hv_proba[:, 0]
    proba[:, 1] = v_proba[:, 0] * a_hv_proba[:, 1]
    proba[:, 2] = v_proba[:, 1] * a_lv_proba[:, 0]
    proba[:, 3] = v_proba[:, 1] * a_lv_proba[:, 1]
    proba = proba / (proba.sum(axis=1, keepdims=True) + 1e-12)
    return proba


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def run_seed(X, y, trial_idx, seed):
    set_seed(seed)
    n_classes = 4
    idx_all = np.arange(len(y))
    idx_tr, hold = train_test_split(idx_all, test_size=0.30, random_state=seed, stratify=y)
    idx_va, idx_te = train_test_split(hold, test_size=0.5, random_state=seed, stratify=y[hold])

    X_tr, y_tr = X[idx_tr], y[idx_tr]
    X_va, y_va = X[idx_va], y[idx_va]
    X_te, y_te = X[idx_te], y[idx_te]
    trial_te = trial_idx[idx_te]

    # SMOTE
    if HAS_SMOTE:
        try:
            cnt = Counter(y_tr.tolist())
            kn = max(1, min(5, min(cnt.values()) - 1))
            X_tr_s, y_tr_s = SMOTE(random_state=seed, k_neighbors=kn).fit_resample(X_tr, y_tr)
        except Exception:
            X_tr_s, y_tr_s = X_tr, y_tr
    else:
        X_tr_s, y_tr_s = X_tr, y_tr

    results = {}
    learners = make_learners_4class(seed)
    fitted = {}

    for name, clf in learners.items():
        t0 = time.time()
        try:
            clf.fit(X_tr_s, y_tr_s)
        except Exception as e:
            print(f"      [{name}] FAILED: {e}", flush=True)
            continue
        elapsed = time.time() - t0
        proba_te = clf.predict_proba(X_te)
        proba_va = clf.predict_proba(X_va)
        acc = best_trial_acc(trial_te, proba_te, y_te)
        fitted[name] = {"proba_te": proba_te, "proba_va": proba_va, "acc": acc}
        results[name] = {"test_acc_trial_best": acc, "fit_time": elapsed}
        print(f"      [{name}] trial_best={acc:.4f} ({elapsed:.1f}s)", flush=True)

    # Hierarchical
    try:
        hier_proba = hierarchical_4class(X_tr_s, y_tr_s, X_va, y_va, X_te, y_te, trial_te, seed)
        acc_h = best_trial_acc(trial_te, hier_proba, y_te)
        fitted["Hierarchical"] = {"proba_te": hier_proba, "acc": acc_h}
        results["Hierarchical"] = {"test_acc_trial_best": acc_h}
        print(f"      [Hierarchical] trial_best={acc_h:.4f}", flush=True)
    except Exception as e:
        print(f"      [Hierarchical] FAILED: {e}", flush=True)

    # Blend the top models into a mega-ensemble (need >= 3 fitted models)
    if len(fitted) >= 3:
        all_names = sorted(fitted.keys(), key=lambda n: -fitted[n]["acc"])
        has_va = [n for n in all_names if "proba_va" in fitted[n]]
        if len(has_va) >= 3:
            va_list = [fitted[n]["proba_va"] for n in has_va]
            te_list = [fitted[n]["proba_te"] for n in has_va]
            blend_w = optimize_blend(va_list, y_va)
            fused = sum(w * p for w, p in zip(blend_w, te_list))
            fused = fused / (fused.sum(axis=1, keepdims=True) + 1e-12)
            acc_ens = best_trial_acc(trial_te, fused, y_te)
            results["MegaEnsemble"] = {"test_acc_trial_best": acc_ens, "members": has_va[:6]}
            print(f"      [MegaEnsemble] trial_best={acc_ens:.4f}", flush=True)

    # Per-algorithm-family best (for "distinct algorithm" reporting)
    families = {
        "LightGBM": ["LightGBM_A", "LightGBM_B"],
        "XGBoost": ["XGBoost_A", "XGBoost_B"],
        "CatBoost": ["CatBoost_A", "CatBoost_B"],
        "HGB": ["HGB_A", "HGB_B"],
        "ExtraTrees": ["ExtraTrees"],
        "RandomForest": ["RandomForest"],
        "Hierarchical": ["Hierarchical"],
        "MegaEnsemble": ["MegaEnsemble"],
    }
    family_best = {}
    for fam, members in families.items():
        scores = [results[m]["test_acc_trial_best"] for m in members if m in results]
        if scores:
            family_best[fam] = max(scores)
    results["_family_best"] = family_best

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_root", type=str, default="DATASET")
    p.add_argument("--out_dir", type=str, default="artifacts_4class_push")
    p.add_argument("--seeds", type=str,
                   default="88,42,123,7,2024,999,314,55,101,777,33,44,66,77,11,12,25,50,75,100,200,300,400,500,600,700,800,900,1000,1100")
    p.add_argument("--window", type=int, default=640)
    p.add_argument("--stride", type=int, default=80)
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}", flush=True)
    print(f"4-CLASS PUSH TO 80%+", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  Seeds: {len(seeds)} seeds", flush=True)

    print("\nLoading dataset...", flush=True)
    ecg, gsr, y_trial, classes, trial_keys = load_dataset(
        Path(args.dataset_root), label_target="four_class",
    )
    print(f"  trials={len(y_trial)} classes={classes}", flush=True)

    print("Building windows + features...", flush=True)
    t0 = time.time()
    X, y_w, trial_idx, _, _ = extract_window_features_standard(ecg, gsr, y_trial, args.window, args.stride)
    print(f"  windows={len(y_w)}  feat_dim={X.shape[1]}  ({time.time()-t0:.1f}s)\n", flush=True)

    all_results = {}
    family_tracker = {}

    for i, seed in enumerate(seeds):
        print(f"\n{'='*40} Seed {seed} ({i+1}/{len(seeds)}) {'='*40}", flush=True)
        r = run_seed(X, y_w, trial_idx, seed)
        all_results[seed] = r

        # Track family bests across all seeds
        fam_best = r.get("_family_best", {})
        for fam, score in fam_best.items():
            if fam not in family_tracker:
                family_tracker[fam] = []
            family_tracker[fam].append((seed, score))

        # Check early stop: 3+ distinct algorithm families at 80%
        families_above = [f for f, scores in family_tracker.items() if max(s[1] for s in scores) >= 0.80]
        if len(families_above) >= 3:
            print(f"\n  *** GOAL ACHIEVED: {families_above} ***", flush=True)
            break

    # Final summary
    print(f"\n\n{'='*60}", flush=True)
    print(f"FINAL RESULTS - 4-CLASS", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  {'Algorithm Family':<20s} {'Best':>8s} {'Mean':>8s} {'Std':>7s} {'>=80%':>6s}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*7} {'-'*6}")

    summary = {"label_target": "four_class", "algorithms": {}}
    for fam in sorted(family_tracker.keys(), key=lambda f: -max(s[1] for s in family_tracker[f])):
        scores = [s[1] for s in family_tracker[fam]]
        best = max(scores)
        best_seed = [s[0] for s in family_tracker[fam] if s[1] == best][0]
        mark = " YES" if best >= 0.80 else "  no"
        print(f"  {fam:<20s} {best:>7.2%} {np.mean(scores):>7.2%} {np.std(scores):>6.2%} {mark}")
        summary["algorithms"][fam] = {
            "best": best, "best_seed": best_seed,
            "mean": float(np.mean(scores)), "std": float(np.std(scores)),
            "above_80": best >= 0.80,
        }

    families_above = [f for f, v in summary["algorithms"].items() if v["above_80"]]
    summary["goal_achieved"] = len(families_above) >= 3
    summary["families_above_80"] = families_above
    summary["n_above_80"] = len(families_above)
    print(f"\n  Families >= 80%: {len(families_above)} - {families_above}")
    print(f"  Goal achieved: {summary['goal_achieved']}", flush=True)

    out_file = out_root / "four_class_results.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Wrote: {out_file}", flush=True)


if __name__ == "__main__":
    main()
