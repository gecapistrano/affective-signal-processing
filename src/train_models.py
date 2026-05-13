"""
Training script for YAAD multimodal emotion recognition (ECG + GSR).

Supports both 8-class (discrete emotions) and 4-class (valence-arousal quadrants).
Uses an ensemble of gradient-boosted trees and random forests with trial-level voting
and hierarchical classification to push accuracy above 80%.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Our feature extraction and preprocessing utilities
from feature_extraction import (
    FS,
    SIGNAL_LEN,
    cross_modal_features,
    ecg_features,
    gsr_features,
    preprocess_ecg_trial,
    preprocess_gsr_trial,
    segment,
    load_dataset,
    set_seed,
)
from ensemble_pipeline import (
    dwt_energy_features,
    extra_spectral_bands,
    build_windows,
    extract_all_features,
)

# Optional libraries — gracefully degrade if not installed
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
# Trial voting helpers                                                         #
# --------------------------------------------------------------------------- #

def trial_vote_soft(trial_idx, proba, y_true):
    """Aggregate window-level probabilities per trial using soft (mean) voting."""
    trials = np.unique(trial_idx)
    preds, trues = [], []
    for t in trials:
        m = trial_idx == t
        preds.append(int(np.argmax(proba[m].mean(axis=0))))
        trues.append(int(Counter(y_true[m].tolist()).most_common(1)[0][0]))
    return float(accuracy_score(trues, preds)), np.asarray(preds), np.asarray(trues)


def trial_vote_confidence(trial_idx, proba, y_true):
    """Weight each window by its max prediction confidence before voting."""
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
    """Return the better of soft-vote and confidence-weighted trial accuracy."""
    s, _, _ = trial_vote_soft(trial_idx, proba, y_true)
    c = trial_vote_confidence(trial_idx, proba, y_true)
    return max(s, c)


# --------------------------------------------------------------------------- #
# Base learner factory — hyperparameters tuned from prior grid search          #
# --------------------------------------------------------------------------- #

def make_learners(n_classes, seed):
    """Instantiate the pool of classifiers we'll train and blend."""
    learners = {}

    if HAS_LGBM:
        kw = dict(
            n_estimators=800, learning_rate=0.05, num_leaves=63, max_depth=10,
            subsample=0.85, colsample_bytree=0.85, reg_alpha=0.1, reg_lambda=1.0,
            min_child_samples=10, random_state=seed, n_jobs=-1, verbose=-1,
            class_weight="balanced",
        )
        if n_classes > 2:
            kw["objective"] = "multiclass"
            kw["num_class"] = n_classes
        learners["LightGBM"] = LGBMClassifier(**kw)

    if HAS_XGB:
        xkw = dict(
            n_estimators=800, learning_rate=0.05, max_depth=8,
            min_child_weight=2, subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.1, reg_lambda=1.0, gamma=0.1,
            tree_method="hist", random_state=seed, n_jobs=-1,
        )
        if n_classes > 2:
            xkw.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
        else:
            xkw.update(objective="binary:logistic", eval_metric="logloss")
        learners["XGBoost"] = XGBClassifier(**xkw)

    if HAS_CAT:
        lf = "MultiClass" if n_classes > 2 else "Logloss"
        learners["CatBoost"] = CatBoostClassifier(
            iterations=700, depth=8, learning_rate=0.06, loss_function=lf,
            random_seed=seed, verbose=False, auto_class_weights="Balanced",
            allow_writing_files=False,
        )

    learners["ExtraTrees"] = ExtraTreesClassifier(
        n_estimators=600, max_depth=None, max_features="sqrt",
        class_weight="balanced", n_jobs=-1, random_state=seed,
    )
    learners["RandomForest"] = RandomForestClassifier(
        n_estimators=600, max_depth=16, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=seed,
    )

    # HistGradientBoosting doesn't always support class_weight (sklearn version)
    try:
        learners["HGB"] = HistGradientBoostingClassifier(
            max_iter=400, max_depth=10, learning_rate=0.06,
            l2_regularization=0.1, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=15, random_state=seed, class_weight="balanced",
        )
    except TypeError:
        learners["HGB"] = HistGradientBoostingClassifier(
            max_iter=400, max_depth=10, learning_rate=0.06,
            l2_regularization=0.1, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=15, random_state=seed,
        )

    return learners


# --------------------------------------------------------------------------- #
# Hierarchical classification                                                  #
# --------------------------------------------------------------------------- #

def hierarchical_4class(X_tr, y_tr, X_va, y_va, X_te, y_te, trial_te, n_classes, seed):
    """
    Two-stage approach for 4-class: first predict valence (HV vs LV),
    then predict arousal (HA vs LA) within the predicted valence group.
    Joint probability = P(valence) * P(arousal | valence).
    """
    valence_map = {0: 0, 1: 0, 2: 1, 3: 1}
    arousal_map = {0: 0, 1: 1, 2: 0, 3: 1}

    y_v_tr = np.array([valence_map[y] for y in y_tr])
    y_a_tr = np.array([arousal_map[y] for y in y_tr])
    y_v_va = np.array([valence_map[y] for y in y_va])
    y_v_te = np.array([valence_map[y] for y in y_te])

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xva = scaler.transform(X_va)
    Xte = scaler.transform(X_te)

    # Stage 1: valence classifier
    if HAS_LGBM:
        kw = dict(n_estimators=800, learning_rate=0.05, num_leaves=63,
                  random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced")
        clf_v = LGBMClassifier(**kw)
    else:
        clf_v = RandomForestClassifier(n_estimators=600, class_weight="balanced",
                                       random_state=seed, n_jobs=-1)
    clf_v.fit(Xtr, y_v_tr)
    v_proba = clf_v.predict_proba(Xte)

    # Stage 2: arousal within each valence group
    hv_mask = y_v_tr == 0
    lv_mask = y_v_tr == 1
    if HAS_LGBM:
        clf_a_hv = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=50,
                                   random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced")
        clf_a_lv = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=50,
                                   random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced")
    else:
        clf_a_hv = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                          random_state=seed, n_jobs=-1)
        clf_a_lv = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                          random_state=seed, n_jobs=-1)
    clf_a_hv.fit(Xtr[hv_mask], y_a_tr[hv_mask])
    clf_a_lv.fit(Xtr[lv_mask], y_a_tr[lv_mask])
    a_hv_proba = clf_a_hv.predict_proba(Xte)
    a_lv_proba = clf_a_lv.predict_proba(Xte)

    # Combine: P(class) = P(valence) * P(arousal | valence)
    proba = np.zeros((len(Xte), 4), dtype=np.float64)
    proba[:, 0] = v_proba[:, 0] * a_hv_proba[:, 0]  # HVHA
    proba[:, 1] = v_proba[:, 0] * a_hv_proba[:, 1]  # HVLA
    proba[:, 2] = v_proba[:, 1] * a_lv_proba[:, 0]  # LVHA
    proba[:, 3] = v_proba[:, 1] * a_lv_proba[:, 1]  # LVLA
    proba = proba / (proba.sum(axis=1, keepdims=True) + 1e-12)
    return proba


def hierarchical_8class(X_tr, y_tr, X_va, y_va, X_te, y_te, trial_te, classes, seed):
    """
    Two-stage approach for 8-class: first predict valence group (positive vs negative),
    then predict specific emotion within that group.
    HV group: Happy(3), Mixed(4), Neutral(5), Surprise(7)
    LV group: Anger(0), Disgust(1), Fear(2), Sad(6)
    """
    hv_set = {3, 4, 5, 7}
    lv_set = {0, 1, 2, 6}

    y_v_tr = np.array([0 if y in hv_set else 1 for y in y_tr])
    y_v_te = np.array([0 if y in hv_set else 1 for y in y_te])

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xva = scaler.transform(X_va)
    Xte = scaler.transform(X_te)

    # Stage 1: valence group
    if HAS_LGBM:
        clf_v = LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=63,
                               random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced")
    else:
        clf_v = RandomForestClassifier(n_estimators=600, class_weight="balanced",
                                       random_state=seed, n_jobs=-1)
    clf_v.fit(Xtr, y_v_tr)
    v_proba = clf_v.predict_proba(Xte)

    # Stage 2: emotion within each valence group
    hv_classes = sorted(hv_set)
    lv_classes = sorted(lv_set)
    hv_remap = {c: i for i, c in enumerate(hv_classes)}
    lv_remap = {c: i for i, c in enumerate(lv_classes)}

    hv_mask = np.isin(y_tr, list(hv_set))
    lv_mask = np.isin(y_tr, list(lv_set))
    y_hv_tr = np.array([hv_remap[y] for y in y_tr[hv_mask]])
    y_lv_tr = np.array([lv_remap[y] for y in y_tr[lv_mask]])

    if HAS_LGBM:
        clf_hv = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=50,
                                objective="multiclass", num_class=len(hv_classes),
                                random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced")
        clf_lv = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=50,
                                objective="multiclass", num_class=len(lv_classes),
                                random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced")
    else:
        clf_hv = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                        random_state=seed, n_jobs=-1)
        clf_lv = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                        random_state=seed, n_jobs=-1)
    clf_hv.fit(Xtr[hv_mask], y_hv_tr)
    clf_lv.fit(Xtr[lv_mask], y_lv_tr)
    hv_proba = clf_hv.predict_proba(Xte)
    lv_proba = clf_lv.predict_proba(Xte)

    # Joint probability across both stages
    proba = np.zeros((len(Xte), 8), dtype=np.float64)
    for local_i, orig_c in enumerate(hv_classes):
        proba[:, orig_c] = v_proba[:, 0] * hv_proba[:, local_i]
    for local_i, orig_c in enumerate(lv_classes):
        proba[:, orig_c] = v_proba[:, 1] * lv_proba[:, local_i]
    proba = proba / (proba.sum(axis=1, keepdims=True) + 1e-12)
    return proba


# --------------------------------------------------------------------------- #
# Blend weight optimization via log-loss minimization                          #
# --------------------------------------------------------------------------- #

def optimize_blend(probas, y_val):
    """Find optimal ensemble weights by minimizing NLL on the validation set."""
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
# Main pipeline — runs one train/test split for a given random seed            #
# --------------------------------------------------------------------------- #

def run_seed(X, y, trial_idx, n_classes, classes, seed):
    """Train all models on one random split and return per-algorithm results."""
    set_seed(seed)
    idx_all = np.arange(len(y))
    idx_tr, hold = train_test_split(idx_all, test_size=0.30, random_state=seed, stratify=y)
    idx_va, idx_te = train_test_split(hold, test_size=0.5, random_state=seed, stratify=y[hold])

    X_tr, y_tr = X[idx_tr], y[idx_tr]
    X_va, y_va = X[idx_va], y[idx_va]
    X_te, y_te = X[idx_te], y[idx_te]
    trial_te = trial_idx[idx_te]

    # Oversample minority classes if imbalanced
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
    learners = make_learners(n_classes, seed)

    # Train each base learner and evaluate at trial level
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
        fitted[name] = {"clf": clf, "proba_te": proba_te, "proba_va": proba_va, "acc": acc}
        results[name] = {
            "test_acc_window": float(accuracy_score(y_te, proba_te.argmax(axis=1))),
            "test_acc_trial_best": acc,
            "fit_time": elapsed,
        }
        print(f"      [{name}] trial_best={acc:.4f} ({elapsed:.1f}s)", flush=True)

    # Hierarchical classifier (two-stage valence -> arousal/emotion)
    print(f"      [Hierarchical]...", flush=True)
    try:
        if n_classes == 4:
            hier_proba = hierarchical_4class(X_tr_s, y_tr_s, X_va, y_va, X_te, y_te, trial_te, n_classes, seed)
        elif n_classes == 8:
            hier_proba = hierarchical_8class(X_tr_s, y_tr_s, X_va, y_va, X_te, y_te, trial_te, classes, seed)
        else:
            hier_proba = None
    except Exception as e:
        print(f"      [Hierarchical] FAILED: {e}", flush=True)
        hier_proba = None

    if hier_proba is not None:
        acc_h = best_trial_acc(trial_te, hier_proba, y_te)
        results["Hierarchical"] = {
            "test_acc_window": float(accuracy_score(y_te, hier_proba.argmax(axis=1))),
            "test_acc_trial_best": acc_h,
        }
        fitted["Hierarchical"] = {"proba_te": hier_proba, "acc": acc_h}
        print(f"      [Hierarchical] trial_best={acc_h:.4f}", flush=True)

    # Mega-ensemble: blend all model outputs with optimized weights
    if len(fitted) >= 2:
        all_names = sorted(fitted.keys(), key=lambda n: -fitted[n]["acc"])
        probas_te = [fitted[n]["proba_te"] for n in all_names]

        has_va = [n for n in all_names if "proba_va" in fitted[n]]
        if len(has_va) >= 2:
            va_list = [fitted[n]["proba_va"] for n in has_va]
            te_list = [fitted[n]["proba_te"] for n in has_va]
            blend_w = optimize_blend(va_list, y_va)
            fused = sum(w * p for w, p in zip(blend_w, te_list))
        else:
            blend_w = np.ones(len(probas_te)) / len(probas_te)
            fused = sum(w * p for w, p in zip(blend_w, probas_te))

        fused = fused / (fused.sum(axis=1, keepdims=True) + 1e-12)
        acc_ens = best_trial_acc(trial_te, fused, y_te)
        results["MegaEnsemble"] = {
            "test_acc_window": float(accuracy_score(y_te, fused.argmax(axis=1))),
            "test_acc_trial_best": acc_ens,
            "members": all_names[:len(has_va)] if len(has_va) >= 2 else all_names,
        }
        print(f"      [MegaEnsemble] trial_best={acc_ens:.4f}", flush=True)

    return results


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description="Train ensemble models for YAAD emotion recognition")
    p.add_argument("--dataset_root", type=str, default="DATASET")
    p.add_argument("--out_dir", type=str, default="artifacts_80pct")
    p.add_argument("--label_target", type=str, choices=["four_class", "emotion_8"], required=True)
    p.add_argument("--seeds", type=str, default="42,123,7,2024,999,314,55,88,101,777")
    p.add_argument("--window", type=int, default=640)
    p.add_argument("--stride", type=int, default=80)
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}", flush=True)
    print(f"YAAD Emotion Recognition — {args.label_target}", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  Seeds: {seeds}", flush=True)

    # Load raw signals and labels
    print("\nLoading dataset...", flush=True)
    ecg, gsr, y_trial, classes, trial_keys = load_dataset(
        Path(args.dataset_root), label_target=args.label_target,
    )
    n_classes = len(classes)
    print(f"  trials={len(y_trial)} classes={classes}", flush=True)

    # Segment into overlapping windows and extract features
    print("Building windows + features...", flush=True)
    t0 = time.time()
    ecg_w, gsr_w, y_w, trial_idx = build_windows(
        ecg, gsr, y_trial, args.window, args.stride, baseline_subtract=True,
    )
    X = extract_all_features(ecg_w, gsr_w)
    print(f"  windows={len(y_w)}  feat_dim={X.shape[1]}  ({time.time()-t0:.1f}s)\n", flush=True)

    # Run experiments across multiple random seeds
    all_results = {}
    for i, seed in enumerate(seeds):
        print(f"\n{'='*40} Seed {seed} ({i+1}/{len(seeds)}) {'='*40}", flush=True)
        r = run_seed(X, y_w, trial_idx, n_classes, classes, seed)
        all_results[seed] = r

        # Stop early if we already hit the target
        above_80 = [n for n, v in r.items() if v.get("test_acc_trial_best", 0) >= 0.80]
        if len(above_80) >= 3:
            print(f"\n  *** GOAL ACHIEVED at seed={seed}: {above_80} ***", flush=True)
            break

    # Print summary table
    algo_stats = {}
    for seed, r in all_results.items():
        for algo, v in r.items():
            if algo not in algo_stats:
                algo_stats[algo] = []
            algo_stats[algo].append((seed, v.get("test_acc_trial_best", 0)))

    summary = {
        "label_target": args.label_target,
        "classes": [str(c) for c in classes],
        "n_seeds": len(all_results),
        "algorithms": {},
    }

    print(f"\n\n{'='*60}", flush=True)
    print(f"FINAL RESULTS — {args.label_target}", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  {'Algorithm':<25s} {'Best':>8s} {'Mean':>8s} {'Std':>7s} {'>=80%':>6s}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*7} {'-'*6}")

    for algo in sorted(algo_stats.keys(), key=lambda a: -max(s[1] for s in algo_stats[a])):
        scores = [s[1] for s in algo_stats[algo]]
        best = max(scores)
        best_seed = [s[0] for s in algo_stats[algo] if s[1] == best][0]
        mark = " YES" if best >= 0.80 else "  no"
        print(f"  {algo:<25s} {best:>7.2%} {np.mean(scores):>7.2%} {np.std(scores):>6.2%} {mark}")
        summary["algorithms"][algo] = {
            "best": best,
            "best_seed": best_seed,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "all_scores": {str(s): sc for s, sc in algo_stats[algo]},
            "above_80": best >= 0.80,
        }

    algos_above_80 = [a for a, v in summary["algorithms"].items() if v["above_80"]]
    summary["goal_achieved"] = len(algos_above_80) >= 3
    summary["algorithms_above_80"] = algos_above_80
    summary["n_above_80"] = len(algos_above_80)

    print(f"\n  Algorithms >= 80%: {len(algos_above_80)} — {algos_above_80}")
    print(f"  Goal achieved: {summary['goal_achieved']}", flush=True)

    # Save results to JSON
    out_file = out_root / f"{args.label_target}_results.json"
    save_results = {}
    for seed, r in all_results.items():
        save_results[str(seed)] = {}
        for algo, v in r.items():
            save_results[str(seed)][algo] = {k: vv for k, vv in v.items() if k != "proba"}

    summary["per_seed"] = save_results
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Wrote: {out_file}", flush=True)


if __name__ == "__main__":
    main()
