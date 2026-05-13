"""
Ensemble pipeline for YAAD multimodal (ECG + GSR) emotion recognition.

Uses a stacking approach with several tree-based classifiers
(HistGradientBoosting, ExtraTrees, RandomForest, XGBoost, LightGBM, CatBoost)
plus optimized probability blending on a validation set.

Supports both 4-class and 8-class emotion targets, optional SMOTE for
class imbalance, and a 5-second baseline subtraction step from the paper.

Two evaluation protocols:
  - window_random  : stratified window-level split (optimistic, no grouping)
  - trial_group    : GroupShuffleSplit by trial (pessimistic, prevents leakage)

Results are saved to artifacts_max_ensemble/<label_target>_<split>/results.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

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

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False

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

# baseline subtraction length from the YAAD protocol (first 5 seconds)
BASELINE_SEC = 5.0
BASELINE_SAMPLES = int(BASELINE_SEC * FS)


# --------------- additional feature functions --------------- #


def dwt_energy_features(x: np.ndarray, max_level: int = 4) -> np.ndarray:
    """Compute log-energies of wavelet sub-bands (db4, returns max_level+1 values).
    Falls back to FFT-based octave band energies if pywt is not installed."""
    x = x.astype(np.float64)
    if HAS_PYWT and len(x) >= 16:
        try:
            coeffs = pywt.wavedec(x, "db4", level=max_level)
            out = [np.log(np.sum(c ** 2) + 1e-12) for c in coeffs]
            return np.asarray(out[: max_level + 1], dtype=np.float32)
        except Exception:
            pass
    # fallback: approximate octave band energies via FFT
    spec = np.abs(np.fft.rfft(x))
    n = len(spec)
    bands = []
    for b in range(max_level + 1):
        lo = int(n * b / (max_level + 2))
        hi = int(n * (b + 1) / (max_level + 2))
        if hi > lo:
            bands.append(math.log(float(np.sum(spec[lo:hi] ** 2)) + 1e-12))
        else:
            bands.append(0.0)
    return np.asarray(bands, dtype=np.float32)


def extra_spectral_bands(x: np.ndarray, fs: int = FS) -> np.ndarray:
    """Welch PSD in five sub-bands, returned as log-powers."""
    from scipy.signal import welch
    nper = min(256, len(x))
    f, pxx = welch(x, fs=fs, nperseg=nper)
    pxx = pxx + 1e-12
    feats = []
    for lo, hi in [
        (0.5, 2), (2, 5), (5, 10), (10, 20), (20, 35),
    ]:
        m = (f >= lo) & (f < hi)
        feats.append(math.log(float(pxx[m].sum()) + 1e-12))
    return np.asarray(feats, dtype=np.float32)


def featurize_window(ecg_w: np.ndarray, gsr2: np.ndarray) -> np.ndarray:
    """Build the full feature vector for a single window (ECG + GSR + cross-modal + DWT + spectral)."""
    tonic, phasic = gsr2[0], gsr2[1]
    parts = [
        ecg_features(ecg_w, FS),
        gsr_features(tonic, phasic, FS),
        cross_modal_features(ecg_w, tonic, phasic, FS),
        dwt_energy_features(ecg_w),
        dwt_energy_features(phasic),
        extra_spectral_bands(ecg_w, FS),
        extra_spectral_bands(phasic, FS),
    ]
    return np.concatenate(parts).astype(np.float32)


# --------------- windowing and feature extraction --------------- #


def build_windows(
    ecg: np.ndarray,
    gsr: np.ndarray,
    y_trial: np.ndarray,
    window: int,
    stride: int,
    baseline_subtract: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice each trial into overlapping windows, optionally subtracting the 5s baseline.
    Returns ecg_wins [Nw,T], gsr_wins [Nw,2,T], y_wins [Nw], trial_idx [Nw]."""
    n_trials = len(y_trial)
    ecg_wins, gsr_wins, y_wins, trial_idx = [], [], [], []
    for i in range(n_trials):
        e_raw = ecg[i].astype(np.float32)
        g_raw = gsr[i].astype(np.float32)
        if baseline_subtract and len(e_raw) >= BASELINE_SAMPLES:
            eb = float(np.mean(e_raw[:BASELINE_SAMPLES]))
            gb = float(np.mean(g_raw[:BASELINE_SAMPLES]))
            e_raw = e_raw - eb
            g_raw = g_raw - gb
        e = preprocess_ecg_trial(e_raw, FS)
        ton, ph = preprocess_gsr_trial(g_raw, FS)
        ews = segment(e, window, stride)
        tws = segment(ton, window, stride)
        pws = segment(ph, window, stride)
        for ew, tw, pw in zip(ews, tws, pws):
            ecg_wins.append(ew)
            gsr_wins.append(np.stack([tw, pw], axis=0))
            y_wins.append(int(y_trial[i]))
            trial_idx.append(i)
    return (
        np.stack(ecg_wins),
        np.stack(gsr_wins),
        np.asarray(y_wins, dtype=np.int64),
        np.asarray(trial_idx, dtype=np.int64),
    )


def extract_all_features(ecg_w: np.ndarray, gsr_w: np.ndarray) -> np.ndarray:
    """Loop over all windows and build the tabular feature matrix."""
    out = []
    for i in range(len(ecg_w)):
        out.append(featurize_window(ecg_w[i], gsr_w[i]))
    X = np.stack(out, axis=0)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def trial_vote_soft(y_trial_idx: np.ndarray, proba: np.ndarray, y_true: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Aggregate window-level probabilities into trial-level predictions (soft voting)."""
    trials = np.unique(y_trial_idx)
    preds, trues = [], []
    for t in trials:
        m = y_trial_idx == t
        preds.append(int(np.argmax(proba[m].mean(axis=0))))
        trues.append(int(Counter(y_true[m].tolist()).most_common(1)[0][0]))
    return float(accuracy_score(trues, preds)), np.asarray(preds), np.asarray(trues)


def optimize_blend_weights(
    probas: List[np.ndarray],
    y_val: np.ndarray,
) -> np.ndarray:
    """Non-negative weights summing to 1 minimizing multiclass log-loss on validation."""
    k = len(probas)
    n, c = probas[0].shape
    P = np.stack(probas, axis=0)  # [k, n, c]

    def obj(w_raw: np.ndarray) -> float:
        w = np.exp(w_raw - np.max(w_raw))
        w = w / w.sum()
        mix = np.tensordot(w, P, axes=([0], [0]))  # [n,c]
        mix = np.clip(mix, 1e-12, 1.0)
        ll = 0.0
        for i in range(n):
            ll -= math.log(mix[i, y_val[i] + 0])
        return ll / n

    x0 = np.zeros(k)
    res = minimize(obj, x0, method="L-BFGS-B")
    w = np.exp(res.x - np.max(res.x))
    return w / w.sum()


# --------------- model definitions --------------- #


def make_base_learners(
    n_classes: int,
    seed: int,
) -> List[Tuple[str, Any]]:
    """Create the list of (name, estimator) pairs for the ensemble.
    Only includes optional libs (xgboost, lightgbm, catboost) if they're installed."""
    # HGB doesn't always support class_weight, so wrap in try/except
    try:
        hgb = HistGradientBoostingClassifier(
            max_iter=400, max_depth=12, learning_rate=0.06,
            l2_regularization=0.1, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=20, random_state=seed,
            class_weight="balanced",
        )
    except TypeError:
        hgb = HistGradientBoostingClassifier(
            max_iter=400, max_depth=12, learning_rate=0.06,
            l2_regularization=0.1, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=20, random_state=seed,
        )
    estimators: List[Tuple[str, Any]] = [
        ("hgb", hgb),
        ("et", ExtraTreesClassifier(
            n_estimators=800, max_depth=None, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=seed,
        )),
        ("rf", RandomForestClassifier(
            n_estimators=800, max_depth=18, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=seed,
        )),
    ]
    if HAS_XGB:
        xkw = dict(
            n_estimators=1200, learning_rate=0.04, max_depth=8,
            min_child_weight=2, subsample=0.9, colsample_bytree=0.9,
            reg_alpha=0.05, reg_lambda=1.0,
            tree_method="hist", random_state=seed, n_jobs=0,
        )
        if n_classes > 2:
            xkw.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
        else:
            xkw.update(objective="binary:logistic", eval_metric="logloss")
        estimators.append(("xgb", XGBClassifier(**xkw)))
    if HAS_LGBM:
        lgb_kw = dict(
            n_estimators=1200, learning_rate=0.04, num_leaves=63,
            subsample=0.9, colsample_bytree=0.9, reg_alpha=0.1, reg_lambda=1.0,
            random_state=seed, n_jobs=-1, verbose=-1, class_weight="balanced",
        )
        if n_classes > 2:
            lgb_kw["objective"] = "multiclass"
            lgb_kw["num_class"] = n_classes
        estimators.append(("lgbm", LGBMClassifier(**lgb_kw)))
    if HAS_CAT:
        lf = "MultiClass" if n_classes > 2 else "Logloss"
        estimators.append(("cat", CatBoostClassifier(
            iterations=900, depth=8, learning_rate=0.05, loss_function=lf,
            random_seed=seed, verbose=False, auto_class_weights="Balanced",
            allow_writing_files=False,
        )))
    return estimators


def run_one_split(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    classes: List[str],
    seed: int,
    use_smote: bool,
    trial_idx: np.ndarray,
    use_group_split: bool,
) -> Dict[str, Any]:
    """Train the full ensemble under one splitting strategy and return metrics."""
    idx_all = np.arange(len(y))
    if use_group_split:
        # hold out 25% of *trials* for test so windows from the same trial don't leak
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        idx_tr_va, te_idx = next(gss.split(X, y, groups))
        # 20% of remaining trials -> validation
        rel = np.arange(len(idx_tr_va))
        try:
            tr_sub, va_sub = train_test_split(
                rel, test_size=0.20, random_state=seed,
                stratify=y[idx_tr_va],
            )
        except ValueError:
            tr_sub, va_sub = train_test_split(rel, test_size=0.20, random_state=seed)
        idx_tr = idx_tr_va[tr_sub]
        idx_va = idx_tr_va[va_sub]
        test_idx = te_idx
    else:
        # same 70/15/15 split ratio used in feature_extraction.py
        idx_tr, hold = train_test_split(
            idx_all, test_size=0.30, random_state=seed, stratify=y,
        )
        idx_va, test_idx = train_test_split(
            hold, test_size=0.5, random_state=seed, stratify=y[hold],
        )

    X_tr, y_tr = X[idx_tr], y[idx_tr]
    X_va, y_va = X[idx_va], y[idx_va]
    X_te, y_te = X[test_idx], y[test_idx]
    trial_te = trial_idx[test_idx]

    if use_smote and HAS_SMOTE and len(X_tr) > 50:
        try:
            cnt = Counter(y_tr)
            kmin = min(cnt.values())
            kn = max(1, min(5, kmin - 1))
            sm = SMOTE(random_state=seed, k_neighbors=kn)
            X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
            print(f"  SMOTE: train size {len(X_tr)}", flush=True)
        except Exception as ex:
            print(f"  SMOTE skipped: {ex}", flush=True)

    # compute per-class sample weights to handle imbalance
    cw = len(y_tr) / (n_classes * np.bincount(y_tr, minlength=n_classes))
    sw = cw[y_tr]

    results: Dict[str, Any] = {"split_mode": name, "n_features": X.shape[1]}

    learners = make_base_learners(n_classes, seed)
    # keep at most 200 features via ANOVA F-test
    k_best = min(200, X.shape[1])

    fitted: List[Tuple[str, Pipeline, float]] = []
    for ln, est in learners:
        # each learner gets StandardScaler -> SelectKBest -> classifier
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("kbest", SelectKBest(f_classif, k=min(k_best, X_tr.shape[1]))),
            ("clf", est),
        ])
        t0 = time.time()
        try:
            if ln in ("xgb", "lgbm", "cat") and hasattr(est, "fit"):
                if ln == "xgb" and HAS_XGB:
                    pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
                elif ln == "lgbm" and HAS_LGBM:
                    pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
                elif ln == "cat" and HAS_CAT:
                    pipe.fit(X_tr, y_tr)
                else:
                    pipe.fit(X_tr, y_tr)
            else:
                pipe.fit(X_tr, y_tr)
        except Exception as ex:
            print(f"    [{ln}] FAILED: {ex}", flush=True)
            continue
        print(f"    [{ln}] fit {time.time()-t0:.1f}s", flush=True)
        v_acc = float(accuracy_score(y_va, pipe.predict(X_va)))
        fitted.append((ln, pipe, v_acc))

    if not fitted:
        results["error"] = "all base learners failed"
        return results

    # keep all fitted learners — trimming can hurt when validation set is small
    fitted.sort(key=lambda z: z[2], reverse=True)
    top = fitted

    # collect validation & test probabilities for blending
    val_probas = []
    te_probas = []
    for ln, pipe, _ in top:
        if hasattr(pipe.named_steps["clf"], "predict_proba"):
            val_probas.append(pipe.predict_proba(X_va))
            te_probas.append(pipe.predict_proba(X_te))
        else:
            continue

    blend_w = optimize_blend_weights(val_probas, y_va)
    fused_va = np.zeros_like(val_probas[0])
    fused_te = np.zeros_like(te_probas[0])
    member_names = [t[0] for t in top[: len(val_probas)]]
    for i, w in enumerate(blend_w):
        fused_va += w * val_probas[i]
        fused_te += w * te_probas[i]

    pred_te = fused_te.argmax(axis=1)
    acc_win = float(accuracy_score(y_te, pred_te))
    acc_soft, _, _ = trial_vote_soft(trial_te, fused_te, y_te)
    from feature_extraction import trial_vote as mvote
    acc_hard2, _, _ = mvote(pred_te, trial_te, y_te)

    results["blend_members"] = member_names
    results["blend_weights"] = [float(x) for x in blend_w]
    results["test_acc_window"] = acc_win
    results["test_acc_trial_soft_vote"] = acc_soft
    results["test_acc_trial_hard_vote"] = float(acc_hard2)
    results["per_model_val_acc"] = {a: float(b) for a, _, b in fitted}
    results["classification_report"] = classification_report(
        y_te, pred_te, target_names=classes, output_dict=True, zero_division=0,
    )

    # also log the best individual model for comparison
    best_single = max(fitted, key=lambda z: z[2])
    ln, bp, _ = best_single
    pred_b = bp.predict(X_te)
    results["best_single_model"] = ln
    results["best_single_window_acc"] = float(accuracy_score(y_te, pred_b))
    bs_proba = bp.predict_proba(X_te) if hasattr(bp.named_steps["clf"], "predict_proba") else None
    if bs_proba is not None:
        ts, _, _ = trial_vote_soft(trial_te, bs_proba, y_te)
        results["best_single_trial_soft"] = float(ts)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_root", type=str, default="DATASET")
    p.add_argument("--out_dir", type=str, default="artifacts_max_ensemble")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window", type=int, default=640)
    p.add_argument("--stride", type=int, default=80)
    p.add_argument("--label_target", type=str, choices=["four_class", "emotion_8"], required=True)
    p.add_argument("--no_smote", action="store_true")
    p.add_argument("--no_baseline_subtract", action="store_true")
    args = p.parse_args()
    set_seed(args.seed)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print("Loading...", flush=True)
    ecg, gsr, y_trial, classes, trial_keys = load_dataset(
        Path(args.dataset_root), label_target=args.label_target,
    )
    n_classes = len(classes)
    print(f"  trials={len(y_trial)} classes={classes}", flush=True)

    print("Building windows + features (may take 2–4 min)...", flush=True)
    t0 = time.time()
    ecg_w, gsr_w, y_w, trial_idx = build_windows(
        ecg, gsr, y_trial, args.window, args.stride,
        baseline_subtract=not args.no_baseline_subtract,
    )
    X = extract_all_features(ecg_w, gsr_w)
    print(f"  windows={len(y_w)}  feat_dim={X.shape[1]}  ({time.time()-t0:.1f}s)", flush=True)

    summary = {
        "label_target": args.label_target,
        "classes": [str(c) for c in classes],
        "n_trials": len(y_trial),
        "n_windows": len(y_w),
        "window": args.window,
        "stride": args.stride,
        "baseline_subtract_5s": not args.no_baseline_subtract,
        "feature_dim": int(X.shape[1]),
        "optional_libs": {
            "pywt": HAS_PYWT,
            "smote": HAS_SMOTE,
            "xgboost": HAS_XGB,
            "lightgbm": HAS_LGBM,
            "catboost": HAS_CAT,
        },
    }

    for split_name, use_group in [("window_random", False), ("trial_group", True)]:
        print(f"\n========== {split_name} ==========", flush=True)
        r = run_one_split(
            split_name, X, y_w, trial_idx, n_classes, classes, args.seed,
            use_smote=not args.no_smote and HAS_SMOTE,
            trial_idx=trial_idx,
            use_group_split=use_group,
        )
        summary[split_name] = r
        out_sub = out_root / f"{args.label_target}_{split_name}"
        out_sub.mkdir(parents=True, exist_ok=True)
        with (out_sub / "results.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  -> trial_soft={r.get('test_acc_trial_soft_vote')}  window={r.get('test_acc_window')}", flush=True)

    with (out_root / f"{args.label_target}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_root / (args.label_target + '_summary.json')}", flush=True)


if __name__ == "__main__":
    main()
