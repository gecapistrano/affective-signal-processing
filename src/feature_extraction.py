"""
Feature extraction utilities for the YAAD (Young Adult's Affective Data) emotion recognition project.

This module handles loading ECG and GSR signals from the YAAD dataset,
preprocessing them (filtering, z-scoring, tonic/phasic decomposition for GSR),
and extracting handcrafted time-domain, frequency-domain, and cross-modal
features that we feed into our gradient boosting classifiers.

Target labels come from:
  DATASET/Self-Annotation Labels/Self-annotation Multimodal_Use.xlsx
"""

import math
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import LabelEncoder


# ------------------------------------------------------------------ #
#  Constants – these match the YAAD dataset specification             #
# ------------------------------------------------------------------ #
FS = 128           # sampling rate in Hz (all YAAD signals are recorded at 128 Hz)
SIGNAL_LEN = 5000  # number of samples we expect per trial recording
DEFAULT_WINDOW = 768   # ~6 seconds at 128 Hz – used for sliding-window segmentation
DEFAULT_STRIDE = 192   # ~75% overlap between consecutive windows

# Canonical label orderings for each classification task
EMOTION_ORDER = [
    "Happy", "Sad", "Fear", "Anger",
    "Neutral", "Disgust", "Surprise", "Mixed",
]

FOUR_CLASS_ORDER = ["HVHA", "HVLA", "LVHA", "LVLA"]
VALENCE_ORDER = ["HV", "LV"]
AROUSAL_ORDER = ["HA", "LA"]


# ------------------------------------------------------------------ #
#  Reproducibility                                                    #
# ------------------------------------------------------------------ #
def set_seed(seed: int) -> None:
    """Fix random seeds so our experiments are reproducible."""
    random.seed(seed)
    np.random.seed(seed)


# ------------------------------------------------------------------ #
#  I/O helpers – reading signal files and the label spreadsheet       #
# ------------------------------------------------------------------ #
def parse_spv(name: str) -> Optional[Tuple[int, int, int]]:
    """Extract (session, participant, video) IDs from a filename like 'ECGdata_s1p2v3'."""
    m = re.search(r"s(\d+)p(\d+)v(\d+)", name, flags=re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def load_signal_any(path: Path) -> np.ndarray:
    """Read a .dat file that might be comma- or whitespace-separated floats."""
    txt = path.read_text(encoding="utf-8").strip()
    parts = re.split(r"[\s,]+", txt)
    return np.asarray([float(x) for x in parts if x], dtype=np.float32)


def fix_length(x: np.ndarray, target: int) -> np.ndarray:
    """Pad or truncate a signal to exactly `target` samples."""
    if len(x) == target:
        return x
    if len(x) > target:
        return x[:target]
    pad = np.full(target - len(x), x[-1] if len(x) else 0.0, dtype=np.float32)
    return np.concatenate([x, pad])


def load_dataset(
    dataset_root: Path,
    target_len: int = SIGNAL_LEN,
    label_target: str = "emotion_8",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[Tuple[int, int, int]]]:
    """Load all matched ECG/GSR trials and their labels from the YAAD dataset.

    Returns
    -------
    ecg : ndarray [N, T]
        Raw ECG signals (one per trial).
    gsr : ndarray [N, T]
        Raw GSR signals (one per trial).
    y : ndarray [N]
        Integer-encoded labels.
    class_names : list[str]
        Human-readable class names in label-encoder order.
    trial_keys : list[tuple]
        (session, participant, video) for each trial – useful for grouping.

    label_target can be one of:
      - 'emotion_8' : 8 discrete emotion classes
      - 'four_class': valence-arousal quadrants (HVHA, HVLA, LVHA, LVLA)
      - 'valence'   : high vs low valence
      - 'arousal'   : high vs low arousal
    """
    ecg_dir = dataset_root / "Raw Data" / "Multimodal" / "ECG"
    gsr_dir = dataset_root / "Raw Data" / "Multimodal" / "GSR"
    sheet = dataset_root / "Self-Annotation Labels" / "Self-annotation Multimodal_Use.xlsx"

    if not ecg_dir.exists() or not gsr_dir.exists():
        raise FileNotFoundError(f"Missing ECG or GSR folder under {dataset_root}")
    if not sheet.exists():
        raise FileNotFoundError(f"Missing label sheet: {sheet}")

    # Index all available signal files by (session, participant, video)
    ecg_files: Dict[Tuple[int, int, int], Path] = {}
    for f in ecg_dir.glob("*.dat"):
        k = parse_spv(f.stem)
        if k:
            ecg_files[k] = f

    gsr_files: Dict[Tuple[int, int, int], Path] = {}
    for f in gsr_dir.glob("*.dat"):
        k = parse_spv(f.stem)
        if k:
            gsr_files[k] = f

    # Read the self-annotation labels spreadsheet
    df = pd.read_excel(sheet)
    label_col_map = {
        "emotion_8": "Emotion",
        "four_class": "Four_Labels",
        "valence": "V_Label",
        "arousal": "A_Label",
    }
    if label_target not in label_col_map:
        raise ValueError(f"label_target must be one of {list(label_col_map)}; got {label_target!r}")
    col = label_col_map[label_target]
    if col not in df.columns:
        raise KeyError(f"Spreadsheet is missing column {col!r}; columns={list(df.columns)}")

    label_map: Dict[Tuple[int, int, int], str] = {}
    for s, p, v, raw in zip(df["Session ID"], df["Participant Id"], df["Video ID"], df[col]):
        if isinstance(raw, str) and raw.strip():
            label_map[(int(s), int(p), int(v))] = raw.strip()

    # Only keep trials where we have ECG, GSR, AND a valid label
    keys = sorted(set(ecg_files) & set(gsr_files) & set(label_map))
    if not keys:
        raise RuntimeError("No matching ECG/GSR/label triples found.")

    ecg_arr, gsr_arr, ys, trial_keys = [], [], [], []
    for k in keys:
        e = fix_length(load_signal_any(ecg_files[k]), target_len)
        g = fix_length(load_signal_any(gsr_files[k]), target_len)
        ecg_arr.append(e)
        gsr_arr.append(g)
        ys.append(label_map[k])
        trial_keys.append(k)

    ecg_arr = np.stack(ecg_arr, axis=0)
    gsr_arr = np.stack(gsr_arr, axis=0)

    # Encode string labels to integers using a fixed canonical ordering
    canon_order = {
        "emotion_8": EMOTION_ORDER,
        "four_class": FOUR_CLASS_ORDER,
        "valence": VALENCE_ORDER,
        "arousal": AROUSAL_ORDER,
    }[label_target]
    le = LabelEncoder()
    le.fit([n for n in canon_order if n in set(ys)])
    y_int = le.transform(ys)
    return ecg_arr, gsr_arr, y_int.astype(np.int64), list(le.classes_), trial_keys


# ------------------------------------------------------------------ #
#  Signal preprocessing                                               #
# ------------------------------------------------------------------ #
def butter_filter(
    x: np.ndarray,
    low: Optional[float],
    high: Optional[float],
    fs: int,
    order: int = 4,
) -> np.ndarray:
    """Apply a Butterworth filter (bandpass, lowpass, or highpass depending on args)."""
    nyq = 0.5 * fs
    if low and high:
        b, a = butter(order, [low / nyq, high / nyq], btype="band")
    elif high:
        b, a = butter(order, high / nyq, btype="low")
    elif low:
        b, a = butter(order, low / nyq, btype="high")
    else:
        return x
    pad = max(15, 3 * max(len(a), len(b)))
    if len(x) <= pad:
        return x
    return filtfilt(b, a, x).astype(np.float32)


def zscore(x: np.ndarray) -> np.ndarray:
    """Z-score normalize a signal. Returns zeros if the signal is flat."""
    s = x.std()
    if s < 1e-6:
        return np.zeros_like(x)
    return ((x - x.mean()) / s).astype(np.float32)


def preprocess_ecg_trial(x: np.ndarray, fs: int = FS) -> np.ndarray:
    """Clean an ECG trial: bandpass 0.5–40 Hz then z-score."""
    y = butter_filter(x, low=0.5, high=40.0, fs=fs)
    return zscore(y)


def preprocess_gsr_trial(x: np.ndarray, fs: int = FS) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose a GSR trial into tonic and phasic components, both z-scored.

    The tonic (slow skin conductance level) is obtained with a 0.5 Hz lowpass,
    and the phasic (fast skin conductance responses) is the residual.
    """
    smoothed = butter_filter(x, low=None, high=5.0, fs=fs)
    tonic = butter_filter(smoothed, low=None, high=0.5, fs=fs)
    phasic = smoothed - tonic
    return zscore(tonic), zscore(phasic)


def segment(x: np.ndarray, w: int, s: int) -> List[np.ndarray]:
    """Sliding-window segmentation of a 1-D signal."""
    out = []
    for start in range(0, len(x) - w + 1, s):
        out.append(x[start : start + w])
    return out


# ------------------------------------------------------------------ #
#  Handcrafted feature extraction                                     #
#                                                                     #
#  We compute three feature vectors per window and concatenate them:  #
#    - ecg_features  (30 dims)                                        #
#    - gsr_features  (26 dims)                                        #
#    - cross_modal_features (13 dims)                                 #
#  Total = 69 features per window                                     #
# ------------------------------------------------------------------ #

def _hjorth(x: np.ndarray) -> Tuple[float, float, float]:
    """Hjorth parameters: activity, mobility, complexity.

    These capture variance characteristics of the signal and its derivatives.
    Widely used in EEG/ECG literature for compact signal description.
    """
    dx = np.diff(x)
    ddx = np.diff(dx)
    var0 = float(np.var(x) + 1e-12)
    var1 = float(np.var(dx) + 1e-12)
    var2 = float(np.var(ddx) + 1e-12)
    activity = var0
    mobility = math.sqrt(var1 / var0)
    complexity = math.sqrt(var2 / var1) / (mobility + 1e-12)
    return float(activity), float(mobility), float(complexity)


def _spectral_entropy(pxx: np.ndarray) -> float:
    """Shannon entropy of the normalized power spectral density."""
    p = pxx / (pxx.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _permutation_entropy(x: np.ndarray, m: int = 3, delay: int = 1) -> float:
    """Ordinal/permutation entropy – measures complexity of the time series.

    Uses embedding dimension m and time delay. Higher values = more irregular.
    """
    n = len(x) - (m - 1) * delay
    if n <= 0:
        return 0.0
    perms: Dict[Tuple[int, ...], int] = {}
    for i in range(n):
        sub = x[i : i + m * delay : delay]
        order = tuple(np.argsort(sub).tolist())
        perms[order] = perms.get(order, 0) + 1
    total = sum(perms.values())
    p = np.asarray(list(perms.values()), dtype=np.float64) / total
    return float(-np.sum(p * np.log(p)))


def ecg_features(x: np.ndarray, fs: int = FS) -> np.ndarray:
    """Extract 30 features from a preprocessed ECG window.

    Includes time-domain stats, Hjorth parameters, R-peak / HRV metrics,
    Welch PSD band powers, spectral entropy, autocorrelation, and
    permutation entropy.
    """
    feats: List[float] = []

    # --- Time-domain statistics (10 features) ---
    feats.append(float(x.mean()))
    feats.append(float(x.std()))
    feats.append(float(np.sqrt(np.mean(x ** 2))))                  # RMS
    feats.append(float(skew(x, bias=False)) if x.std() > 1e-6 else 0.0)
    feats.append(float(kurtosis(x, bias=False)) if x.std() > 1e-6 else 0.0)
    feats.append(float(x.min()))
    feats.append(float(x.max()))
    feats.append(float(x.max() - x.min()))                         # peak-to-peak
    feats.append(float(((x[:-1] * x[1:]) < 0).sum()))              # zero crossings
    feats.append(float(np.median(np.abs(np.diff(x)))))             # MAD of derivative

    # --- Hjorth parameters (3 features) ---
    a_h, m_h, c_h = _hjorth(x)
    feats.extend([a_h, m_h, c_h])

    # --- R-peak detection and HRV metrics (8 features) ---
    peaks, _ = find_peaks(x, distance=int(0.4 * fs), prominence=0.4)
    feats.append(float(len(peaks)))
    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs
        feats.append(float(rr.mean()))
        feats.append(float(rr.std()))
        feats.append(float(np.sqrt(np.mean(np.diff(rr) ** 2))))    # RMSSD
        feats.append(float((np.abs(np.diff(rr)) > 0.05).mean()))   # pNN50 approximation
        feats.append(float(rr.max() - rr.min()))
        feats.append(float(60.0 / (rr.mean() + 1e-9)))             # mean heart rate (bpm)
        feats.append(float(np.median(rr)))
    else:
        feats.extend([0.0] * 7)

    # --- Frequency-domain via Welch PSD (7 features) ---
    nper = min(256, len(x))
    f, pxx = welch(x, fs=fs, nperseg=nper)
    total = float(pxx.sum() + 1e-12)
    vlf = float(pxx[(f >= 0.0) & (f < 0.04)].sum())
    lf = float(pxx[(f >= 0.04) & (f < 0.15)].sum())
    hf = float(pxx[(f >= 0.15) & (f < 0.4)].sum())
    feats.append(total)
    feats.append(vlf / total)
    feats.append(lf / total)
    feats.append(hf / total)
    feats.append(lf / (hf + 1e-9))                                 # LF/HF ratio
    feats.append(float(f[np.argmax(pxx)]))                         # peak frequency
    feats.append(_spectral_entropy(pxx))

    # --- Autocorrelation and permutation entropy (2 features) ---
    if len(x) > 5:
        ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if x.std() > 1e-6 else 0.0
    else:
        ac1 = 0.0
    feats.append(ac1)
    feats.append(_permutation_entropy(x, m=3, delay=1))

    return np.asarray(feats, dtype=np.float32)


def gsr_features(tonic: np.ndarray, phasic: np.ndarray, fs: int = FS) -> np.ndarray:
    """Extract 26 features from the tonic and phasic GSR components.

    Covers tonic statistics + slope + Hjorth, phasic statistics + Hjorth,
    SCR-like peak analysis, phasic AUC, and phasic spectral features.
    """
    feats: List[float] = []

    # --- Tonic component stats (9 features) ---
    feats.append(float(tonic.mean()))
    feats.append(float(tonic.std()))
    feats.append(float(tonic.min()))
    feats.append(float(tonic.max()))
    feats.append(float(tonic.max() - tonic.min()))
    t = np.arange(len(tonic), dtype=np.float32) / fs
    if len(tonic) > 2 and tonic.std() > 1e-6:
        feats.append(float(np.polyfit(t, tonic, 1)[0]))            # linear trend slope
    else:
        feats.append(0.0)
    a_h, m_h, c_h = _hjorth(tonic)
    feats.extend([a_h, m_h, c_h])

    # --- Phasic component stats (8 features) ---
    feats.append(float(phasic.mean()))
    feats.append(float(phasic.std()))
    feats.append(float(np.sqrt(np.mean(phasic ** 2))))             # RMS
    feats.append(float(phasic.max() - phasic.min()))
    feats.append(float(np.median(np.abs(np.diff(phasic)))))        # MAD of derivative
    a_h, m_h, c_h = _hjorth(phasic)
    feats.extend([a_h, m_h, c_h])

    # --- SCR-like peak detection on phasic signal (6 features) ---
    peaks, props = find_peaks(phasic, distance=int(0.5 * fs), prominence=0.1)
    feats.append(float(len(peaks)))
    amps = props.get("prominences", np.array([0.0]))
    if len(peaks) > 0:
        feats.append(float(amps.mean()))
        feats.append(float(amps.max()))
        feats.append(float(amps.sum()))                             # total SCR amplitude
        if len(peaks) > 1:
            ipi = np.diff(peaks) / fs
            feats.append(float(ipi.mean()))                         # mean inter-peak interval
            feats.append(float(ipi.std()))
        else:
            feats.extend([0.0, 0.0])
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0, 0.0])

    # --- Phasic area under curve and spectral features (3 features) ---
    feats.append(float(np.trapezoid(np.maximum(phasic, 0.0)) / fs))
    nper = min(256, len(phasic))
    f_p, pxx_p = welch(phasic, fs=fs, nperseg=nper)
    feats.append(float(pxx_p.sum()))
    feats.append(_spectral_entropy(pxx_p))

    return np.asarray(feats, dtype=np.float32)


def cross_modal_features(
    ecg: np.ndarray,
    tonic: np.ndarray,
    phasic: np.ndarray,
    fs: int = FS,
) -> np.ndarray:
    """Compute 13 ECG-GSR coupling features within one window.

    These capture how the cardiac and electrodermal signals relate to each other,
    which can be informative for emotion since both are driven by the autonomic
    nervous system. Includes:
      - Pearson correlations (ECG vs tonic, ECG vs phasic)
      - Peak cross-correlation within +/- 2 seconds and corresponding lag
      - Pointwise product statistics
      - LF-band spectral power comparison between ECG and phasic
      - Mean phasic activity around R-peaks (sympathetic coupling proxy)
    """
    feats: List[float] = []
    n = min(len(ecg), len(tonic), len(phasic))
    e = ecg[:n].astype(np.float64)
    t = tonic[:n].astype(np.float64)
    p = phasic[:n].astype(np.float64)

    def _zs(v: np.ndarray) -> np.ndarray:
        s = v.std()
        return (v - v.mean()) / (s + 1e-9)

    ez, tz, pz = _zs(e), _zs(t), _zs(p)

    # Pearson r at lag 0
    feats.append(float((ez * tz).mean()))
    feats.append(float((ez * pz).mean()))

    # Cross-correlation between ECG and phasic across +/- 2 seconds
    max_lag = int(min(2 * fs, n // 2 - 1))
    if max_lag > 1:
        cc = np.zeros(2 * max_lag + 1, dtype=np.float64)
        for k, lag in enumerate(range(-max_lag, max_lag + 1)):
            if lag < 0:
                a = ez[-lag:]; b = pz[: n + lag]
            elif lag > 0:
                a = ez[: n - lag]; b = pz[lag:]
            else:
                a = ez; b = pz
            if len(a) > 1:
                cc[k] = float((a * b).mean())
        idx = int(np.argmax(np.abs(cc)))
        feats.append(float(cc[idx]))                                # signed peak xcorr
        feats.append(float((idx - max_lag) / fs))                   # lag of peak (seconds)
        feats.append(float(np.abs(cc).max()))                       # absolute peak xcorr
    else:
        feats.extend([0.0, 0.0, 0.0])

    # Pointwise product statistics
    prod = e * p
    feats.append(float(np.mean(np.abs(prod))))
    feats.append(float(np.std(prod)))

    # Spectral coupling: compare LF (0.04–0.15 Hz) power in ECG vs phasic GSR
    nper = min(256, n)
    fE, pE = welch(e, fs=fs, nperseg=nper)
    fP, pP = welch(p, fs=fs, nperseg=nper)
    lf_mask_e = (fE >= 0.04) & (fE <= 0.15)
    lf_mask_p = (fP >= 0.04) & (fP <= 0.15)
    lf_e = float(pE[lf_mask_e].sum()) if lf_mask_e.any() else 0.0
    lf_p = float(pP[lf_mask_p].sum()) if lf_mask_p.any() else 0.0
    feats.append(lf_e)
    feats.append(lf_p)
    feats.append(float(lf_e / (lf_p + 1e-9)))

    # R-peak triggered phasic response: mean phasic value within +/- 0.2s of each R-peak
    win_r = int(0.2 * fs)
    peaks, _ = find_peaks(e, distance=int(0.4 * fs), prominence=0.5)
    if len(peaks) > 0 and win_r > 0:
        kicks = []
        for r_idx in peaks:
            s = max(0, r_idx - win_r)
            ed = min(n, r_idx + win_r)
            if ed > s:
                kicks.append(float(p[s:ed].mean()))
        if kicks:
            feats.append(float(np.mean(kicks)))
            feats.append(float(np.std(kicks)))
        else:
            feats.extend([0.0, 0.0])
    else:
        feats.extend([0.0, 0.0])

    return np.asarray(feats, dtype=np.float32)
