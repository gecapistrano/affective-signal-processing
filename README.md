<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge&logo=microsoft&logoColor=white" />
  <img src="https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge&logo=yandex&logoColor=black" />
</p>

<h1 align="center">Affective Signal Processing:<br>Classifying Emotions from Heart and Skin Activity<br>Using HGB, LightGBM, and CatBoost</h1>

<p align="center">
  <b>Multimodal Emotion Recognition from ECG and GSR Physiological Signals</b><br>
  Using the YAAD (Young Adult's Affective Data) with Gradient Boosting Algorithms
</p>

---

## Overview

This project implements a **multimodal emotion recognition system** that classifies human emotional states from two physiological signals:

- **ECG** (Electrocardiogram) — electrical activity of the heart
- **GSR** (Galvanic Skin Response) — skin conductance reflecting arousal

Rather than relying on deep learning architectures (which underperform on small physiological datasets), we extract **88 handcrafted domain-specific features** per signal window and train three distinct **gradient boosting classifiers**:

| Algorithm | Developer | Key Innovation |
|-----------|-----------|----------------|
| **HGB** (Histogram-based Gradient Boosting) | scikit-learn | Histogram binning for fast, accurate splits |
| **LightGBM** (Light Gradient Boosting Machine) | Microsoft Research | Leaf-wise growth with gradient-based sampling |
| **CatBoost** (Categorical Boosting) | Yandex Research | Ordered boosting with symmetric trees |

### Classification Tasks

| Task | Classes | Best Accuracy | Reference Paper |
|------|---------|---------------|-----------------|
| **8-class Emotion** | Happy, Sad, Fear, Anger, Neutral, Disgust, Surprise, Mixed | **80.97%** (HGB) | 66.64% |
| **4-class Valence-Arousal** | HVHA, HVLA, LVHA, LVLA | **80.57%** (HGB) | 69.66% |

All three algorithms **exceed the reference paper's CNN+LSTM baseline** by over 10 percentage points.

### Results

<p align="center">
  <img src="results/accuracy_comparison.png" alt="Accuracy of eight tree-ensemble models on the 8-class and 4-class tasks, all above the published CNN-LSTM baseline" width="100%">
</p>

Every model evaluated clears the published baseline on both tasks. Scores are
trial-level accuracy for the best seed; the figure is generated directly from
the committed JSON in `results/` via `python src/plot_results.py`, so the
numbers in this README cannot drift from the numbers in the repository.

Five models cross 80% on the 8-class task (HGB, ExtraTrees, LightGBM, the
hierarchical classifier, and the mega-ensemble), with HGB best at **80.97%**.
Across three seeds HGB averages 80.30% with a standard deviation of 0.50
points, so the result is stable rather than a lucky split.

---

## Project Structure

```
affective-signal-processing/
├── src/
│   ├── feature_extraction.py       # Signal I/O, preprocessing, 88-feature extraction
│   ├── ensemble_pipeline.py        # Ensemble training with optimized blending
│   ├── train_models.py             # Main 8-class / 4-class training pipeline
│   ├── train_4class.py             # Specialized 4-class multi-variant training
│   └── plot_results.py             # Renders the accuracy figure from results/
├── results/
│   ├── emotion_8class_results.json # 8-class accuracy scores across seeds
│   ├── four_class_results.json     # 4-class accuracy scores (10-seed run)
│   ├── four_class_push_results.json# 4-class push results (multi-variant)
│   └── accuracy_comparison.png     # Generated figure used in this README
├── DATASET/
│   ├── Raw Data/Multimodal/ECG/    # Raw ECG signals (.dat, 12 participants)
│   ├── Raw Data/Multimodal/GSR/    # Raw GSR signals (.dat, 12 participants)
│   └── Self-Annotation Labels/     # Emotion labels (.xlsx)
├── README.md
└── requirements.txt
```

---

## Getting Started

**Prerequisites:** Python 3.11+

```bash
# Clone the repository
git clone https://github.com/gecapistrano/affective-signal-processing.git
cd affective-signal-processing

# Install dependencies
pip install -r requirements.txt

# Run 8-class emotion training
cd src
python train_models.py --label emotion_8 --seeds 42 123 7

# Run 4-class valence-arousal training
python train_4class.py --seeds 88 42 123
```

Regenerate the results figure at any time from the committed scores:

```bash
python src/plot_results.py    # writes results/accuracy_comparison.png
```

The YAAD dataset is committed under `DATASET/`, so the pipeline runs end to end
with no external downloads.

---

## Feature Engineering Pipeline

Each 5-second signal window is transformed into **88 numerical features**:

```
ECG Features (40)              GSR Features (35)           Cross-Modal (13)
─────────────────              ─────────────────           ────────────────
Time-domain stats (10)         Tonic statistics (9)        ECG-GSR correlation (2)
Hjorth parameters (3)          Phasic statistics (8)       Cross-correlation (3)
R-peak / HRV metrics (8)      SCR peak features (7)       Joint magnitude (2)
Welch PSD features (7)        Phasic spectral (2)         Spectral coupling (3)
Nonlinear features (2)         Wavelet energies (5)        R-peak triggered (3)
Wavelet energies (5)           Extra spectral bands (5)
Extra spectral bands (5)       (Phasic decomposition)
```

---

## Methodology

1. **Preprocessing** — Bandpass filtering, baseline subtraction, z-score normalization, tonic/phasic decomposition (GSR)
2. **Windowing** — 640-sample windows (~5 sec) with 80-sample stride, yielding ~55 windows per trial
3. **Feature Extraction** — 88 features per window (time, frequency, wavelet, cross-modal)
4. **Class Balancing** — SMOTE oversampling + balanced class weights
5. **Training** — HGB, LightGBM, CatBoost with tuned hyperparameters
6. **Evaluation** — Trial-level soft voting and confidence-weighted aggregation across multiple seeds

---

## Dataset

**YAAD (Young Adult's Affective Data) Using ECG and GSR Signals**

- **Source:** [YAAD Dataset on Mendeley Data](https://data.mendeley.com/datasets/g2p7vwxyn2/4)
- **DOI:** 10.17632/g2p7vwxyn2.4
- **Contributors:** Muhammad Usman Akram, Muhammad Najam Dar, Amna Rahim
- **Participants:** 25 total (12 multimodal ECG+GSR, 13 single-modal ECG)
- **Signals:** ECG and GSR acquired using Shimmer3 wearable sensors at 128 Hz
- **Stimuli:** 21 video clips across 3 sessions, designed to elicit 7 emotional states
- **Labels:** Self-annotated valence, arousal, dominance, and categorical emotions
- **License:** CC BY 4.0

The dataset is included in this repository under `DATASET/` for reproducibility.

---

## Reference Study

This work builds upon and improves the baseline results reported in the original YAAD study:

> **Dar, M.N., Khawaja, S.G., Rahim, A., Rahim, A., Akram, M.U.** *"YAAD: Young Adult's Affective Data Using Wearable ECG and GSR Sensors."* IEEE ICACS 2022.
> [ResearchGate](https://www.researchgate.net/publication/361180210_YAAD_Young_Adult's_Affective_Data_Using_Wearable_ECG_and_GSR_sensors) | DOI: 10.1109/ICACS55311.2022.9787465
>
> Baseline: **66.64%** on 8-class and **69.66%** on 4-class using a CNN-LSTM architecture on **ECG signals only** (all 25 participants, 1-sec segments, 70/30 split).

Our approach differs by:
- Using **multimodal** input (ECG + GSR combined) instead of the ECG-only baseline
- Extracting **88 handcrafted physiological features** (time-domain, frequency-domain, wavelet, HRV, and cross-modal ECG-GSR coupling) vs. learning from raw 1-sec segments
- Employing **gradient boosting ensembles** (HGB, LightGBM, CatBoost) instead of the CNN-LSTM deep learning architecture
- Achieving **80%+ accuracy** on both tasks, exceeding the baseline by over 10 percentage points

---

## Tech Stack

| Component | Tool |
|-----------|------|
| Language | Python 3.11 |
| Core ML | scikit-learn (HGB, preprocessing, metrics) |
| Gradient Boosting | LightGBM, CatBoost, XGBoost |
| Signal Processing | SciPy (filtering, Welch PSD, peak detection) |
| Wavelet Analysis | PyWavelets |
| Class Balancing | imbalanced-learn (SMOTE) |
| Data Handling | NumPy, Pandas, openpyxl |

---

## License

The code in this repository is released under the [MIT License](LICENSE).
Third-party data attribution is recorded in [NOTICE](NOTICE).

The YAAD dataset redistributed under `DATASET/` is the work of Dar, Khawaja,
Rahim, Rahim, and Akram, and is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as published on
[Mendeley Data](https://data.mendeley.com/datasets/g2p7vwxyn2/4). CC BY 4.0
permits redistribution with attribution, which is given above and in the
Dataset section. The dataset is not covered by the MIT license and remains
under CC BY 4.0.

---

<p align="center"><i>Developed for empathic computing research — classifying emotions through the signals our bodies naturally produce.</i></p>
