# Project presentation guide (for groupmates)

Use this to explain the **empathic** project in class. Adjust timing: **3–5 min** full version, **1 min** if only intro is allowed.

---

## 1) One-sentence summary

We built a **YAAD ECG emotion recognition** pipeline, compared **three models** (CNN+LSTM, GNN, SVM) on the same preprocessed data, and reported **test accuracy, tuning strategy, and training plots** in `artifacts/`.

---

## 2) What problem we solve (15–20 sec)

- **Goal:** Classify **which emotion class** a short ECG window belongs to.
- **Data:** **YAAD** — single-modal **ECG** from `DATASET/Raw Data/Single Modal/ECG/`.
- **Why it matters:** Physiological signals can support affect-aware systems (health, HCI, education) when speech or video is not available or reliable.

---

## 3) What we did to the data (20–30 sec)

- Read each `.dat` file (comma-separated ECG samples).
- **Label:** We use the filename token **`v1` … `v7`** as **7 emotion classes** (mapped to integers 0–6 in code).
- **Segmentation:** Cut each long recording into **128-sample windows** (~1 second at 128 Hz), **stride 128** (non-overlapping windows).
- **Normalize:** Z-score per window so scale differences do not dominate learning.
- **Train / validation / test:** **70% / 15% / 15%**, stratified so each split keeps similar class ratios.
- **Scale of experiment:** Default training uses up to **30 windows per file**, **30 epochs** — see `artifacts/preliminary_results.json` for exact counts.

---

## 4) Three models — simple explanation (45–60 sec)

### CNN + LSTM

- **CNN** learns **local patterns** in the heartbeat waveform (like shape features).
- **LSTM** models **order over time** in the conv features.
- **Why it fits ECG:** ECG is a time series; CNN+LSTM is a common strong baseline for biosignals.

### GNN (Graph Neural Network)

- We turn each 128-sample window into a small **graph**: **16 nodes**, each node has **4 features** (mean, std, min, max of a short segment).
- **Edges:** A **chain** (each node connected to neighbors) + self-loops, then **normalized** adjacency.
- **Idea:** Model **relationships between segments** of the window, not only raw sequence in one path.

### SVM (Support Vector Machine)

- **Classical ML baseline.**
- Pipeline: **StandardScaler** → **PCA (16 components)** → **SVM** (RBF or linear in our grid).
- **Why include it:** Shows whether deep models beat a simpler, interpretable method.

---

## 5) Hyperparameters and tuning (20–30 sec)

- **CNN+LSTM and GNN:** **Manual trial-and-error** over a **small** set of configurations; we pick the one with **best validation accuracy**.
- **SVM:** **Manual grid search** over **C**, **gamma**, and **kernel** on the **validation** split; pick best validation accuracy.

All details and numbers: **`artifacts/preliminary_results.json`**.

---

## 6) Results to cite (read from JSON — do not memorize decimals)

Open **`artifacts/preliminary_results.json`** and read:

- **`cnn_lstm.test_acc`**, **`gnn.test_acc`**, **`svm.test_acc`**
- **`cnn_lstm.final_params`**, **`gnn.final_params`**, **`svm.final_params`**

**How to say it in plain words:**

> “On our validation-selected settings, CNN+LSTM achieved the highest test accuracy among the three models SVM was second, and GNN was lowest with our current graph design. The full numbers are in `preliminary_results.json`.”

(Replace with the exact three numbers from the file when presenting.)

---

## 7) Figures to show (what each plot means)

| File | What to say |
|------|-------------|
| `artifacts/cnn_lstm_training_curves.png` | Left: **loss** (lower is better). Right: **accuracy** (higher is better). Compare **train vs validation** to discuss overfitting. |
| `artifacts/gnn_training_curves.png` | Same layout; discuss whether validation tracks training. |
| `artifacts/svm_grid_search_results.png` | Bars = **validation accuracy** for each SVM setting; tallest bar = chosen configuration. |

---

## 8) How to run (if professor asks “can you reproduce?”)

From the repo root:

```bash
python -m pip install -r requirements.txt
python train_emotion_models.py
```

Defaults match the documented experiment (`epochs=30`, `max_windows_per_file=30`, output folder `artifacts/`).

---

## 9) Honest limitations (10–20 sec — looks mature)

- Labels come from **filename IDs (`v1..v7`)**, not the separate self-annotation spreadsheets (those were not in our cleaned dataset folder).
- **Subject-independent evaluation** (train/test by participant) is **not** implemented; future work could add it for stronger claims.
- **GNN** uses a **simple** graph; richer nodes/edges could improve results.

---

## 10) Full spoken script (~3 minutes)

You can read this almost verbatim and swap in the three test accuracies from `preliminary_results.json`.

> “Good morning. Our project is **ECG-based emotion classification** using the **YAAD** dataset. We focus on **single-modal ECG** from the YAAD raw files.  
>  
> We preprocess the signals by splitting them into **one-second windows**, normalizing each window, and assigning **seven classes** based on the **video ID** encoded in each filename. We split the data into **train, validation, and test** with stratified sampling so classes stay balanced.  
>  
> We implemented **three models** for comparison. First, **CNN plus LSTM**, which learns local waveform patterns with convolution and temporal structure with recurrence — this is a standard strong approach for physiological time series. Second, a **graph neural network** where each window is represented as a graph of segments with simple statistical node features; this tests whether relational structure helps beyond the CNN+LSTM pipeline. Third, a **support vector machine** with scaling and PCA as a **classical baseline**.  
>  
> For CNN+LSTM and GNN we used **manual hyperparameter trials** and selected settings by **validation accuracy**. For SVM we ran a **small grid** over cost, gamma, and kernel type, again choosing by validation accuracy.  
>  
> Our outputs are saved under **`artifacts/`**: a consolidated results file **`preliminary_results.json`** with metrics and parameters, plus **three figures** — training curves for CNN+LSTM and GNN, and a bar chart for SVM tuning.  
>  
> In our final run, **CNN+LSTM achieved the best test accuracy**, followed by **SVM**, then **GNN** with the current graph construction. The exact numbers are in the JSON file.  
>  
> Limitations include **labeling from filenames** rather than full annotation files, and **no participant-level split** yet. Future work could improve the graph representation and evaluation protocol.  
>  
> Thank you — we’re happy to take questions.”

---

## 11) Likely questions — short answers

**Q: Why is GNN lower?**  
A: Our graph uses **simple segment statistics**; it may lose fine waveform detail that CNN+LSTM keeps. Stronger node features or different graphs could help.

**Q: Why SVM between CNN+LSTM and GNN?**  
A: **PCA + RBF SVM** can fit this reduced feature space reasonably well; our **GNN design** may be too shallow for this task.

**Q: Is this “real-time”?**  
A: This repo **trains and evaluates** models; deployment latency was out of scope.

**Q: Where are the labels documented?**  
A: Class IDs **`v1`–`v7`** follow the YAAD naming; see **`dataset.note`** in `preliminary_results.json`.

---

## 12) Files your audience should see on screen

- `train_emotion_models.py` (scroll to **models** and **`main()`**)
- `artifacts/preliminary_results.json`
- The three **`artifacts/*.png`** plots

Good luck.
