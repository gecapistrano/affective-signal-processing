import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from torch.utils.data import DataLoader, Dataset


DEFAULT_LABEL_MAP = {
    1: "emotion_1",
    2: "emotion_2",
    3: "emotion_3",
    4: "emotion_4",
    5: "emotion_5",
    6: "emotion_6",
    7: "emotion_7",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_label_from_filename(path: Path) -> int:
    # Expected format includes "v<id>", e.g., ECGdata_s1p1v4.dat
    stem = path.stem
    v_idx = stem.rfind("v")
    if v_idx == -1:
        raise ValueError(f"Could not parse label from filename: {path.name}")
    return int(stem[v_idx + 1 :])


def load_signal(path: Path) -> np.ndarray:
    txt = path.read_text(encoding="utf-8").strip()
    values = np.array([float(x) for x in txt.split(",") if x], dtype=np.float32)
    return values


def zscore_window(x: np.ndarray) -> np.ndarray:
    std = x.std()
    if std < 1e-6:
        return np.zeros_like(x)
    return (x - x.mean()) / std


def segment_signal(signal: np.ndarray, window_size: int, stride: int) -> List[np.ndarray]:
    windows = []
    for start in range(0, len(signal) - window_size + 1, stride):
        windows.append(signal[start : start + window_size])
    return windows


def load_dataset(
    dataset_root: Path,
    window_size: int,
    stride: int,
    max_windows_per_file: int,
) -> Tuple[np.ndarray, np.ndarray]:
    ecg_dir = dataset_root / "Raw Data" / "Single Modal" / "ECG"
    files = sorted(ecg_dir.glob("*.dat"))
    if not files:
        raise FileNotFoundError(f"No .dat files found in {ecg_dir}")

    x_all: List[np.ndarray] = []
    y_all: List[int] = []

    for fp in files:
        label_id = parse_label_from_filename(fp)
        signal = load_signal(fp)
        windows = segment_signal(signal, window_size=window_size, stride=stride)
        if max_windows_per_file > 0:
            windows = windows[:max_windows_per_file]
        for w in windows:
            x_all.append(zscore_window(w))
            y_all.append(label_id - 1)

    x = np.stack(x_all, axis=0)
    y = np.array(y_all, dtype=np.int64)
    return x, y


class ECGDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class CNNLSTM(nn.Module):
    def __init__(self, n_classes: int, conv_channels: int, lstm_hidden: int, dropout: float):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(conv_channels, conv_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels * 2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=conv_channels * 2,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden, n_classes)

    def forward(self, x):
        # x: [B, T]
        x = x.unsqueeze(1)  # [B,1,T]
        feat = self.conv(x)  # [B,C,T']
        feat = feat.transpose(1, 2)  # [B,T',C]
        out, _ = self.lstm(feat)
        out = out[:, -1, :]
        out = self.drop(out)
        return self.fc(out)


class SimpleGCN(nn.Module):
    def __init__(self, in_features: int, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.w1 = nn.Linear(in_features, hidden, bias=False)
        self.w2 = nn.Linear(hidden, hidden, bias=False)
        self.cls = nn.Linear(hidden, n_classes)
        self.drop = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def graph_conv(self, x, a_hat, layer):
        # x: [B, N, F], a_hat: [N,N]
        support = layer(x)
        return torch.matmul(a_hat, support)

    def forward(self, x_nodes, a_hat):
        h = self.graph_conv(x_nodes, a_hat, self.w1)
        h = self.relu(h)
        h = self.drop(h)
        h = self.graph_conv(h, a_hat, self.w2)
        h = self.relu(h)
        pooled = h.mean(dim=1)
        return self.cls(pooled)


def make_graph_features(x: np.ndarray, n_nodes: int = 16) -> np.ndarray:
    # Convert each 1D window (length 128) to graph node features [N,4]
    seg_len = x.shape[1] // n_nodes
    feats = []
    for sample in x:
        nodes = []
        for i in range(n_nodes):
            seg = sample[i * seg_len : (i + 1) * seg_len]
            nodes.append(
                [
                    float(seg.mean()),
                    float(seg.std()),
                    float(seg.min()),
                    float(seg.max()),
                ]
            )
        feats.append(nodes)
    return np.array(feats, dtype=np.float32)


def chain_adj(n_nodes: int) -> torch.Tensor:
    a = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for i in range(n_nodes):
        a[i, i] = 1.0
        if i > 0:
            a[i, i - 1] = 1.0
        if i < n_nodes - 1:
            a[i, i + 1] = 1.0
    d = np.diag(1.0 / np.sqrt(a.sum(axis=1) + 1e-8))
    a_hat = d @ a @ d
    return torch.tensor(a_hat, dtype=torch.float32)


@dataclass
class History:
    train_loss: List[float]
    val_loss: List[float]
    train_acc: List[float]
    val_acc: List[float]


def run_epoch(model, loader, criterion, optimizer, device, extra=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss = 0.0
    preds, trues = [], []
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            if extra is None:
                logits = model(xb)
            else:
                logits = model(xb, extra)
            loss = criterion(logits, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(xb)
            preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            trues.append(yb.detach().cpu().numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    acc = accuracy_score(y_true, y_pred)
    return total_loss / len(loader.dataset), acc


def train_torch_model(
    model,
    train_loader,
    val_loader,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    extra=None,
) -> History:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = History([], [], [], [])
    for _ in range(epochs):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, extra=extra)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, None, device, extra=extra)
        history.train_loss.append(tr_loss)
        history.val_loss.append(va_loss)
        history.train_acc.append(tr_acc)
        history.val_acc.append(va_acc)
    return history


def plot_history(history: History, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history.train_loss, label="train_loss")
    ax[0].plot(history.val_loss, label="val_loss")
    ax[0].set_title(f"{title} Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].legend()

    ax[1].plot(history.train_acc, label="train_acc")
    ax[1].plot(history.val_acc, label="val_acc")
    ax[1].set_title(f"{title} Accuracy")
    ax[1].set_xlabel("Epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_svm_results(results: List[Dict], out_path: Path) -> None:
    means = [r["val_acc"] for r in results]
    labels = [f"C={r['params']['C']},g={r['params']['gamma']},k={r['params']['kernel']}" for r in results]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(len(means)), means)
    ax.set_xticks(range(len(means)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("CV Accuracy")
    ax.set_title("SVM Grid Search Accuracy")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, default="DATASET")
    parser.add_argument("--out_dir", type=str, default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window_size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--max_windows_per_file", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x, y = load_dataset(
        dataset_root=Path(args.dataset_root),
        window_size=args.window_size,
        stride=args.stride,
        max_windows_per_file=args.max_windows_per_file,
    )
    n_classes = len(np.unique(y))

    # stratified split train/val/test
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, random_state=args.seed, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=args.seed, stratify=y_temp
    )

    # ---------------- CNN + LSTM tuning ----------------
    print("Starting CNN+LSTM tuning...", flush=True)
    cnn_trials = [
        {"conv_channels": 16, "lstm_hidden": 32, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4},
        {"conv_channels": 32, "lstm_hidden": 64, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4},
    ]

    train_loader = DataLoader(ECGDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ECGDataset(x_val, y_val), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(ECGDataset(x_test, y_test), batch_size=args.batch_size, shuffle=False)

    cnn_results = []
    best_cnn = None
    best_cnn_val = -math.inf
    best_cnn_hist = None

    for trial in cnn_trials:
        print(f"CNN trial: {trial}", flush=True)
        model = CNNLSTM(
            n_classes=n_classes,
            conv_channels=trial["conv_channels"],
            lstm_hidden=trial["lstm_hidden"],
            dropout=trial["dropout"],
        ).to(device)
        hist = train_torch_model(
            model,
            train_loader,
            val_loader,
            epochs=args.epochs,
            lr=trial["lr"],
            weight_decay=trial["weight_decay"],
            device=device,
        )
        val_acc = hist.val_acc[-1]
        cnn_results.append({"params": trial, "val_acc": val_acc})
        if val_acc > best_cnn_val:
            best_cnn_val = val_acc
            best_cnn = model
            best_cnn_hist = hist

    cnn_test_loss, cnn_test_acc = run_epoch(best_cnn, test_loader, nn.CrossEntropyLoss(), None, device)
    plot_history(best_cnn_hist, out_dir / "cnn_lstm_training_curves.png", "CNN+LSTM")
    cnn_section = {
        "tuning_strategy": "manual trial-and-error with small candidate set",
        "tested_values": cnn_results,
        "final_params": max(cnn_results, key=lambda t: t["val_acc"])["params"],
        "test_loss": float(cnn_test_loss),
        "test_acc": float(cnn_test_acc),
        "curve_file": str(out_dir / "cnn_lstm_training_curves.png"),
        "history": {
            "train_loss": best_cnn_hist.train_loss,
            "val_loss": best_cnn_hist.val_loss,
            "train_acc": best_cnn_hist.train_acc,
            "val_acc": best_cnn_hist.val_acc,
        },
    }
    with (out_dir / "cnn_lstm_results.json").open("w", encoding="utf-8") as f:
        json.dump(cnn_section, f, indent=2)
    print(f"CNN+LSTM done. test_acc={cnn_test_acc:.4f}", flush=True)

    # ---------------- GNN tuning ----------------
    x_train_g = make_graph_features(x_train)
    x_val_g = make_graph_features(x_val)
    x_test_g = make_graph_features(x_test)
    a_hat = chain_adj(n_nodes=x_train_g.shape[1]).to(device)

    print("Starting GNN tuning...", flush=True)
    gnn_trials = [
        {"hidden": 32, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4},
        {"hidden": 64, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4},
    ]

    train_loader_g = DataLoader(ECGDataset(x_train_g, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader_g = DataLoader(ECGDataset(x_val_g, y_val), batch_size=args.batch_size, shuffle=False)
    test_loader_g = DataLoader(ECGDataset(x_test_g, y_test), batch_size=args.batch_size, shuffle=False)

    gnn_results = []
    best_gnn = None
    best_gnn_val = -math.inf
    best_gnn_hist = None

    for trial in gnn_trials:
        print(f"GNN trial: {trial}", flush=True)
        model = SimpleGCN(in_features=4, hidden=trial["hidden"], n_classes=n_classes, dropout=trial["dropout"]).to(
            device
        )
        hist = train_torch_model(
            model,
            train_loader_g,
            val_loader_g,
            epochs=args.epochs,
            lr=trial["lr"],
            weight_decay=trial["weight_decay"],
            device=device,
            extra=a_hat,
        )
        val_acc = hist.val_acc[-1]
        gnn_results.append({"params": trial, "val_acc": val_acc})
        if val_acc > best_gnn_val:
            best_gnn_val = val_acc
            best_gnn = model
            best_gnn_hist = hist

    gnn_test_loss, gnn_test_acc = run_epoch(
        best_gnn, test_loader_g, nn.CrossEntropyLoss(), None, device, extra=a_hat
    )
    plot_history(best_gnn_hist, out_dir / "gnn_training_curves.png", "GNN")
    gnn_section = {
        "tuning_strategy": "manual trial-and-error with small candidate set",
        "tested_values": gnn_results,
        "final_params": max(gnn_results, key=lambda t: t["val_acc"])["params"],
        "test_loss": float(gnn_test_loss),
        "test_acc": float(gnn_test_acc),
        "curve_file": str(out_dir / "gnn_training_curves.png"),
        "history": {
            "train_loss": best_gnn_hist.train_loss,
            "val_loss": best_gnn_hist.val_loss,
            "train_acc": best_gnn_hist.train_acc,
            "val_acc": best_gnn_hist.val_acc,
        },
    }
    with (out_dir / "gnn_results.json").open("w", encoding="utf-8") as f:
        json.dump(gnn_section, f, indent=2)
    print(f"GNN done. test_acc={gnn_test_acc:.4f}", flush=True)

    # ---------------- SVM tuning (manual grid on validation set) ----------------
    print("Starting SVM manual grid search...", flush=True)
    scaler = StandardScaler()
    pca = PCA(n_components=16, random_state=args.seed)
    x_train_s = pca.fit_transform(scaler.fit_transform(x_train))
    x_val_s = pca.transform(scaler.transform(x_val))
    x_test_s = pca.transform(scaler.transform(x_test))

    svm_candidates = [
        {"C": 0.1, "gamma": "scale", "kernel": "rbf"},
        {"C": 1.0, "gamma": "scale", "kernel": "rbf"},
        {"C": 0.1, "gamma": "scale", "kernel": "linear"},
        {"C": 1.0, "gamma": "scale", "kernel": "linear"},
    ]
    svm_results = []
    best_svm = None
    best_svm_val = -math.inf
    best_svm_params = None
    for cand in svm_candidates:
        print(f"SVM trial: {cand}", flush=True)
        if cand["kernel"] == "linear":
            model = LinearSVC(C=cand["C"], max_iter=2000, dual=True)
        else:
            model = SVC(C=cand["C"], gamma=cand["gamma"], kernel=cand["kernel"], cache_size=500)
        model.fit(x_train_s, y_train)
        val_pred = model.predict(x_val_s)
        val_acc = accuracy_score(y_val, val_pred)
        svm_results.append({"params": cand, "val_acc": float(val_acc)})
        print(f"   -> val_acc={val_acc:.4f}", flush=True)
        if val_acc > best_svm_val:
            best_svm_val = val_acc
            best_svm = model
            best_svm_params = cand

    svm_pred = best_svm.predict(x_test_s)
    svm_test_acc = accuracy_score(y_test, svm_pred)
    plot_svm_results(svm_results, out_dir / "svm_grid_search_results.png")
    print(f"SVM best={best_svm_params} test_acc={svm_test_acc:.4f}", flush=True)
    svm_section = {
        "tuning_strategy": "manual grid search using hold-out validation set",
        "tested_values": {"C": [0.1, 1.0], "gamma": ["scale"], "kernel": ["rbf", "linear"]},
        "trials": svm_results,
        "final_params": best_svm_params,
        "best_val_score": float(best_svm_val),
        "test_acc": float(svm_test_acc),
        "report": classification_report(y_test, svm_pred, output_dict=True, zero_division=0),
        "curve_file": str(out_dir / "svm_grid_search_results.png"),
    }
    with (out_dir / "svm_results.json").open("w", encoding="utf-8") as f:
        json.dump(svm_section, f, indent=2)

    # Save reports
    np.savez_compressed(
        out_dir / "dataset_split_info.npz",
        x_train_shape=np.array(x_train.shape),
        x_val_shape=np.array(x_val.shape),
        x_test_shape=np.array(x_test.shape),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )

    report = {
        "dataset": {
            "samples_total": int(len(x)),
            "window_size": args.window_size,
            "stride": args.stride,
            "max_windows_per_file": args.max_windows_per_file,
            "class_count": int(n_classes),
            "label_map": DEFAULT_LABEL_MAP,
            "note": "Labels derived from file name token v1..v7. Update mapping as needed.",
        },
        "cnn_lstm": {
            "tuning_strategy": "manual trial-and-error with small candidate set",
            "tested_values": cnn_results,
            "final_params": max(cnn_results, key=lambda t: t["val_acc"])["params"],
            "test_loss": float(cnn_test_loss),
            "test_acc": float(cnn_test_acc),
            "curve_file": str(out_dir / "cnn_lstm_training_curves.png"),
        },
        "gnn": {
            "tuning_strategy": "manual trial-and-error with small candidate set",
            "tested_values": gnn_results,
            "final_params": max(gnn_results, key=lambda t: t["val_acc"])["params"],
            "test_loss": float(gnn_test_loss),
            "test_acc": float(gnn_test_acc),
            "curve_file": str(out_dir / "gnn_training_curves.png"),
        },
        "svm": {
            "tuning_strategy": "manual grid search using hold-out validation set",
            "tested_values": {
                "C": [0.1, 1.0],
                "gamma": ["scale"],
                "kernel": ["rbf", "linear"],
            },
            "trials": svm_results,
            "final_params": best_svm_params,
            "best_val_score": float(best_svm_val),
            "test_acc": float(svm_test_acc),
            "report": classification_report(y_test, svm_pred, output_dict=True, zero_division=0),
            "curve_file": str(out_dir / "svm_grid_search_results.png"),
        },
    }

    with (out_dir / "preliminary_results.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
