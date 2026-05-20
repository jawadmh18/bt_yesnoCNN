from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_CSV = OUT_DIR / "predictions_internal_val.csv"
TEST_CSV = OUT_DIR / "predictions_test.csv"

ECE_BINS = 15
MAX_ITERS = 200
LR = 0.01


def set_plot_style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    probs = probs.astype(np.float64)
    labels = labels.astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi) if i == 0 else (probs > lo) & (probs <= hi)
        n_bin = int(mask.sum())
        if n_bin == 0:
            continue
        conf = float(probs[mask].mean())
        acc = float(labels[mask].mean())
        ece += abs(conf - acc) * (n_bin / n)

    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = probs.astype(np.float64)
    labels = labels.astype(np.float64)
    return float(np.mean((probs - labels) ** 2))


def reliability_plot(probs: np.ndarray, labels: np.ndarray, out_path: Path, n_bins: int, title: str):
    set_plot_style()
    probs = probs.astype(np.float64)
    labels = labels.astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    confs, accs = [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi) if i == 0 else (probs > lo) & (probs <= hi)
        if int(mask.sum()) == 0:
            continue
        confs.append(float(probs[mask].mean()))
        accs.append(float(labels[mask].mean()))

    plt.figure(figsize=(6.2, 4.4))
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.3, label="Perfect calibration")
    plt.plot(confs, accs, marker="o", linewidth=2.2, label="Model")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.xlabel("Mean predicted probability (confidence)")
    plt.ylabel("Empirical positive rate")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend(loc="upper left")
    save_fig(out_path)


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        t = self.temperature.clamp(min=0.05)
        return logits / t


def fit_temperature_on_val(val_probs: np.ndarray, val_labels: np.ndarray) -> float:
    eps = 1e-6
    p = np.clip(val_probs.astype(np.float64), eps, 1 - eps)
    logits = np.log(p / (1 - p)).astype(np.float32)
    y = val_labels.astype(np.float32)

    logits_t = torch.tensor(logits)
    y_t = torch.tensor(y)

    scaler = TemperatureScaler()
    optimizer = torch.optim.LBFGS([scaler.temperature], lr=LR, max_iter=MAX_ITERS)
    loss_fn = nn.BCEWithLogitsLoss()

    def closure():
        optimizer.zero_grad()
        scaled_logits = scaler(logits_t)
        loss = loss_fn(scaled_logits, y_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(scaler.temperature.detach().cpu().item())


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    eps = 1e-6
    p = np.clip(probs.astype(np.float64), eps, 1 - eps)
    logits = np.log(p / (1 - p))
    scaled = logits / max(T, 1e-6)
    out = 1.0 / (1.0 + np.exp(-scaled))
    return out.astype(np.float32)


def main():
    if not VAL_CSV.exists() or not TEST_CSV.exists():
        raise FileNotFoundError("Run scripts/04_eval_yesno_model.py first to generate predictions CSVs.")

    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)

    val_probs = val_df["y_prob"].to_numpy().astype(np.float32)
    val_labels = val_df["y_true"].to_numpy().astype(int)

    test_probs = test_df["y_prob"].to_numpy().astype(np.float32)
    test_labels = test_df["y_true"].to_numpy().astype(int)

    # Before
    val_ece_before = ece_score(val_probs, val_labels, ECE_BINS)
    test_ece_before = ece_score(test_probs, test_labels, ECE_BINS)
    val_brier_before = brier_score(val_probs, val_labels)
    test_brier_before = brier_score(test_probs, test_labels)

    reliability_plot(val_probs, val_labels, OUT_DIR / "reliability_val_before.png",
                     ECE_BINS, f"Reliability (INTERNAL-VAL) before | ECE={val_ece_before:.4f}")
    reliability_plot(test_probs, test_labels, OUT_DIR / "reliability_test_before.png",
                     ECE_BINS, f"Reliability (TEST) before | ECE={test_ece_before:.4f}")

    # Fit on internal-val only
    T = fit_temperature_on_val(val_probs, val_labels)

    # Apply
    val_cal = apply_temperature(val_probs, T)
    test_cal = apply_temperature(test_probs, T)

    # After
    val_ece_after = ece_score(val_cal, val_labels, ECE_BINS)
    test_ece_after = ece_score(test_cal, test_labels, ECE_BINS)
    val_brier_after = brier_score(val_cal, val_labels)
    test_brier_after = brier_score(test_cal, test_labels)

    reliability_plot(val_cal, val_labels, OUT_DIR / "reliability_val_after.png",
                     ECE_BINS, f"Reliability (INTERNAL-VAL) after | ECE={val_ece_after:.4f}")
    reliability_plot(test_cal, test_labels, OUT_DIR / "reliability_test_after.png",
                     ECE_BINS, f"Reliability (TEST) after | ECE={test_ece_after:.4f}")

    # Save calibrated CSVs
    val_out = val_df.copy()
    test_out = test_df.copy()
    val_out["y_prob_cal"] = val_cal
    test_out["y_prob_cal"] = test_cal

    val_out.to_csv(OUT_DIR / "predictions_internal_val_calibrated.csv", index=False)
    test_out.to_csv(OUT_DIR / "predictions_test_calibrated.csv", index=False)

    summary = {
        "temperature": T,
        "val_ece_before": val_ece_before,
        "val_ece_after": val_ece_after,
        "test_ece_before": test_ece_before,
        "test_ece_after": test_ece_after,
        "val_brier_before": val_brier_before,
        "val_brier_after": val_brier_after,
        "test_brier_before": test_brier_before,
        "test_brier_after": test_brier_after,
        "ece_bins": ECE_BINS,
        "val_source": "internal_val_from_train",
    }

    with open(OUT_DIR / "calibration_temperature.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved:", OUT_DIR / "calibration_temperature.json")
    print(f"Temperature T: {T:.6f}")
    print(f"VAL  ECE before/after: {val_ece_before:.4f} -> {val_ece_after:.4f}")
    print(f"TEST ECE before/after: {test_ece_before:.4f} -> {test_ece_after:.4f}")


if __name__ == "__main__":
    main()