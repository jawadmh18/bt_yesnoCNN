from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

# Ensure `src/...` imports work when running: python scripts/04_eval_yesno_model.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset_images import ImagePTDataset
from src.model_resnet18_1ch import build_resnet18_1ch


# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_CSV = PROJECT_ROOT / "data" / "processed" / "processed_index.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "resnet18_yesno_best.pth"

OUT_DIR = PROJECT_ROOT / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INTERNAL_SPLIT_CSV = OUT_DIR / "train_internal_split.csv"

# =============================================================================
# CONFIG
# =============================================================================
BATCH_SIZE = 64
SEED = 42
VAL_FRACTION_FROM_TRAIN = 0.20  # internal val used only for threshold selection


# =============================================================================
# Plot styling (poster-friendly)
# =============================================================================
plt.rcParams.update(
    {
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "font.size": 12,
        "axes.titlesize": 18,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _style_axes(ax):
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_split(split: str, device: torch.device) -> pd.DataFrame:
    """
    Runs inference on a split and returns a dataframe of per-image predictions.

    Output columns:
      - pt_path
      - y_true
      - y_prob (sigmoid probability for class YES)
      - split
    """
    ds = ImagePTDataset(INDEX_CSV, split=split)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = build_resnet18_1ch(pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    rows: list[dict] = []

    for batch in loader:
        # dataset returns (x, y, pt_path)
        if isinstance(batch, (tuple, list)) and len(batch) >= 3:
            x, y, pt_paths = batch[0], batch[1], batch[2]
        elif isinstance(batch, (tuple, list)) and len(batch) == 2:
            x, y = batch
            pt_paths = [""] * len(y)
        else:
            raise ValueError("Unexpected batch format from dataloader")

        x = x.to(device)
        logits = model(x).squeeze(1)
        probs = torch.sigmoid(logits).detach().cpu().numpy()

        y_np = y.detach().cpu().numpy().astype(int)

        for i in range(len(probs)):
            rows.append(
                {
                    "pt_path": str(pt_paths[i]) if pt_paths[i] is not None else "",
                    "y_true": int(y_np[i]),
                    "y_prob": float(probs[i]),
                    "split": split,
                }
            )

    return pd.DataFrame(rows)


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, t: float) -> dict:
    pred = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        "threshold": float(t),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall_sensitivity": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
    }


def find_thresholds_on_val(val_df: pd.DataFrame) -> dict:
    """
    Choose thresholds on INTERNAL-VAL only:
    - balanced: threshold that maximises F1
    - high_sensitivity: recall >= 0.95 with best specificity (then precision)
    """
    y = val_df["y_true"].to_numpy().astype(int)
    p = val_df["y_prob"].to_numpy()

    thresholds = np.linspace(0.0, 1.0, 1001)

    # Balanced (max F1)
    best_f1 = -1.0
    best_bal_t = 0.5
    for t in thresholds:
        m = metrics_at_threshold(y, p, t)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_bal_t = t

    # High sensitivity (target recall)
    target_recall = 0.95
    best_hs_t = None
    best_spec = -1.0
    best_prec = -1.0

    for t in thresholds:
        m = metrics_at_threshold(y, p, t)
        if m["recall_sensitivity"] < target_recall:
            continue

        spec = m["specificity"]
        prec = m["precision"]

        better = False
        if spec > best_spec:
            better = True
        elif abs(spec - best_spec) < 1e-12 and prec > best_prec:
            better = True
        elif abs(spec - best_spec) < 1e-12 and abs(prec - best_prec) < 1e-12 and best_hs_t is not None and t > best_hs_t:
            better = True

        if better:
            best_spec = spec
            best_prec = prec
            best_hs_t = t

    if best_hs_t is None:
        best_gap = 999.0
        best_hs_t = 0.0
        for t in thresholds:
            m = metrics_at_threshold(y, p, t)
            gap = abs(m["recall_sensitivity"] - target_recall)
            if gap < best_gap:
                best_gap = gap
                best_hs_t = t

    return {
        "balanced_threshold": float(best_bal_t),
        "balanced_best_f1_val": float(best_f1),
        "high_sens_threshold": float(best_hs_t),
        "high_sens_target_recall": float(target_recall),
        "val_fraction_from_train": float(VAL_FRACTION_FROM_TRAIN),
        "seed": int(SEED),
    }


def plot_pr_roc(df: pd.DataFrame, tag: str) -> tuple[float, float]:
    y = df["y_true"].to_numpy().astype(int)
    p = df["y_prob"].to_numpy().astype(float)

    # PR
    prec, rec, _ = precision_recall_curve(y, p)
    pr_auc = float(average_precision_score(y, p))
    baseline = float(y.mean())  # prevalence (no-skill PR baseline)

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.plot(rec, prec, linewidth=2.2, label=f"Model (AUC={pr_auc:.4f})")
    ax.hlines(baseline, 0, 1, linestyles="--", linewidth=1.5, label=f"No-skill (π={baseline:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR Curve ({tag.upper()})")
    _style_axes(ax)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"pr_curve_{tag}.png", bbox_inches="tight")
    plt.close(fig)

    # ROC
    fpr, tpr, _ = roc_curve(y, p)
    roc_auc = float(roc_auc_score(y, p))

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.plot(fpr, tpr, linewidth=2.2, label=f"Model (AUC={roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve ({tag.upper()})")
    _style_axes(ax)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"roc_curve_{tag}.png", bbox_inches="tight")
    plt.close(fig)

    return pr_auc, roc_auc


def main() -> None:
    set_seed(SEED)

    device = get_device()
    print("Device:", device)
    print("Model:", MODEL_PATH)

    if not INDEX_CSV.exists():
        raise FileNotFoundError(f"Missing processed index: {INDEX_CSV}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {MODEL_PATH}")

    # -------------------------------------------------------------------------
    # INTERNAL split (from TRAIN) for threshold selection only
    # -------------------------------------------------------------------------
    train_df_full = pd.read_csv(INDEX_CSV)
    train_df_full = train_df_full[train_df_full["split"] == "train"].reset_index(drop=True)

    # stratify on label
    y_train_full = train_df_full["label"].astype(int).to_numpy()
    idx = np.arange(len(train_df_full))

    idx_it, idx_val = train_test_split(
        idx,
        test_size=VAL_FRACTION_FROM_TRAIN,
        random_state=SEED,
        stratify=y_train_full,
    )

    internal_rows = []
    for i in idx_it:
        internal_rows.append({"pt_path": train_df_full.loc[i, "pt_path"], "internal_split": "internal_train"})
    for i in idx_val:
        internal_rows.append({"pt_path": train_df_full.loc[i, "pt_path"], "internal_split": "internal_val"})

    pd.DataFrame(internal_rows).to_csv(INTERNAL_SPLIT_CSV, index=False)
    print("Saved internal split manifest:", INTERNAL_SPLIT_CSV)
    print("Internal-train size:", len(idx_it))
    print("Internal-val   size:", len(idx_val))

    # -------------------------------------------------------------------------
    # Predict INTERNAL-VAL + TEST
    # -------------------------------------------------------------------------
    internal_val_df = train_df_full.loc[idx_val, ["pt_path", "label"]].copy()
    internal_val_df = internal_val_df.rename(columns={"label": "y_true"})
    internal_val_df["split"] = "internal_val"

    # Predict internal-val by loading .pt files directly through dataset wrapper:
    # easiest route: temporarily write an index CSV for internal-val
    tmp_internal_csv = OUT_DIR / "tmp_internal_val_index.csv"
    tmp = internal_val_df.rename(columns={"y_true": "label"})[["pt_path", "label"]].copy()
    tmp["split"] = "internal_val"
    tmp.to_csv(tmp_internal_csv, index=False)

    # Monkey: use ImagePTDataset which reads from a CSV with pt_path,label,split
    val_ds = ImagePTDataset(tmp_internal_csv, split="internal_val")
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_resnet18_1ch(pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    rows_val = []
    with torch.no_grad():
        for batch in val_loader:
            x, y, pt_paths = batch[0], batch[1], batch[2]
            x = x.to(device)
            logits = model(x).squeeze(1)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            y_np = y.detach().cpu().numpy().astype(int)
            for i in range(len(probs)):
                rows_val.append(
                    {
                        "pt_path": str(pt_paths[i]),
                        "y_true": int(y_np[i]),
                        "y_prob": float(probs[i]),
                        "split": "internal_val",
                    }
                )
    val_df = pd.DataFrame(rows_val)

    test_df = predict_split("test", device)

    val_csv = OUT_DIR / "predictions_internal_val.csv"
    test_csv = OUT_DIR / "predictions_test.csv"
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print("Saved:", val_csv)
    print("Saved:", test_csv)

    # -------------------------------------------------------------------------
    # Curves + AUC (poster-ready)
    # -------------------------------------------------------------------------
    val_pr, val_roc = plot_pr_roc(val_df, "internal_val")
    test_pr, test_roc = plot_pr_roc(test_df, "test")

    # -------------------------------------------------------------------------
    # Thresholds on INTERNAL-VAL only
    # -------------------------------------------------------------------------
    thresholds = find_thresholds_on_val(val_df)
    with open(OUT_DIR / "thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)

    bal_t = thresholds["balanced_threshold"]
    hs_t = thresholds["high_sens_threshold"]

    test_bal = metrics_at_threshold(test_df["y_true"].to_numpy(), test_df["y_prob"].to_numpy(), bal_t)
    test_hs = metrics_at_threshold(test_df["y_true"].to_numpy(), test_df["y_prob"].to_numpy(), hs_t)

    report = {
        "auc": {
            "internal_val_pr_auc": val_pr,
            "internal_val_roc_auc": val_roc,
            "test_pr_auc": test_pr,
            "test_roc_auc": test_roc,
        },
        "thresholds_chosen_on_internal_val_only": thresholds,
        "test_metrics_balanced": test_bal,
        "test_metrics_high_sensitivity": test_hs,
    }

    with open(OUT_DIR / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== RESULTS ===")
    print(f"INTERNAL-VAL  PR-AUC={val_pr:.4f}  ROC-AUC={val_roc:.4f}")
    print(f"TEST          PR-AUC={test_pr:.4f}  ROC-AUC={test_roc:.4f}")

    print("\nThresholds (chosen on INTERNAL-VAL only):")
    print(thresholds)

    print("\nTEST metrics @ balanced threshold:")
    print(test_bal)

    print("\nTEST metrics @ high-sensitivity threshold:")
    print(test_hs)

    print("\nSaved outputs to:", OUT_DIR)

    # Cleanup temp csv
    try:
        tmp_internal_csv.unlink()
    except Exception:
        pass


if __name__ == "__main__":
    main()