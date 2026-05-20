# scripts/03_train_yesno_model.py
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from src.dataset_images import ImagePTDataset
from src.model_resnet18_1ch import build_resnet18_1ch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_CSV = PROJECT_ROOT / "data" / "processed" / "processed_index.csv"

MODEL_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"

BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
EPOCHS = 10
LR = 3e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 3
SEED = 42

# Internal validation fraction taken FROM the TRAIN split only
INTERNAL_VAL_FRAC = 0.20  # 20% of train used as validation


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def _get_label_from_item(item) -> int:
    # ImagePTDataset returns (x, y, pt_path)
    y = item[1]
    return int(float(y.item()))


def build_internal_split(train_ds: ImagePTDataset) -> tuple[Subset, Subset]:
    """
    Create internal train/val subsets from the TRAIN split only, stratified by label.
    This preserves the required 70/30 train/test split while still enabling validation.
    """
    # Access underlying dataframe to get labels without loading all tensors
    if not hasattr(train_ds, "df"):
        raise RuntimeError("ImagePTDataset must expose .df for stratified internal splitting.")

    labels = train_ds.df["label"].astype(int).to_numpy()
    indices = np.arange(len(train_ds))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=INTERNAL_VAL_FRAC,
        random_state=SEED,
        stratify=labels,
    )

    return Subset(train_ds, train_idx.tolist()), Subset(train_ds, val_idx.tolist())


def compute_pos_weight(train_subset: Subset):
    """
    pos_weight for BCEWithLogitsLoss: (neg / pos)
    Works on Subset(train_ds, indices)
    """
    ys = []
    base_ds = train_subset.dataset
    for idx in train_subset.indices:
        item = base_ds[idx]
        ys.append(_get_label_from_item(item))

    ys = np.array(ys, dtype=int)
    pos = int((ys == 1).sum())
    neg = int((ys == 0).sum())
    pos_weight = float(neg / max(pos, 1))
    return pos_weight, pos, neg


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs = []
    labels = []

    for batch in loader:
        # batch = (x, y, pt_path)
        x, y = batch[0], batch[1]
        x = x.to(device)

        logits = model(x).squeeze(1)
        p = torch.sigmoid(logits).detach().cpu().numpy()

        probs.extend(p.tolist())
        labels.extend(y.numpy().tolist())

    probs = np.array(probs)
    labels = np.array(labels)

    pr_auc = float(average_precision_score(labels, probs))
    roc_auc = float(roc_auc_score(labels, probs))
    return pr_auc, roc_auc


def save_internal_split_manifest(train_ds: ImagePTDataset, train_subset: Subset, val_subset: Subset):
    """
    Saves which TRAIN samples were used for internal train vs internal val.
    Script 04 will use this to compute VAL metrics + thresholds on VAL only.
    """
    df = train_ds.df.copy().reset_index(drop=True)
    df["internal_split"] = "internal_train"
    df.loc[val_subset.indices, "internal_split"] = "internal_val"

    out_path = LOG_DIR / "train_internal_split.csv"
    df[["pt_path", "label", "split", "internal_split"]].to_csv(out_path, index=False)
    print("Saved internal split manifest:", out_path)


def main():
    set_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print("Device:", device)
    print("Index CSV:", INDEX_CSV)

    # Use the real TRAIN split only (70%)
    train_ds_full = ImagePTDataset(INDEX_CSV, split="train")

    # Internal val is carved out of train only
    train_subset, val_subset = build_internal_split(train_ds_full)
    save_internal_split_manifest(train_ds_full, train_subset, val_subset)

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_resnet18_1ch(pretrained=False).to(device)

    pos_weight, pos, neg = compute_pos_weight(train_subset)
    print(f"Internal-train labels -> pos(YES)={pos}, neg(NO)={neg}, pos_weight={pos_weight:.3f}")

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_pr = -1.0
    best_path = MODEL_DIR / "resnet18_yesno_best.pth"
    history = []
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
        for batch in pbar:
            x, y = batch[0], batch[1]  # ignore pt_path
            x = x.to(device)
            y = y.to(device)

            optim.zero_grad()
            logits = model(x).squeeze(1)
            loss = loss_fn(logits, y)
            loss.backward()
            optim.step()

            running += loss.item()
            pbar.set_postfix(loss=float(loss.item()))

        train_loss = running / max(len(train_loader), 1)
        val_pr, val_roc = evaluate(model, val_loader, device)

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_pr_auc": float(val_pr),
            "val_roc_auc": float(val_roc),
        }
        history.append(row)

        print(f"[Epoch {epoch}] train_loss={train_loss:.4f}  val_PR-AUC={val_pr:.4f}  val_ROC-AUC={val_roc:.4f}")

        if val_pr > best_pr:
            best_pr = val_pr
            torch.save(model.state_dict(), best_path)
            print(f"  ✓ Saved best model: {best_path}")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping: no PR-AUC improvement for {EARLY_STOPPING_PATIENCE} epochs.")
                break

    hist_path = LOG_DIR / "train_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print("\nSaved history:", hist_path)
    print("Best val PR-AUC:", best_pr)
    print("Best model:", best_path)


if __name__ == "__main__":
    main()