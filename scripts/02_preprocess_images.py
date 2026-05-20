# scripts/02_preprocess_images.py
"""
Preprocess the Yes/No brain tumour image dataset into PyTorch-ready tensors.

Input:
  data/processed/splits.csv with columns: image_path,label,split

Processing:
  - Load image (OpenCV)
  - Convert to grayscale
  - Resize to TARGET_HW
  - Normalize to [0,1] then standardize (z-score) per-image

Output:
  data/processed/{train|val|test}/*.pt
  data/processed/processed_index.csv with columns:
    pt_path, image_path, label, split, H, W

Run:
  python scripts/02_preprocess_images.py
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
import torch
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "splits.csv"
OUT_ROOT = PROJECT_ROOT / "data" / "processed"
OUT_INDEX_CSV = OUT_ROOT / "processed_index.csv"

# Settings
TARGET_HW = (192, 192)  # (H, W) keep consistent with your other repo
SEED = 42


def stable_id_from_path(p: str) -> str:
    """Stable short ID for filenames, avoids collisions across folders."""
    h = hashlib.md5(p.encode("utf-8")).hexdigest()[:12]
    return h


def load_gray(path: str) -> np.ndarray:
    """Load image as grayscale float32."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img.astype(np.float32)


def resize(img_hw: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize (H,W) -> (targetH,targetW)."""
    target_h, target_w = target_hw
    return cv2.resize(img_hw, (target_w, target_h), interpolation=cv2.INTER_AREA).astype(np.float32)


def normalize(img_hw: np.ndarray) -> np.ndarray:
    """
    Normalize:
      1) scale to [0,1]
      2) z-score per image (stable, common baseline)
    """
    x = img_hw
    x = x - x.min()
    x = x / (x.max() + 1e-8)
    mean = float(x.mean())
    std = float(x.std())
    if std < 1e-6:
        std = 1.0
    x = (x - mean) / std
    return x.astype(np.float32)


def save_pt(out_path: Path, image_hw: np.ndarray, label: int, image_path: str, split: str):
    """
    Save a single example as:
      image: torch.float32 [1,H,W]  (1 channel)
      label: int
      metadata
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image": torch.from_numpy(image_hw).unsqueeze(0).float(),  # [1,H,W]
        "label": int(label),
        "image_path": image_path,
        "split": split,
        "H": int(image_hw.shape[0]),
        "W": int(image_hw.shape[1]),
    }
    torch.save(payload, out_path)


def main() -> None:
    if not SPLITS_CSV.exists():
        raise FileNotFoundError(f"Missing {SPLITS_CSV}. Run scripts/01_make_splits_yesno.py first.")

    df = pd.read_csv(SPLITS_CSV)

    required = {"image_path", "label", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"splits.csv missing columns: {missing}")

    rows = []
    problems = []

    for i, r in df.iterrows():
        img_path = str(r["image_path"])
        label = int(r["label"])
        split = str(r["split"])

        try:
            img = load_gray(img_path)
            img = resize(img, TARGET_HW)
            img = normalize(img)

            file_id = stable_id_from_path(img_path)
            out_file = OUT_ROOT / split / f"{split}_{label}_{file_id}.pt"

            save_pt(out_file, img, label, img_path, split)

            rows.append({
                "pt_path": str(out_file),
                "image_path": img_path,
                "label": label,
                "split": split,
                "H": TARGET_HW[0],
                "W": TARGET_HW[1],
            })

        except Exception as e:
            problems.append({"image_path": img_path, "split": split, "error": str(e)})

        if (i + 1) % 250 == 0:
            print(f"Processed {i+1}/{len(df)} images...")

    idx = pd.DataFrame(rows)
    idx.to_csv(OUT_INDEX_CSV, index=False)
    print("\n=== DONE ===")
    print("Saved processed tensors under:", OUT_ROOT)
    print("Saved index:", OUT_INDEX_CSV)
    print("Total processed samples:", len(idx))

    if problems:
        prob_path = OUT_ROOT / "preprocess_problems.csv"
        pd.DataFrame(problems).to_csv(prob_path, index=False)
        print("Problems logged to:", prob_path)
        print("Number of issues:", len(problems))


if __name__ == "__main__":
    main()