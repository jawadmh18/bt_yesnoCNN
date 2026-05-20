from __future__ import annotations

from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset


class ImagePTDataset(Dataset):
    """
    Loads preprocessed .pt files produced by scripts/02_preprocess_images.py

    processed_index.csv must contain:
      pt_path, label, split

    Returns:
      x: torch.float32 [1,H,W]
      y: torch.float32 scalar (0/1) for BCEWithLogitsLoss
      pt_path: str (path to the .pt file)  <-- needed for Grad-CAM script
    """

    def __init__(self, index_csv, split: str):
        index_csv = Path(index_csv)
        if not index_csv.exists():
            raise FileNotFoundError(f"Index CSV not found: {index_csv}")

        self.df = pd.read_csv(index_csv)

        # Accept either 'label' or 'Grade' (just in case)
        if "label" not in self.df.columns and "Grade" in self.df.columns:
            self.df = self.df.rename(columns={"Grade": "label"})

        required = {"pt_path", "label", "split"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"processed_index.csv missing columns: {missing}")

        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        self.split = split

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pt_path = str(row["pt_path"])
        payload = torch.load(pt_path, map_location="cpu")

        x = payload["image"].float()  # [1,H,W]
        y = torch.tensor(int(payload["label"]), dtype=torch.float32)  # scalar float

        return x, y, pt_path