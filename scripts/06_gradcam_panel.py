# scripts/06_gradcam_panel.py
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import cv2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model_resnet18_1ch import build_resnet18_1ch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "output"
GRADCAM_DIR = OUT_DIR / "gradcam"
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = PROJECT_ROOT / "models" / "resnet18_yesno_best.pth"
TEST_PRED_CSV = OUT_DIR / "predictions_test.csv"
THRESHOLDS_JSON = OUT_DIR / "thresholds.json"

NUM_EXAMPLES_PER_BUCKET = 2  # TP/TN/FP/FN each
ALPHA = 0.45  # overlay strength


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class GradCAM:
    """
    Grad-CAM for ResNet18 binary classifier (single logit).
    - target_class=1 explains "YES/tumour" evidence (use +logit)
    - target_class=0 explains "NO/normal" evidence  (use -logit)
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x: torch.Tensor, target_class: int = 1) -> np.ndarray:
        """
        x: [1,1,H,W]
        returns heatmap [H,W] in [0,1]
        """
        self.model.zero_grad()

        logits = self.model(x).squeeze(1)  # [1]
        score = logits[0] if target_class == 1 else -logits[0]
        score.backward(retain_graph=True)

        A = self.activations  # [1,C,h,w]
        G = self.gradients    # [1,C,h,w]

        weights = G.mean(dim=(2, 3), keepdim=True)        # [1,C,1,1]
        cam = (weights * A).sum(dim=1, keepdim=True)      # [1,1,h,w]
        cam = F.relu(cam)

        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam


def to_uint8_gray(img_2d: np.ndarray) -> np.ndarray:
    g = img_2d.astype(np.float32)
    g = g - g.min()
    g = g / (g.max() + 1e-8)
    return (g * 255).astype(np.uint8)


def heatmap_to_color(heatmap: np.ndarray) -> np.ndarray:
    hm = np.clip(heatmap, 0.0, 1.0)
    hm = (hm * 255).astype(np.uint8)
    return cv2.applyColorMap(hm, cv2.COLORMAP_JET)


def overlay_heatmap(gray_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    raw_u8 = to_uint8_gray(gray_img)
    raw_bgr = cv2.cvtColor(raw_u8, cv2.COLOR_GRAY2BGR)
    cam_color = heatmap_to_color(heatmap)
    return cv2.addWeighted(cam_color, alpha, raw_bgr, 1 - alpha, 0)


def _bucket_tables(df: pd.DataFrame, threshold: float):
    """
    Create bucket tables at image level.
    Returns dict bucket->DataFrame.
    """
    tmp = df.copy()
    tmp["y_true"] = tmp["y_true"].astype(int)
    tmp["y_prob"] = tmp["y_prob"].astype(float)
    tmp["y_pred"] = (tmp["y_prob"].to_numpy() >= threshold).astype(int)

    buckets = {
        "TP": tmp[(tmp.y_true == 1) & (tmp.y_pred == 1)].sort_values("y_prob", ascending=False),
        "TN": tmp[(tmp.y_true == 0) & (tmp.y_pred == 0)].sort_values("y_prob", ascending=True),
        "FP": tmp[(tmp.y_true == 0) & (tmp.y_pred == 1)].sort_values("y_prob", ascending=False),
        "FN": tmp[(tmp.y_true == 1) & (tmp.y_pred == 0)].sort_values("y_prob", ascending=True),
    }
    return buckets


def select_examples_force_24(df: pd.DataFrame, threshold: float, n: int = 2):
    """
    Select exactly n examples per bucket.
    If a bucket has fewer than n, fill using "near-miss" cases:
      - FP fillers: NO cases with highest probability (closest to being FP)
      - FN fillers: YES cases with lowest probability (closest to being FN)
      - TP fillers: YES cases with highest probability
      - TN fillers: NO cases with lowest probability

    Returns list of tuples:
      (bucket, pt_path, y_true, y_pred, y_prob)
    """
    buckets = _bucket_tables(df, threshold)

    # Helper pools for filling
    pool_yes_high = df[df["y_true"].astype(int) == 1].copy()
    pool_yes_high["y_prob"] = pool_yes_high["y_prob"].astype(float)
    pool_yes_high = pool_yes_high.sort_values("y_prob", ascending=False)

    pool_yes_low = df[df["y_true"].astype(int) == 1].copy()
    pool_yes_low["y_prob"] = pool_yes_low["y_prob"].astype(float)
    pool_yes_low = pool_yes_low.sort_values("y_prob", ascending=True)

    pool_no_high = df[df["y_true"].astype(int) == 0].copy()
    pool_no_high["y_prob"] = pool_no_high["y_prob"].astype(float)
    pool_no_high = pool_no_high.sort_values("y_prob", ascending=False)

    pool_no_low = df[df["y_true"].astype(int) == 0].copy()
    pool_no_low["y_prob"] = pool_no_low["y_prob"].astype(float)
    pool_no_low = pool_no_low.sort_values("y_prob", ascending=True)

    selected = []
    used_pt = set()

    def take_rows(bucket_name: str, tbl: pd.DataFrame, k: int):
        out = []
        for _, r in tbl.iterrows():
            ptp = r.get("pt_path", "")
            ptp = "" if pd.isna(ptp) else str(ptp)
            if not ptp or ptp in used_pt:
                continue
            out.append((bucket_name, ptp, int(r["y_true"]), int(r.get("y_pred", (float(r["y_prob"]) >= threshold))), float(r["y_prob"])))
            used_pt.add(ptp)
            if len(out) >= k:
                break
        return out

    # 1) Take true bucket members first
    for b in ["TP", "TN", "FP", "FN"]:
        selected.extend(take_rows(b, buckets[b], n))

    # 2) Fill deficits deterministically
    def count_bucket(b):
        return sum(1 for x in selected if x[0] == b)

    # If FP is short: fill with NO-high (most likely FP-ish)
    while count_bucket("FP") < n:
        needed = n - count_bucket("FP")
        selected.extend(take_rows("FP", pool_no_high, needed))

    # If FN is short: fill with YES-low (most likely FN-ish)
    while count_bucket("FN") < n:
        needed = n - count_bucket("FN")
        selected.extend(take_rows("FN", pool_yes_low, needed))

    # If TP is short: fill with YES-high
    while count_bucket("TP") < n:
        needed = n - count_bucket("TP")
        selected.extend(take_rows("TP", pool_yes_high, needed))

    # If TN is short: fill with NO-low
    while count_bucket("TN") < n:
        needed = n - count_bucket("TN")
        selected.extend(take_rows("TN", pool_no_low, needed))

    # Final sanity: exactly 4*n items
    # (If dataset is extremely tiny, this could still fail, but yours is 450 test rows so it's safe.)
    selected = selected[: (4 * n)]
    return selected


def main():
    # Wipe old outputs
    for f in GRADCAM_DIR.glob("*.png"):
        f.unlink()

    if not TEST_PRED_CSV.exists():
        raise FileNotFoundError(f"Missing {TEST_PRED_CSV}. Run script 04 first.")
    if not THRESHOLDS_JSON.exists():
        raise FileNotFoundError(f"Missing {THRESHOLDS_JSON}. Run script 04 first.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing {MODEL_PATH}. Run script 03 first.")

    device = get_device()
    print("Device:", device)

    with open(THRESHOLDS_JSON, "r") as f:
        th = json.load(f)
    balanced_t = float(th["balanced_threshold"])
    print("Using balanced threshold:", balanced_t)

    df = pd.read_csv(TEST_PRED_CSV)
    required_cols = {"pt_path", "y_true", "y_prob", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"predictions_test.csv missing columns: {missing}")

    selected = select_examples_force_24(df, threshold=balanced_t, n=NUM_EXAMPLES_PER_BUCKET)
    print("Selected examples:", len(selected))
    for s in selected:
        print(s)

    # Load model
    model = build_resnet18_1ch(pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    cam_engine = GradCAM(model, model.layer4)

    saved = 0
    for bucket, pt_path_str, y_true, y_pred, y_prob in selected:
        pt_path = Path(pt_path_str)
        if not pt_path.exists():
            print(f"[WARN] missing pt file: {pt_path}")
            continue

        payload = torch.load(pt_path, map_location="cpu")
        x = payload["image"].unsqueeze(0).to(device)            # [1,1,H,W]
        img = payload["image"][0].numpy().astype(np.float32)    # [H,W]

        heat = cam_engine(x, target_class=y_pred)

        raw_u8 = to_uint8_gray(img)
        raw_bgr = cv2.cvtColor(raw_u8, cv2.COLOR_GRAY2BGR)
        cam_color = heatmap_to_color(heat)
        overlay = overlay_heatmap(img, heat, alpha=ALPHA)

        uid = pt_path.stem  # unique per tensor file
        base = f"{bucket}_{uid}_true{y_true}_pred{y_pred}_p{y_prob:.3f}"

        cv2.imwrite(str(GRADCAM_DIR / f"{base}_raw.png"), raw_bgr)
        cv2.imwrite(str(GRADCAM_DIR / f"{base}_cam.png"), cam_color)
        cv2.imwrite(str(GRADCAM_DIR / f"{base}_overlay.png"), overlay)
        saved += 3

    expected = 4 * NUM_EXAMPLES_PER_BUCKET * 3
    actual = len(list(GRADCAM_DIR.glob("*.png")))

    print("Saved Grad-CAM outputs (raw/cam/overlay) to:", GRADCAM_DIR)
    print("Total PNG files written:", saved)
    print("PNG files present in folder:", actual)

    if actual != expected:
        raise RuntimeError(
            f"Expected {expected} PNG files but found {actual}. "
            f"Some samples may have been missing on disk."
        )


if __name__ == "__main__":
    main()