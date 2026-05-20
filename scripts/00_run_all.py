"""
scripts/00_run_all.py

One-click runner for the bt_yesno project that executes the full pipeline in order
and bundles all key outputs (CSVs, JSON, figures, Grad-CAM) into a timestamped
deliverables folder. Optionally creates a .zip of that deliverables folder.

Run:
  python scripts/00_run_all.py
"""

from __future__ import annotations

from pathlib import Path
import json
import shutil
import subprocess
import sys
import os
from datetime import datetime


# =============================================================================
# PROJECT PATHS (adjust only if your project folder name/location changes)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"


# =============================================================================
# TOGGLES (useful when re-running to save time)
# =============================================================================
RUN_SPLITS = True        # 01_make_splits_yesno.py
RUN_PREPROCESS = True    # 02_preprocess_images.py
RUN_TRAIN = True         # 03_train_yesno_model.py
RUN_EVAL = True          # 04_eval_yesno_model.py
RUN_CALIBRATE = True     # 05_calibrate_temperature.py
RUN_GRADCAM = True       # 06_gradcam_panel.py
ZIP_DELIVERABLES = True  # Create a .zip of the deliverables folder


# =============================================================================
# PIPELINE ORDER (PID-style reproducible)
# =============================================================================
PIPELINE = [
    ("01_make_splits_yesno.py", RUN_SPLITS),
    ("02_preprocess_images.py", RUN_PREPROCESS),
    ("03_train_yesno_model.py", RUN_TRAIN),
    ("04_eval_yesno_model.py", RUN_EVAL),
    ("05_calibrate_temperature.py", RUN_CALIBRATE),
    ("06_gradcam_panel.py", RUN_GRADCAM),
]


def run_script(script_name: str) -> None:
    """
    Run a single pipeline script with PYTHONPATH set to the project root,
    so imports like `from src...` work when launched from a subprocess.
    """
    script_path = SCRIPTS_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script: {script_path}")

    print(f"\n=== Running {script_name} ===")

    env = dict(**os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT) + (":" + env["PYTHONPATH"] if "PYTHONPATH" in env else "")

    subprocess.run([sys.executable, str(script_path)], check=True, env=env)


def copy_if_exists(src: Path, dst: Path) -> None:
    """Copy a file or folder into the deliverables bundle; warn if missing."""
    if not src.exists():
        print(f"  [WARN] Missing: {src}")
        return

    dst.parent.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def build_deliverables_bundle() -> Path:
    """
    Gather key pipeline outputs into a single timestamped folder under output/.
    Also writes SUMMARY.json and optionally creates a zip archive.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    deliver_dir = OUTPUT_DIR / f"deliverables_{ts}"
    deliver_dir.mkdir(parents=True, exist_ok=True)

    # ---- Data evidence ----
    copy_if_exists(PROCESSED_DIR / "splits.csv", deliver_dir / "splits.csv")
    copy_if_exists(PROCESSED_DIR / "processed_index.csv", deliver_dir / "processed_index.csv")

    # ---- Model + training logs ----
    copy_if_exists(MODELS_DIR / "resnet18_yesno_best.pth", deliver_dir / "models" / "resnet18_yesno_best.pth")
    copy_if_exists(LOGS_DIR / "train_history.json", deliver_dir / "logs" / "train_history.json")

    # ---- Evaluation outputs ----
    copy_if_exists(OUTPUT_DIR / "predictions_val.csv", deliver_dir / "predictions_val.csv")
    copy_if_exists(OUTPUT_DIR / "predictions_test.csv", deliver_dir / "predictions_test.csv")
    copy_if_exists(OUTPUT_DIR / "thresholds.json", deliver_dir / "thresholds.json")
    copy_if_exists(OUTPUT_DIR / "report.json", deliver_dir / "report.json")

    for fn in [
        "pr_curve_val.png",
        "pr_curve_test.png",
        "roc_curve_val.png",
        "roc_curve_test.png",
    ]:
        copy_if_exists(OUTPUT_DIR / fn, deliver_dir / "figures" / fn)

    # ---- Calibration outputs ----
    copy_if_exists(OUTPUT_DIR / "calibration_temperature.json", deliver_dir / "calibration_temperature.json")
    copy_if_exists(OUTPUT_DIR / "predictions_val_calibrated.csv", deliver_dir / "predictions_val_calibrated.csv")
    copy_if_exists(OUTPUT_DIR / "predictions_test_calibrated.csv", deliver_dir / "predictions_test_calibrated.csv")

    for fn in [
        "reliability_val_before.png",
        "reliability_val_after.png",
        "reliability_test_before.png",
        "reliability_test_after.png",
    ]:
        copy_if_exists(OUTPUT_DIR / fn, deliver_dir / "figures" / fn)

    # ---- Grad-CAM outputs ----
    copy_if_exists(OUTPUT_DIR / "gradcam", deliver_dir / "gradcam")

    # ---- Quick summary JSON ----
    summary = {
        "created_at": ts,
        "project_root": str(PROJECT_ROOT),
        "deliverables_folder": str(deliver_dir),
    }

    report_path = OUTPUT_DIR / "report.json"
    if report_path.exists():
        with open(report_path, "r") as f:
            report = json.load(f)
        summary["auc"] = report.get("auc", {})
        summary["thresholds_chosen_on_val"] = report.get("thresholds_chosen_on_val", {})
        summary["test_metrics_balanced"] = report.get("test_metrics_balanced", {})
        summary["test_metrics_high_sensitivity"] = report.get("test_metrics_high_sensitivity", {})

    with open(deliver_dir / "SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Deliverables bundle created ===")
    print(deliver_dir)

    if ZIP_DELIVERABLES:
        shutil.make_archive(str(deliver_dir), "zip", root_dir=deliver_dir)
        print("Zipped to:", deliver_dir.with_suffix(".zip"))

    return deliver_dir


def main() -> None:
    """Run the pipeline and produce a deliverables bundle."""
    if not PROJECT_ROOT.exists():
        raise FileNotFoundError(f"PROJECT_ROOT not found: {PROJECT_ROOT}")

    for script_name, should_run in PIPELINE:
        if should_run:
            run_script(script_name)
        else:
            print(f"\n=== Skipping {script_name} (disabled) ===")

    build_deliverables_bundle()


if __name__ == "__main__":
    main()