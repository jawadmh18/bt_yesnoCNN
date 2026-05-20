# scripts/01_make_splits_yesno.py
# Deduplicates raw images by file-hash BEFORE splitting to prevent leakage.
# Then creates stratified TRAIN/TEST split (70/30) and writes:
#   data/processed/splits.csv
#
# Run:
#   python scripts/01_make_splits_yesno.py

from __future__ import annotations

from pathlib import Path
import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
YES_DIR = RAW_DIR / "yes"
NO_DIR = RAW_DIR / "no"

OUT_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_CSV = OUT_DIR / "splits.csv"

SEED = 42

# Supervisor requirement: 70% train / 30% test
TEST_SIZE = 0.30  # 30% test, 70% train

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def file_md5(p: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute MD5 of a file (fast + good enough for duplicate detection)."""
    h = hashlib.md5()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_images(folder: Path, label: int) -> pd.DataFrame:
    paths = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            paths.append(p)
    df = pd.DataFrame({"image_path": [str(p) for p in paths], "label": label})
    return df


def deduplicate_by_hash(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Deduplicate images by hash across BOTH classes (combined list).
    Keeps the first occurrence and drops later duplicates.
    Returns: (deduped_df, dropped_df_with_reason)
    """
    hashes = []
    for ip in df["image_path"].tolist():
        p = Path(ip)
        try:
            hashes.append(file_md5(p))
        except Exception:
            hashes.append(None)

    df = df.copy()
    df["md5"] = hashes

    # Drop files that failed hashing
    failed = df[df["md5"].isna()].copy()
    failed["drop_reason"] = "hash_failed"
    df_ok = df[df["md5"].notna()].copy()

    # Mark duplicates by md5
    dup_mask = df_ok.duplicated(subset=["md5"], keep="first")
    dropped_dups = df_ok[dup_mask].copy()
    dropped_dups["drop_reason"] = "duplicate_md5"

    deduped = df_ok[~dup_mask].copy()

    dropped = pd.concat([failed, dropped_dups], ignore_index=True)
    return deduped.reset_index(drop=True), dropped.reset_index(drop=True)


def stratified_train_test_split(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stratified split: train/test only (70/30 by default).
    """
    y = df["label"].astype(int)

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )

    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    test_df["split"] = "test"

    out = pd.concat([train_df, test_df], ignore_index=True)
    return out


def print_split_stats(df: pd.DataFrame):
    print("\nCounts per split:")
    print(df["split"].value_counts())

    print("\nPercentages:")
    print((df["split"].value_counts(normalize=True) * 100).round(2))

    print("\nClass distribution per split (0=NO, 1=YES):")
    print(pd.crosstab(df["split"], df["label"]))


def main():
    if not YES_DIR.exists() or not NO_DIR.exists():
        raise FileNotFoundError(
            f"Expected raw folders at:\n  {YES_DIR}\n  {NO_DIR}\n"
            "Check your dataset extraction."
        )

    yes_df = collect_images(YES_DIR, label=1)
    no_df = collect_images(NO_DIR, label=0)

    print(f"Found YES images: {len(yes_df)}")
    print(f"Found NO  images: {len(no_df)}")

    all_df = pd.concat([yes_df, no_df], ignore_index=True)

    # ---- Deduplicate before splitting ----
    deduped, dropped = deduplicate_by_hash(all_df)

    print("\n=== DEDUPLICATION ===")
    print(f"Total before: {len(all_df)}")
    print(f"Total after : {len(deduped)}")
    print(f"Dropped     : {len(dropped)}")

    if len(dropped) > 0:
        drop_csv = OUT_DIR / "dedupe_dropped.csv"
        dropped.to_csv(drop_csv, index=False)
        print("Saved dropped list:", drop_csv)

        print("\nExamples dropped:")
        print(dropped.head(10)[["image_path", "label", "drop_reason"]])

    # ---- 70/30 train/test split ----
    splits_df = stratified_train_test_split(deduped)

    # Save splits
    splits_df[["image_path", "label", "split"]].to_csv(SPLITS_CSV, index=False)
    print("\nSaved:", SPLITS_CSV)

    print_split_stats(splits_df)


if __name__ == "__main__":
    main()