"""
AMLS 2026 - Task 1.1: Data Exploration and Cleaning
-----------------------------------------------------
Two modes:

    # explore only -- saves plots, prints stats, no cleaning
    python clean.py --explore

    # clean only -- grader calls this
    python clean.py --timeout_seconds 600

Exploration findings:
  - 29,688 images, 6 classes perfectly balanced (4,948 each)
  - Binary split: 4,948 real vs 24,740 AI (1:5 ratio)
  - All AI images are fixed-size squares: classes 1-3,5 at 320x320,
    class 4 (DALL-E 3) at 270x270 -- zero variance
  - Real images vary: 156-640px wide, 128-640px tall, non-square
  - Resolution alone would trivially separate classes -- must eliminate
  - No corrupt or unreadable images found

Cleaning steps (deterministic):
  1. Decode each image from raw bytes
  2. Center-crop to square (removes aspect ratio signal)
  3. Resize to 224x224 using LANCZOS (removes resolution signal,
     good size for CPU-friendly CNN training)
  4. Skip any image that fails to decode (defensive, none expected)
  5. Save cleaned dataset to artifacts/cleaned/train.parquet
"""

import io
import argparse
import time
import colorsys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ----------------------------------------------------------------
# CLI
# ----------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds", type=int, default=600)
parser.add_argument("--explore", action="store_true",
                    help="Run exploration and save plots. Does not clean.")
args = parser.parse_args()

START_TIME  = time.time()
TIMEOUT     = args.timeout_seconds
TARGET_SIZE = 224

CLASS_NAMES = {
    0: "Real",
    1: "SD 2.1",
    2: "SDXL",
    3: "SD 3",
    4: "DALL-E 3",
    5: "Midjourney",
}

# ----------------------------------------------------------------
# Paths
# ----------------------------------------------------------------
BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR / "data" / "train"
EXPL_DIR  = BASE_DIR / "artifacts" / "exploration"
CLEAN_DIR = BASE_DIR / "artifacts" / "cleaned"

# ----------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------
def decode_image(raw_bytes):
    return Image.open(io.BytesIO(raw_bytes)).convert("RGB")


def center_crop_square(img: Image.Image) -> Image.Image:
    """Crop the largest centered square from an image."""
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top  = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def clean_image(raw_bytes: bytes):
    """
    Decode -> center-crop -> resize -> re-encode as JPEG.
    Returns None if the image cannot be decoded.
    """
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        img = center_crop_square(img)
        img = img.resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        return buf.getvalue()
    except Exception:
        return None


def time_left():
    return TIMEOUT - (time.time() - START_TIME)


# ================================================================
# EXPLORATION
# ================================================================
def run_exploration(df: pd.DataFrame):
    EXPL_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 55)
    print("Exploration")
    print("=" * 55)

    # ----------------------------------------------------------------
    # 1. Class distribution
    # ----------------------------------------------------------------
    print("\n[1/4] Class distribution...")
    source_counts = df["source_class"].value_counts().sort_index()
    binary_counts = df["source_class"].apply(
        lambda x: 0 if x == 0 else 1
    ).value_counts().sort_index()

    print(f"  Source classes:\n{source_counts.to_string()}")
    print(f"\n  Binary (real=0 / ai=1):\n{binary_counts.to_string()}")
    print(f"\n  AI:real ratio: {binary_counts[1]/binary_counts[0]:.1f}:1")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(
        [CLASS_NAMES[i] for i in source_counts.index],
        source_counts.values,
        color=["#378ADD" if i == 0 else "#D85A30" for i in source_counts.index],
    )
    axes[0].set_title("Source class distribution (6 classes)")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=15)
    for i, v in enumerate(source_counts.values):
        axes[0].text(i, v + 30, str(v), ha="center", fontsize=9)

    axes[1].bar(["Real (0)", "AI (1)"], binary_counts.values,
                color=["#378ADD", "#D85A30"])
    axes[1].set_title("Binary class distribution")
    axes[1].set_ylabel("Count")
    for i, v in enumerate(binary_counts.values):
        axes[1].text(i, v + 30, str(v), ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(EXPL_DIR / "01_class_distribution.png", dpi=120)
    plt.close()
    print(f"  Saved -> artifacts/exploration/01_class_distribution.png")

    # ----------------------------------------------------------------
    # 2. Image size distribution per class
    # ----------------------------------------------------------------
    print("\n[2/4] Image size distribution per class...")
    records = []
    for _, row in df.iterrows():
        img = decode_image(row["image"])
        w, h = img.size
        records.append({
            "source_class": row["source_class"],
            "width":        w,
            "height":       h,
            "aspect_ratio": round(w / h, 3),
        })
    size_df = pd.DataFrame(records)

    print(size_df.groupby("source_class")[["width", "height"]].agg(
        ["min", "max", "median"]
    ).to_string())
    print("\n  NOTE: All AI classes have zero size variance -- resolution is a shortcut!")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for cls_id, color, name in [(0, "#378ADD", "Real"), (1, "#D85A30", "AI")]:
        sub = size_df[
            size_df["source_class"].apply(lambda x: 0 if x == 0 else 1) == cls_id
        ]
        axes[0].hist(sub["width"],        bins=30, alpha=0.6, label=name, color=color, density=True)
        axes[1].hist(sub["height"],       bins=30, alpha=0.6, label=name, color=color, density=True)
        axes[2].hist(sub["aspect_ratio"], bins=30, alpha=0.6, label=name, color=color, density=True)

    for ax, title in zip(axes, ["Width (px)", "Height (px)", "Aspect ratio (w/h)"]):
        ax.set_title(title)
        ax.legend()

    plt.suptitle("Image size distributions: Real vs AI", y=1.02)
    plt.tight_layout()
    plt.savefig(EXPL_DIR / "02_size_distribution.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> artifacts/exploration/02_size_distribution.png")

    # ----------------------------------------------------------------
    # 3. Colour statistics
    # ----------------------------------------------------------------
    print("\n[3/4] Colour statistics...")
    colour_records = []
    for _, row in df.sample(min(3000, len(df)), random_state=42).iterrows():
        img = decode_image(row["image"]).resize((64, 64))
        arr = np.array(img, dtype=np.float32) / 255.0
        r, g, b = arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()
        _, s, v = colorsys.rgb_to_hsv(r, g, b)
        colour_records.append({
            "label":      0 if row["source_class"] == 0 else 1,
            "saturation": s,
            "brightness": v,
            "contrast":   arr.std(),
        })
    col_df = pd.DataFrame(colour_records)

    print(col_df.groupby("label")[["saturation", "brightness", "contrast"]].mean().to_string())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for metric, ax, title in [
        ("saturation", axes[0], "Saturation"),
        ("brightness", axes[1], "Brightness"),
        ("contrast",   axes[2], "Contrast (std)"),
    ]:
        for label, color, name in [(0, "#378ADD", "Real"), (1, "#D85A30", "AI")]:
            vals = col_df[col_df["label"] == label][metric]
            ax.hist(vals, bins=30, alpha=0.55, label=name, density=True, color=color)
        ax.set_title(title)
        ax.legend(fontsize=8)

    plt.suptitle("Colour statistics: Real vs AI", y=1.02)
    plt.tight_layout()
    plt.savefig(EXPL_DIR / "03_colour_stats.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> artifacts/exploration/03_colour_stats.png")

    # ----------------------------------------------------------------
    # 4. Sample image grid
    # ----------------------------------------------------------------
    print("\n[4/4] Saving sample image grid...")
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    fig.suptitle("Sample images per class (3 per class)", fontsize=13)

    for col, cls_id in enumerate(range(6)):
        subset  = df[df["source_class"] == cls_id]
        samples = subset.sample(3, random_state=42)
        for row_idx in range(3):
            ax  = axes[row_idx][col]
            img = decode_image(samples.iloc[row_idx]["image"])
            ax.imshow(img)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(CLASS_NAMES[cls_id], fontsize=9)

    plt.tight_layout()
    plt.savefig(EXPL_DIR / "04_sample_grid.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> artifacts/exploration/04_sample_grid.png")

    print(f"\nAll plots saved to: {EXPL_DIR.resolve()}")


# ================================================================
# CLEANING
# ================================================================
def run_cleaning(df: pd.DataFrame):
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE = CLEAN_DIR / "train.parquet"

    print("=" * 55)
    print("Cleaning")
    print("=" * 55)
    print(f"\nTarget size : {TARGET_SIZE}x{TARGET_SIZE}")
    print(f"Timeout     : {TIMEOUT}s\n")

    cleaned_images = []
    cleaned_labels = []
    skipped        = 0

    for i, row in enumerate(df.itertuples(index=False), start=1):

        if time_left() < 30:
            print(f"  Timeout approaching -- stopping at row {i}, writing partial output.")
            break

        cleaned = clean_image(row.image)

        if cleaned is None:
            skipped += 1
            continue

        cleaned_images.append(cleaned)
        cleaned_labels.append(0 if row.source_class == 0 else 1)

        if i % 1000 == 0:
            elapsed = time.time() - START_TIME
            print(f"  {i:,}/{len(df):,} processed  "
                  f"{elapsed:.0f}s elapsed, ~{time_left():.0f}s remaining")

    print("\nSaving...")
    out_df = pd.DataFrame({
        "image":        cleaned_images,
        "binary_label": pd.array(cleaned_labels, dtype="int8"),
    })
    out_df.to_parquet(OUT_FILE, index=False)

    n_real        = sum(1 for l in cleaned_labels if l == 0)
    n_ai          = sum(1 for l in cleaned_labels if l == 1)
    elapsed_total = time.time() - START_TIME

    print(f"\n--- Done ---")
    print(f"  Total cleaned : {len(out_df):,}")
    print(f"  Skipped       : {skipped} (corrupt/unreadable)")
    print(f"  Real (0)      : {n_real:,}  ({100*n_real/len(out_df):.1f}%)")
    print(f"  AI   (1)      : {n_ai:,}  ({100*n_ai/len(out_df):.1f}%)")
    print(f"  Output size   : {OUT_FILE.stat().st_size / 1024**2:.1f} MB")
    print(f"  Time elapsed  : {elapsed_total:.1f}s")
    print(f"  Saved to      : {OUT_FILE}")


# ================================================================
# ENTRY POINT
# ================================================================
if __name__ == "__main__":
    print("Loading training data...")
    df = pd.read_parquet(DATA_DIR)
    print(f"  Loaded {len(df):,} rows\n")

    if args.explore:
        run_exploration(df)
    else:
        run_cleaning(df)