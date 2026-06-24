"""
Task 1.3: Inspection of validation_augmented
Saves sample grid to artifacts/exploration/
Run from inside solution/: python inspect_augmented.py
"""

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

BASE_DIR     = Path(__file__).parent
VAL_DIR      = BASE_DIR / "data" / "validation"
VAL_AUG_DIR  = BASE_DIR / "data" / "validation_augmented"
OUT_DIR      = BASE_DIR / "artifacts" / "exploration"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# load both splits
print("Loading data...")
df_val     = pd.read_parquet(VAL_DIR).reset_index(drop=True)
df_val_aug = pd.read_parquet(VAL_AUG_DIR).reset_index(drop=True)

print(f"  validation          : {len(df_val)} rows")
print(f"  validation_augmented: {len(df_val_aug)} rows")

print(f"\nClass distribution (augmented):")
print(df_val_aug["source_class"].value_counts().sort_index().to_string())

# pixel difference between first 20 pairs
print("\nPixel differences (first 20 rows, same index both splits)...")
diffs = []
for i in range(min(20, len(df_val), len(df_val_aug))):
    arr_o = np.array(Image.open(io.BytesIO(df_val.iloc[i]["image"])).convert("RGB"), dtype=np.float32)
    arr_a = np.array(Image.open(io.BytesIO(df_val_aug.iloc[i]["image"])).convert("RGB"), dtype=np.float32)
    diffs.append(np.abs(arr_o - arr_a).mean())
print(f"  Average pixel diff : {np.mean(diffs):.2f}  (0=identical, 73=very different)")
print(f"  NOTE: splits are NOT row-aligned -- different images in each split")

# sharpness comparison
print("\nSharpness (Laplacian variance, 50 images each)...")
sharp_orig, sharp_aug = [], []
for i in range(min(50, len(df_val), len(df_val_aug))):
    arr_o = np.array(Image.open(io.BytesIO(df_val.iloc[i]["image"])).convert("L"), dtype=np.float32)
    arr_a = np.array(Image.open(io.BytesIO(df_val_aug.iloc[i]["image"])).convert("L"), dtype=np.float32)
    sharp_orig.append(np.var(np.gradient(np.gradient(arr_o))[0]))
    sharp_aug.append(np.var(np.gradient(np.gradient(arr_a))[0]))
print(f"  Avg sharpness original  : {np.mean(sharp_orig):.4f}")
print(f"  Avg sharpness augmented : {np.mean(sharp_aug):.4f}")

# check how many augmented images are grayscale
print("\nChecking grayscale ratio in augmented split (sample 200)...")
n_gray = 0
sample_200 = df_val_aug.sample(min(200, len(df_val_aug)), random_state=42)
for _, row in sample_200.iterrows():
    img = Image.open(io.BytesIO(row["image"])).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    # grayscale images have R == G == B per pixel
    if np.allclose(arr[..., 0], arr[..., 1], atol=2) and np.allclose(arr[..., 1], arr[..., 2], atol=2):
        n_gray += 1
print(f"  Grayscale images : {n_gray}/200  ({100*n_gray/200:.1f}%)")

# sample grid — save BEFORE show
print("\nSaving sample grid...")
fig, axes = plt.subplots(3, 4, figsize=(14, 10))
fig.suptitle("validation_augmented — 12 random samples", fontsize=12)

samples = df_val_aug.sample(12, random_state=42)
for ax, (_, row) in zip(axes.flat, samples.iterrows()):
    img = Image.open(io.BytesIO(row["image"])).convert("RGB")
    label = "real" if row["source_class"] == 0 else "AI"
    ax.imshow(img)
    ax.set_title(f"cls={row['source_class']} ({label})  {img.size}", fontsize=8)
    ax.axis("off")

plt.tight_layout()
plt.savefig(OUT_DIR / "05_validation_augmented_samples.png", dpi=120, bbox_inches="tight")
plt.show()
print(f"Saved -> artifacts/exploration/05_validation_augmented_samples.png")