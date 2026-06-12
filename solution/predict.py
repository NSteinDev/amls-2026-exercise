"""
AMLS 2026 - Task 1.2: Inference / Prediction
---------------------------------------------
Loads the trained logistic regression model and calibrated threshold
from artifacts/task02/, runs inference on data/predict/, and writes
predictions to artifacts/task02/predictions.csv.

Run:
    python predict.py --timeout_seconds 600
"""

import io
import time
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.fftpack import dct
import colorsys

# ----------------------------------------------------------------
# CLI
# ----------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds", type=int, default=600)
args = parser.parse_args()

START_TIME = time.time()
TIMEOUT    = args.timeout_seconds

# ----------------------------------------------------------------
# Paths
# ----------------------------------------------------------------
BASE_DIR    = Path(__file__).parent
PREDICT_DIR = BASE_DIR / "data" / "predict"
MODEL_DIR   = BASE_DIR / "artifacts" / "task02"
OUT_FILE    = MODEL_DIR / "predictions.csv"

# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------
def time_left():
    return TIMEOUT - (time.time() - START_TIME)


def decode_image(raw_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(raw_bytes)).convert("RGB")


def extract_features(raw_bytes: bytes) -> np.ndarray:
    """
    Identical feature extraction as in train.py.
    Must stay in sync with train.py at all times.
    DCT (64) + Colour stats (9) + Noise residuals (3) = 76 features.
    """
    img = decode_image(raw_bytes)

    # 1. DCT features
    gray  = np.array(img.convert("L").resize((64, 64)), dtype=np.float32)
    dct2d = dct(dct(gray, axis=0, norm="ortho"), axis=1, norm="ortho")
    dct_block    = dct2d[:8, :8].flatten()
    dct_block[0] = 0

    # 2. Colour statistics
    arr  = np.array(img.resize((64, 64)), dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    r_mean, g_mean, b_mean = r.mean(), g.mean(), b.mean()
    r_std,  g_std,  b_std  = r.std(),  g.std(),  b.std()
    _, saturation, brightness = colorsys.rgb_to_hsv(r_mean, g_mean, b_mean)
    global_contrast = arr.std()

    colour_feats = np.array([
        r_mean, g_mean, b_mean,
        r_std,  g_std,  b_std,
        saturation, brightness, global_contrast,
    ])

    # 3. Noise residuals
    gray_img  = img.convert("L").resize((64, 64))
    blurred   = gray_img.filter(ImageFilter.GaussianBlur(radius=2))
    residual  = np.array(gray_img, dtype=np.float32) - \
                np.array(blurred,  dtype=np.float32)
    noise_std      = residual.std()
    noise_mean_abs = np.abs(residual).mean()
    noise_kurtosis = float(pd.Series(residual.flatten()).kurt())

    noise_feats = np.array([noise_std, noise_mean_abs, noise_kurtosis])

    return np.concatenate([dct_block, colour_feats, noise_feats])


# ================================================================
# MAIN
# ================================================================
print("=" * 55)
print("Task 1.2 — Predict")
print("=" * 55)

# ----------------------------------------------------------------
# 1. Load model and threshold
# ----------------------------------------------------------------
print("\n[1/3] Loading model and threshold...")

with open(MODEL_DIR / "model.pkl", "rb") as f:
    saved = pickle.load(f)
    model  = saved["model"]
    scaler = saved["scaler"]

with open(MODEL_DIR / "threshold.txt", "r") as f:
    threshold = float(f.read().strip())

print(f"  Model loaded     : Logistic Regression")
print(f"  Threshold        : {threshold:.2f}")

# ----------------------------------------------------------------
# 2. Load predict split and extract features
# ----------------------------------------------------------------
print("\n[2/3] Loading predict data and extracting features...")

dfs = []
for p in sorted(PREDICT_DIR.glob("*.parquet")):
    dfs.append(pd.read_parquet(p))

if not dfs:
    raise FileNotFoundError(f"No parquet files found in {PREDICT_DIR}")

df = pd.concat(dfs, ignore_index=True)
print(f"  Rows to predict : {len(df):,}")

row_ids  = []
features = []

for i, row in enumerate(df.itertuples(index=False), start=1):

    if time_left() < 15:
        print(f"  Timeout approaching at row {i} — writing partial predictions.")
        break

    features.append(extract_features(row.image))
    row_ids.append(int(row.row_id))

    if i % 500 == 0:
        elapsed = time.time() - START_TIME
        print(f"  {i:,}/{len(df):,} processed  ({elapsed:.0f}s elapsed)")

# ----------------------------------------------------------------
# 3. Predict and save
# ----------------------------------------------------------------
print("\n[3/3] Running predictions...")

X      = scaler.transform(np.array(features))
probs  = model.predict_proba(X)[:, 1]
preds  = (probs >= threshold).astype(int)

out_df = pd.DataFrame({
    "row_id":          row_ids,
    "predicted_label": preds,
})
out_df.to_csv(OUT_FILE, index=False)

n_ai   = int(preds.sum())
n_real = int((preds == 0).sum())
elapsed_total = time.time() - START_TIME

print(f"\n--- Done ---")
print(f"  Total predicted : {len(out_df):,}")
print(f"  Predicted real  : {n_real:,}  ({100*n_real/len(out_df):.1f}%)")
print(f"  Predicted AI    : {n_ai:,}  ({100*n_ai/len(out_df):.1f}%)")
print(f"  Output          : {OUT_FILE}")
print(f"  Time elapsed    : {elapsed_total:.1f}s")