"""
AMLS 2026 - Task 1.2: Classical Baseline Training
--------------------------------------------------
Model    : Logistic Regression on handcrafted image features
Features : DCT coefficients + colour statistics + noise residuals
Calibration: finds decision threshold on calibration split
             such that FPR on real images <= 20%

Run:
    python train.py --timeout_seconds 1800

Outputs:
    artifacts/task02/model.pkl        -- trained model + scaler
    artifacts/task02/threshold.txt    -- calibrated decision threshold
    artifacts/task02/metrics.txt      -- validation metrics
"""

import io
import time
import argparse
import pickle
import colorsys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.fftpack import dct
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    recall_score, confusion_matrix, classification_report
)

# ----------------------------------------------------------------
# CLI
# ----------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds", type=int, default=1800)
args = parser.parse_args()

START_TIME = time.time()
TIMEOUT    = args.timeout_seconds

# ----------------------------------------------------------------
# Paths
# ----------------------------------------------------------------
BASE_DIR  = Path(__file__).parent
PREP_DIR  = BASE_DIR / "artifacts" / "prepared"
CLEAN_DIR = BASE_DIR / "artifacts" / "cleaned"
OUT_DIR   = BASE_DIR / "artifacts" / "task02"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------
def time_left():
    return TIMEOUT - (time.time() - START_TIME)


def decode_image(raw_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(raw_bytes)).convert("RGB")


# ================================================================
# FEATURE EXTRACTION
# ================================================================
def extract_features(raw_bytes: bytes) -> np.ndarray:
    """
    Extract three feature groups from a single image:
      1. DCT coefficients  -- captures frequency-domain artefacts
         AI generators leave characteristic patterns in high frequencies
      2. Colour statistics -- saturation, brightness, per-channel means/stds
         AI images tend to be more saturated and uniformly bright
      3. Noise residuals   -- std and mean absolute of noise after blur
         AI images are unnaturally smooth (low noise std)

    All features are concatenated into a single 1D vector.
    """
    img = decode_image(raw_bytes)

    # ---- 1. DCT features ----------------------------------------
    # Convert to grayscale, compute 2D DCT, take top-left 8x8 block
    # (low-frequency coefficients), flatten to 64 values.
    # Skip DC component (index 0,0) as it just encodes mean brightness.
    gray = np.array(img.convert("L").resize((64, 64)), dtype=np.float32)
    dct2d = dct(dct(gray, axis=0, norm="ortho"), axis=1, norm="ortho")
    dct_block = dct2d[:8, :8].flatten()          # 64 values
    dct_block[0] = 0                              # zero out DC component

    # ---- 2. Colour statistics ------------------------------------
    arr = np.array(img.resize((64, 64)), dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    r_mean, g_mean, b_mean = r.mean(), g.mean(), b.mean()
    r_std,  g_std,  b_std  = r.std(),  g.std(),  b.std()
    _, saturation, brightness = colorsys.rgb_to_hsv(r_mean, g_mean, b_mean)
    global_contrast = arr.std()

    colour_feats = np.array([
        r_mean, g_mean, b_mean,
        r_std,  g_std,  b_std,
        saturation, brightness, global_contrast,
    ])                                            # 9 values

    # ---- 3. Noise residuals -------------------------------------
    # Subtract a Gaussian-blurred version to isolate high-freq noise.
    # Real camera images have organic noise; AI images are unnaturally smooth.
    gray_img  = img.convert("L").resize((64, 64))
    blurred   = gray_img.filter(ImageFilter.GaussianBlur(radius=2))
    residual  = np.array(gray_img, dtype=np.float32) - \
                np.array(blurred,  dtype=np.float32)
    noise_std      = residual.std()
    noise_mean_abs = np.abs(residual).mean()
    noise_kurtosis = float(pd.Series(residual.flatten()).kurt())

    noise_feats = np.array([noise_std, noise_mean_abs, noise_kurtosis])  # 3 values

    # ---- Concatenate all features --------------------------------
    return np.concatenate([dct_block, colour_feats, noise_feats])  # 76 values total


def extract_all_features(df: pd.DataFrame, desc: str = "") -> tuple:
    """Extract features for every row in a dataframe."""
    features, labels = [], []
    n = len(df)
    for i, row in enumerate(df.itertuples(index=False), start=1):
        features.append(extract_features(row.image))
        labels.append(int(row.binary_label))
        if i % 500 == 0:
            elapsed = time.time() - START_TIME
            print(f"  {desc} {i:,}/{n:,}  ({elapsed:.0f}s elapsed)")
    return np.array(features), np.array(labels)


# ================================================================
# CALIBRATION — find threshold for FPR <= 20%
# ================================================================
def find_threshold(model, scaler, cal_df: pd.DataFrame,
                   target_fpr: float = 0.20) -> float:
    """
    Sweep thresholds on the calibration split and return the highest
    threshold that keeps FPR on real images at or below target_fpr.
    Higher threshold = more conservative = fewer false positives.
    """
    print("\nCalibrating threshold on calibration split...")
    X_cal, y_cal = extract_all_features(cal_df, desc="calibration")
    X_cal = scaler.transform(X_cal)
    probs = model.predict_proba(X_cal)[:, 1]  # P(ai_generated)

    best_threshold = 0.5
    best_recall    = 0.0

    for threshold in np.arange(0.01, 1.00, 0.01):
        preds = (probs >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_cal, preds, labels=[0, 1]).ravel()
        fpr    = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if fpr <= target_fpr and recall > best_recall:
            best_recall    = recall
            best_threshold = threshold

    print(f"  Best threshold : {best_threshold:.2f}")
    print(f"  Recall_ai      : {best_recall:.3f}")
    print(f"  Target FPR     : <= {target_fpr:.0%}")
    return float(best_threshold)


# ================================================================
# MAIN
# ================================================================
print("=" * 55)
print("Task 1.2 — Classical Baseline (Logistic Regression)")
print("=" * 55)

# ----------------------------------------------------------------
# 1. Load cleaned training data
# ----------------------------------------------------------------
print("\n[1/4] Loading training data...")
train_df = pd.read_parquet(CLEAN_DIR / "train.parquet")
print(f"  Rows  : {len(train_df):,}")
print(f"  Real  : {(train_df['binary_label']==0).sum():,}")
print(f"  AI    : {(train_df['binary_label']==1).sum():,}")

# ----------------------------------------------------------------
# 2. Extract features
# ----------------------------------------------------------------
print("\n[2/4] Extracting features from training data...")
X_train, y_train = extract_all_features(train_df, desc="train")
print(f"  Feature vector size : {X_train.shape[1]}")
print(f"  X_train shape       : {X_train.shape}")

# Check timeout before training
if time_left() < 120:
    print("Not enough time left for training. Exiting.")
    exit(1)

# ----------------------------------------------------------------
# 3. Scale + train
# ----------------------------------------------------------------
print("\n[3/4] Training Logistic Regression...")

# StandardScaler: zero mean, unit variance per feature
# Important for logistic regression -- features are on very different scales
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# class_weight="balanced" accounts for the 1:5 real:AI imbalance
# max_iter=1000 gives enough iterations to converge
# C=1.0 is standard regularisation strength
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    C=1.0,
    solver="lbfgs",
    random_state=42,
    verbose=1,
)
model.fit(X_train_scaled, y_train)
print("  Training complete.")

# Quick training set accuracy (not the real metric, just a sanity check)
train_preds = model.predict(X_train_scaled)
train_recall = recall_score(y_train, train_preds)
print(f"  Train recall_ai : {train_recall:.3f}")

# ----------------------------------------------------------------
# 4. Calibrate threshold on calibration split
# ----------------------------------------------------------------
print("\n[4/4] Calibrating threshold...")
cal_df = pd.read_parquet(PREP_DIR / "calibration.parquet")
threshold = find_threshold(model, scaler, cal_df, target_fpr=0.20)

# ----------------------------------------------------------------
# Validate on validation split
# ----------------------------------------------------------------
print("\nValidating on validation split...")
val_df = pd.read_parquet(PREP_DIR / "validation.parquet")
X_val, y_val = extract_all_features(val_df, desc="validation")
X_val_scaled  = scaler.transform(X_val)
val_probs     = model.predict_proba(X_val_scaled)[:, 1]
val_preds     = (val_probs >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_val, val_preds, labels=[0, 1]).ravel()
val_fpr        = fp / (fp + tn) if (fp + tn) > 0 else 0.0
val_recall     = tp / (tp + fn) if (tp + fn) > 0 else 0.0
val_precision  = tp / (tp + fp) if (tp + fp) > 0 else 0.0

print(f"\n  === Validation Results ===")
print(f"  Threshold   : {threshold:.2f}")
print(f"  Recall_ai   : {val_recall:.3f}  (target: >= 0.80)")
print(f"  FPR on real : {val_fpr:.3f}  (constraint: <= 0.20)")
print(f"  Precision   : {val_precision:.3f}")
print(f"  TP={tp}  FP={fp}  TN={tn}  FN={fn}")

if val_fpr > 0.20:
    print("  WARNING: FPR constraint violated on validation set!")
else:
    print("  FPR constraint satisfied.")

# ----------------------------------------------------------------
# Save model, scaler, threshold, metrics
# ----------------------------------------------------------------
print("\nSaving artifacts...")

with open(OUT_DIR / "model.pkl", "wb") as f:
    pickle.dump({"model": model, "scaler": scaler}, f)

with open(OUT_DIR / "threshold.txt", "w") as f:
    f.write(str(threshold))

metrics_text = f"""Task 1.2 - Classical Baseline Validation Metrics
=================================================
Model       : Logistic Regression
Features    : DCT (64) + Colour stats (9) + Noise residuals (3) = 76 total
Threshold   : {threshold:.4f}

Validation results:
  Recall_ai   : {val_recall:.4f}   (target >= 0.80)
  FPR on real : {val_fpr:.4f}   (constraint <= 0.20)
  Precision   : {val_precision:.4f}
  TP={tp}  FP={fp}  TN={tn}  FN={fn}

FPR constraint {'SATISFIED' if val_fpr <= 0.20 else 'VIOLATED'}
Total time  : {time.time() - START_TIME:.1f}s
"""
with open(OUT_DIR / "metrics.txt", "w") as f:
    f.write(metrics_text)

print(metrics_text)
print(f"  model.pkl   -> {OUT_DIR / 'model.pkl'}")
print(f"  threshold   -> {threshold:.2f}")
print(f"  metrics.txt -> {OUT_DIR / 'metrics.txt'}")
print(f"\nTotal time: {time.time() - START_TIME:.1f}s")