"""
Task 1.3: Augmented CNN Prediction

Run:
    python predict_augmented.py --timeout_seconds 600
"""

import io
import time
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds", type=int, default=600)
args = parser.parse_args()

START_TIME = time.time()
TIMEOUT = args.timeout_seconds

def time_left():
    return TIMEOUT - (time.time() - START_TIME)

BASE_DIR    = Path(__file__).parent
PREDICT_DIR = BASE_DIR / "data" / "predict"
MODEL_DIR   = BASE_DIR / "artifacts" / "task03" 
OUT_FILE    = MODEL_DIR / "predictions.csv"

def build_model(k):
    # Passend zu Task 1.2 und 1.3
    return nn.Sequential(
        nn.Conv2d(3, k, kernel_size=3, padding=1), nn.BatchNorm2d(k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(k, 2 * k, kernel_size=3, padding=1), nn.BatchNorm2d(2 * k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(2 * k, 4 * k, kernel_size=3, padding=1), nn.BatchNorm2d(4 * k), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p=0.1), nn.Linear(4 * k, 1),
    )

def run_prediction():
    print("=" * 55)
    print("Task 1.3 -- Predict Augmented")
    print("=" * 55)

    device = torch.device("cpu")

    print("\n[1/3] Lade Modell und Threshold...")
    ckpt = torch.load(MODEL_DIR / "model.pth", map_location=device, weights_only=True)
    k = ckpt.get("k", 32)
    model = build_model(k)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    threshold = float((MODEL_DIR / "threshold.txt").read_text().strip())
    print(f"  k         : {k}")
    print(f"  Threshold : {threshold:.3f}")

    print("\n[2/3] Lade Predict-Daten...")
    dfs = [pd.read_parquet(p) for p in sorted(PREDICT_DIR.glob("*.parquet"))]
    if not dfs:
        raise FileNotFoundError(f"Keine parquet Dateien in {PREDICT_DIR}")
    df = pd.concat(dfs, ignore_index=True)
    print(f"  Zeilen: {len(df):,}")

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    row_ids, preds = [], []

    print("\n[3/3] Fuehre Vorhersagen aus...")
    with torch.no_grad():
        for i, row in enumerate(df.itertuples(index=False), start=1):
            if time_left() < 15:
                print(f"  Timeout naehert sich bei Zeile {i} -- schreibe Teilergebnisse.")
                break

            img = Image.open(io.BytesIO(row.image)).convert("RGB")
            t = transform(img).unsqueeze(0).to(device)
            prob = torch.sigmoid(model(t)).item()
            preds.append(1 if prob >= threshold else 0)
            row_ids.append(int(row.row_id))

            if i % 500 == 0:
                print(f"  {i:,}/{len(df):,} verarbeitet ({time.time()-START_TIME:.0f}s)")

    out_df = pd.DataFrame({"row_id": row_ids, "predicted_label": preds})
    out_df.to_csv(OUT_FILE, index=False)

    n_ai = int(sum(preds))
    n_real = len(preds) - n_ai
    total = max(len(out_df), 1)
    print(f"\n--- Fertig ---")
    print(f"  Vorhergesagt total : {len(out_df):,}")
    print(f"  Real (0)           : {n_real:,}  ({100*n_real/total:.1f}%)")
    print(f"  AI   (1)           : {n_ai:,}  ({100*n_ai/total:.1f}%)")
    print(f"  Output             : {OUT_FILE}")
    print(f"  Zeit               : {time.time()-START_TIME:.1f}s")

if __name__ == "__main__":
    run_prediction()