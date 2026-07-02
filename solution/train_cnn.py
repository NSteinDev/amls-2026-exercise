"""
Task 1.2: CNN Training Pipeline

Run:
    python train_cnn.py --timeout_seconds 1800
"""

import io
import os
import time
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import confusion_matrix

# CLI
parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds",    type=int,   default=1800)
parser.add_argument("--pos_weight",         type=float, default=0.75)
parser.add_argument("--batch_size",         type=int,   default=128)
parser.add_argument("--k",                  type=int,   default=16)   
parser.add_argument("--lr",                 type=float, default=5e-4)
parser.add_argument("--max_epochs",         type=int,   default=20)
parser.add_argument("--max_train_samples",  type=int,   default=None)
parser.add_argument("--max_cal_samples",    type=int,   default=None)
parser.add_argument("--num_workers",        type=int,   default=0)
parser.add_argument("--num_threads",        type=int,   default=8)
args = parser.parse_args()

START_TIME = time.time()
TIMEOUT    = args.timeout_seconds

torch.set_num_threads(args.num_threads)
torch.set_num_interop_threads(1)
torch.manual_seed(42)

def time_left():
    return TIMEOUT - (time.time() - START_TIME)

# Paths
BASE_DIR  = Path(__file__).parent
CLEAN_DIR = BASE_DIR / "artifacts" / "cleaned"
PREP_DIR  = BASE_DIR / "artifacts" / "prepared"
OUT_DIR   = BASE_DIR / "artifacts" / "task02"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class ParquetImageDataset(Dataset):
    def __init__(self, parquet_path, is_train=False, max_samples=None):
        self.df = pd.read_parquet(parquet_path)
        if max_samples is not None and len(self.df) > max_samples:
            self.df = self.df.sample(max_samples, random_state=42).reset_index(drop=True)
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]) if is_train else transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(io.BytesIO(row["image"])).convert("RGB")
        return self.transform(img), torch.tensor(row["binary_label"], dtype=torch.float32)


def build_model(k):
    return nn.Sequential(
        nn.Conv2d(3, k, 3, padding=1), nn.BatchNorm2d(k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(k, 2*k, 3, padding=1), nn.BatchNorm2d(2*k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(2*k, 4*k, 3, padding=1), nn.BatchNorm2d(4*k), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.1), nn.Linear(4*k, 1),
    )


def evaluate(model, loader, device, criterion=None):
    model.eval()
    probs, labels = [], []
    total_loss = 0.0
    with torch.no_grad():
        for images, y in loader:
            images = images.to(device)
            outputs = model(images)
            if criterion is not None:
                total_loss += criterion(outputs, y.to(device).unsqueeze(1)).item() * images.size(0)
            p = torch.sigmoid(outputs).cpu().squeeze(1).tolist()
            probs.extend([p] if isinstance(p, float) else p)
            labels.extend(y.tolist())
    avg_loss = total_loss / len(loader.dataset) if criterion else 0.0
    return np.array(probs), np.array(labels), avg_loss


def find_threshold(probs, labels, target_fpr=0.14):
    best_t, best_recall = 0.5, 0.0
    for t in np.arange(0.01, 1.00, 0.005):
        tn, fp, fn, tp = confusion_matrix(labels, (probs >= t).astype(int), labels=[0, 1]).ravel()
        fpr    = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if fpr <= target_fpr and recall > best_recall:
            best_recall, best_t = recall, t
    return best_t, best_recall


def save_checkpoint(model, threshold, k):
    torch.save({"state_dict": model.state_dict(), "k": k}, OUT_DIR / "model.pth")
    (OUT_DIR / "threshold.txt").write_text(str(threshold))


def train_cnn():
    device = torch.device("cpu")

    train_ds = ParquetImageDataset(CLEAN_DIR / "train.parquet", is_train=True,
                                   max_samples=args.max_train_samples)
    cal_ds   = ParquetImageDataset(PREP_DIR / "calibration.parquet",
                                   max_samples=args.max_cal_samples)
    val_ds   = ParquetImageDataset(PREP_DIR / "validation.parquet")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=args.num_workers)
    cal_loader   = DataLoader(cal_ds,   batch_size=128,             shuffle=False, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=128,             shuffle=False, num_workers=0)

    print(f"Train={len(train_ds)}  Cal={len(cal_ds)}  Val={len(val_ds)}")
    print(f"k={args.k}  batch_size={args.batch_size}  lr={args.lr}  pos_weight={args.pos_weight}")

    model     = build_model(args.k).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight]))
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    best_cal_loss = float("inf")
    stop          = False

    for epoch in range(args.max_epochs):
        model.train()
        n_batches   = 0
        epoch_start = time.time()

        for i, (images, labels) in enumerate(train_loader):
            if time_left() < 90:
                print("\nTimeout approaching -- stopping.")
                stop = True
                break
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            n_batches += 1
            if i % 100 == 0:
                print(f"  Epoch {epoch+1} | Batch {i}/{len(train_loader)} | Loss {loss.item():.4f} | {time.time()-START_TIME:.0f}s")

        print(f"  >> Epoch {epoch+1} done in {time.time()-epoch_start:.1f}s  ({n_batches} batches)")

        cal_probs, cal_labels, cal_loss = evaluate(model, cal_loader, device, criterion)
        threshold, cal_recall = find_threshold(cal_probs, cal_labels, target_fpr=0.12)

        if cal_loss < best_cal_loss:
            best_cal_loss = cal_loss
            save_checkpoint(model, threshold, args.k)
            print(f"  [BEST] Epoch {epoch+1}: cal_loss={cal_loss:.4f} recall={cal_recall:.3f} @ threshold={threshold:.2f} -- saved")
        else:
            print(f"  Epoch {epoch+1}: cal_loss={cal_loss:.4f} (no improvement vs {best_cal_loss:.4f})")

        if stop:
            break
        scheduler.step()

    # final recalibration on best checkpoint
    print("\nLoading best checkpoint for final validation...")
    ckpt = torch.load(OUT_DIR / "model.pth", map_location=device, weights_only=True)
    eval_model = build_model(ckpt["k"]).to(device)
    eval_model.load_state_dict(ckpt["state_dict"])

    cal_probs, cal_labels, _ = evaluate(eval_model, cal_loader, device)
    threshold, _ = find_threshold(cal_probs, cal_labels, target_fpr=0.152)
    (OUT_DIR / "threshold.txt").write_text(str(threshold))
    print(f"  Final threshold: {threshold:.3f}")

    val_probs, val_labels, _ = evaluate(eval_model, val_loader, device)
    val_preds = (val_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(val_labels, val_preds, labels=[0, 1]).ravel()
    val_fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    val_recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    val_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    print(f"\n=== Validation (best checkpoint) ===")
    print(f"  Threshold : {threshold:.2f}")
    print(f"  Recall_ai : {val_recall:.3f}  (target >= 0.80)")
    print(f"  FPR       : {val_fpr:.3f}  (constraint <= 0.20)")
    print(f"  Precision : {val_precision:.3f}")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"  FPR constraint {'SATISFIED' if val_fpr <= 0.20 else 'VIOLATED'}")

    metrics = f"""Task 1.2: CNN Validation Metrics
===================================
k={args.k}  batch_size={args.batch_size}  lr={args.lr}  pos_weight={args.pos_weight}
Threshold : {threshold:.4f}
Recall_ai : {val_recall:.4f}   (target >= 0.80)
FPR       : {val_fpr:.4f}   (constraint <= 0.20)
Precision : {val_precision:.4f}
TP={tp} FP={fp} TN={tn} FN={fn}
FPR constraint : {'SATISFIED' if val_fpr <= 0.20 else 'VIOLATED'}
Total time : {time.time()-START_TIME:.1f}s
"""
    (OUT_DIR / "metrics.txt").write_text(metrics)
    print(metrics)


if __name__ == "__main__":
    print("=" * 55)
    print("Task 1.2 — CNN Training")
    print("=" * 55)
    train_cnn()