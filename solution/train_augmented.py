"""
Task 1.3: Augmented CNN Training
Continues from Task 1.2 checkpoint and fine-tunes with augmentation.

Run:
    python train_augmented.py --timeout_seconds 1800

Outputs:
    artifacts/task03/model.pth
    artifacts/task03/threshold.txt
    artifacts/task03/metrics.txt
"""

import io
import os
import time
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import confusion_matrix

# CLI
parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds", type=int, default=1800)
parser.add_argument("--batch_size",      type=int,   default=64)
parser.add_argument("--lr",              type=float, default=5e-4)
parser.add_argument("--k",               type=int,   default=32)
parser.add_argument("--max_epochs",      type=int,   default=20)
parser.add_argument("--pos_weight",      type=float, default=0.4)
parser.add_argument("--num_threads",     type=int,   default=8)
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
TASK02    = BASE_DIR / "artifacts" / "task02"
OUT_DIR   = BASE_DIR / "artifacts" / "task03"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Custom JPEG compression transform
# simulates real-world compression that destroys high-frequency AI detection signals
class RandomJPEGCompression:
    def __init__(self, quality_range=(50, 95), p=0.3):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            buf     = io.BytesIO()
            quality = random.randint(*self.quality_range)
            img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img


# augmented transform for training only
# validation always uses plain ToTensor for honest evaluation
TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomGrayscale(p=0.4),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.4, hue=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    RandomJPEGCompression(quality_range=(50, 95), p=0.3),
    transforms.ToTensor(),
])

EVAL_TRANSFORM = transforms.ToTensor()


# Dataset
class ParquetImageDataset(Dataset):
    def __init__(self, parquet_path, transform=None):
        self.df        = pd.read_parquet(parquet_path)
        self.transform = transform or EVAL_TRANSFORM

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img   = Image.open(io.BytesIO(row["image"])).convert("RGB")
        label = torch.tensor(row["binary_label"], dtype=torch.float32)
        return self.transform(img), label


# model architecture — must match Task 1.2 exactly to load weights
def build_model(k: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, k, kernel_size=3, padding=1), nn.BatchNorm2d(k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(k, 2*k, kernel_size=3, padding=1), nn.BatchNorm2d(2*k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(2*k, 4*k, kernel_size=3, padding=1), nn.BatchNorm2d(4*k), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4*k, 1),
    )


# evaluate model on a dataloader, returns probabilities and labels
def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for images, y in loader:
            p = torch.sigmoid(model(images.to(device))).cpu().squeeze(1).tolist()
            probs.extend([p] if isinstance(p, float) else p)
            labels.extend(y.tolist())
    return np.array(probs), np.array(labels)


# sweep thresholds, return best that keeps FPR <= target_fpr
def find_threshold(probs, labels, target_fpr=0.20):
    best_t, best_recall = 0.5, 0.0
    for t in np.arange(0.01, 1.00, 0.01):
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        fpr    = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if fpr <= target_fpr and recall > best_recall:
            best_recall, best_t = recall, t
    return best_t, best_recall


# save model weights and threshold to task03/
def save_checkpoint(model, threshold, k):
    torch.save({"state_dict": model.state_dict(), "k": k}, OUT_DIR / "model.pth")
    (OUT_DIR / "threshold.txt").write_text(str(threshold))


# print and return metrics for one validation split
def report(probs, labels, name, threshold):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    print(f"\n  --- {name} ---")
    print(f"  Recall_ai : {recall:.3f}")
    print(f"  FPR       : {fpr:.3f}  (constraint <= 0.20)")
    print(f"  Precision : {precision:.3f}")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"  FPR constraint {'SATISFIED' if fpr <= 0.20 else 'VIOLATED'}")
    return recall, fpr, precision, tp, fp, tn, fn


# -------------
print("=" * 55)
print("Task 1.3 — Augmented CNN (fine-tuning from Task 1.2)")
print("=" * 55)

device = torch.device("cpu")

# 1. load Task 1.2 checkpoint
print("\n[1/4] Loading Task 1.2 checkpoint...")
ckpt  = torch.load(TASK02 / "model.pth", map_location=device, weights_only=True)
k     = ckpt.get("k", args.k)
model = build_model(k)
model.load_state_dict(ckpt["state_dict"])
model.to(device)
print(f"  k={k}  |  Task 1.2 threshold: {(TASK02 / 'threshold.txt').read_text().strip()}")

# 2. datasets and dataloaders
print("\n[2/4] Loading datasets...")
train_ds   = ParquetImageDataset(CLEAN_DIR / "train.parquet",                    transform=TRAIN_TRANSFORM)
cal_aug_ds = ParquetImageDataset(PREP_DIR  / "calibration_augmented.parquet",    transform=EVAL_TRANSFORM)
val_ds     = ParquetImageDataset(PREP_DIR  / "validation.parquet",               transform=EVAL_TRANSFORM)
val_aug_ds = ParquetImageDataset(PREP_DIR  / "validation_augmented.parquet",     transform=EVAL_TRANSFORM)

train_loader   = DataLoader(train_ds,   batch_size=args.batch_size, shuffle=True,  num_workers=0)
cal_aug_loader = DataLoader(cal_aug_ds, batch_size=128,             shuffle=False, num_workers=0)
val_loader     = DataLoader(val_ds,     batch_size=128,             shuffle=False, num_workers=0)
val_aug_loader = DataLoader(val_aug_ds, batch_size=128,             shuffle=False, num_workers=0)

print(f"  Train={len(train_ds)}  Cal_aug={len(cal_aug_ds)}  Val={len(val_ds)}  Val_aug={len(val_aug_ds)}")

# 3. fine-tuning loop
print("\n[3/4] Fine-tuning...")
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight]))
optimizer = optim.AdamW(model.parameters(), lr=args.lr)

best_recall = -1.0
stop        = False

for epoch in range(args.max_epochs):
    model.train()
    n_batches   = 0
    epoch_start = time.time()

    for i, (images, labels) in enumerate(train_loader):
        if time_left() < 90:
            print("\nTimeout approaching -- stopping training.")
            stop = True
            break

        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        n_batches += 1

        if i % 100 == 0:
            print(f"  Epoch {epoch+1} | Batch {i}/{len(train_loader)} "
                  f"| Loss {loss.item():.4f} | {time.time()-START_TIME:.0f}s")

    print(f"  >> Epoch {epoch+1} done in {time.time()-epoch_start:.1f}s  ({n_batches} batches)")

    # calibrate threshold on augmented calibration split after each epoch
    cal_aug_probs, cal_aug_labels = evaluate(model, cal_aug_loader, device)
    threshold, cal_recall = find_threshold(cal_aug_probs, cal_aug_labels)

    if cal_recall > best_recall:
        best_recall = cal_recall
        save_checkpoint(model, threshold, k)
        print(f"  [BEST] cal_aug_recall={cal_recall:.3f} @ threshold={threshold:.2f} -- saved")
    else:
        print(f"  cal_aug_recall={cal_recall:.3f} (no improvement vs {best_recall:.3f})")

    if stop:
        break

# 4. final evaluation on best checkpoint
print("\n[4/4] Final validation on best checkpoint...")
ckpt_best  = torch.load(OUT_DIR / "model.pth", map_location=device, weights_only=True)
best_model = build_model(ckpt_best["k"])
best_model.load_state_dict(ckpt_best["state_dict"])
best_model.to(device)
threshold = float((OUT_DIR / "threshold.txt").read_text().strip())

print(f"\n=== Validation Results (threshold={threshold:.2f}) ===")
val_probs,     val_labels     = evaluate(best_model, val_loader,     device)
val_aug_probs, val_aug_labels = evaluate(best_model, val_aug_loader, device)

r1, f1, p1, tp1, fp1, tn1, fn1 = report(val_probs,     val_labels,     "validation",           threshold)
r2, f2, p2, tp2, fp2, tn2, fn2 = report(val_aug_probs, val_aug_labels, "validation_augmented", threshold)

# save metrics
metrics = f"""Task 1.3 - Augmented CNN Validation Metrics
=============================================
Base model  : Task 1.2 CNN checkpoint (fine-tuned)
Augmentations:
  - RandomHorizontalFlip (p=0.5)
  - RandomGrayscale (p=0.4)
  - ColorJitter (brightness=0.3, contrast=0.3, saturation=0.4, hue=0.05)
  - GaussianBlur (kernel=3, sigma=0.1-1.5)
  - RandomJPEGCompression (quality=50-95, p=0.3)

Threshold : {threshold:.4f}

validation/:
  Recall_ai : {r1:.4f}   (target >= 0.80)
  FPR       : {f1:.4f}   (constraint <= 0.20)
  Precision : {p1:.4f}
  TP={tp1} FP={fp1} TN={tn1} FN={fn1}

validation_augmented/:
  Recall_ai : {r2:.4f}   (target >= 0.60)
  FPR       : {f2:.4f}   (constraint <= 0.20)
  Precision : {p2:.4f}
  TP={tp2} FP={fp2} TN={tn2} FN={fn2}

FPR (val)     : {'SATISFIED' if f1 <= 0.20 else 'VIOLATED'}
FPR (val_aug) : {'SATISFIED' if f2 <= 0.20 else 'VIOLATED'}
Total time    : {time.time()-START_TIME:.1f}s
"""
(OUT_DIR / "metrics.txt").write_text(metrics)
print(metrics)
print(f"Saved to: {OUT_DIR}")