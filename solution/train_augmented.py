"""
Task 1.3: Augmented CNN Training
Continues from Task 1.2 checkpoint and fine-tunes with augmentation.

Run:
    python train_augmented.py --timeout_seconds 1800
"""

import io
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

parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds", type=int,   default=1800)
parser.add_argument("--batch_size",      type=int,   default=64) # GEÄNDERT: Mehr Lernschritte pro Epoche
parser.add_argument("--lr",              type=float, default=2e-4)
parser.add_argument("--k",               type=int,   default=32) 
parser.add_argument("--max_epochs",      type=int,   default=20)
parser.add_argument("--pos_weight",      type=float, default=0.9) # GEÄNDERT: Aggressiverer Fokus auf KI
parser.add_argument("--num_threads",     type=int,   default=8)
args = parser.parse_args()

START_TIME = time.time()
TIMEOUT    = args.timeout_seconds
torch.set_num_threads(args.num_threads)
torch.set_num_interop_threads(1)
torch.manual_seed(42)

def time_left():
    return TIMEOUT - (time.time() - START_TIME)

BASE_DIR  = Path(__file__).parent
CLEAN_DIR = BASE_DIR / "artifacts" / "cleaned"
PREP_DIR  = BASE_DIR / "artifacts" / "prepared"
TASK02    = BASE_DIR / "artifacts" / "task02"
OUT_DIR   = BASE_DIR / "artifacts" / "task03"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class RandomJPEGCompression:
    def __init__(self, quality_range=(50, 95), p=0.3):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(*self.quality_range))
            img = Image.open(buf).convert("RGB")
        return img

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomGrayscale(p=0.4),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.4, hue=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    RandomJPEGCompression(),
    transforms.ToTensor(),
])
EVAL_TRANSFORM = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])


class ParquetImageDataset(Dataset):
    def __init__(self, path, transform=None):
        self.df        = pd.read_parquet(path)
        self.transform = transform or EVAL_TRANSFORM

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
    # KORREKTUR: Feinere 0.005 Schritte für stabilere Thresholds
    for t in np.arange(0.01, 1.00, 0.005):
        tn, fp, fn, tp = confusion_matrix(labels, (probs >= t).astype(int), labels=[0, 1]).ravel()
        fpr    = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if fpr <= target_fpr and recall > best_recall:
            best_recall, best_t = recall, t
    return best_t, best_recall

def report(probs, labels, name, threshold):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    print(f"\n  --- {name} ---")
    print(f"  Recall_ai={recall:.3f}  FPR={fpr:.3f}  Precision={precision:.3f}")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"  FPR constraint {'SATISFIED' if fpr <= 0.20 else 'VIOLATED'}")
    return recall, fpr, precision, tp, fp, tn, fn


def train_augmented():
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

    print("\n[2/4] Loading datasets...")
    train_loader   = DataLoader(ParquetImageDataset(CLEAN_DIR / "train.parquet", TRAIN_TRANSFORM), batch_size=args.batch_size, shuffle=True,  num_workers=0)
    # KORREKTUR: Kalibrierung auf AUGMENTED Daten
    cal_loader     = DataLoader(ParquetImageDataset(PREP_DIR  / "calibration_augmented.parquet"),  batch_size=128,             shuffle=False, num_workers=0)
    val_loader     = DataLoader(ParquetImageDataset(PREP_DIR  / "validation.parquet"),             batch_size=128,             shuffle=False, num_workers=0)
    val_aug_loader = DataLoader(ParquetImageDataset(PREP_DIR  / "validation_augmented.parquet"),   batch_size=128,             shuffle=False, num_workers=0)
    print(f"  Train={len(train_loader.dataset)}  Cal_aug={len(cal_loader.dataset)}  Val={len(val_loader.dataset)}  Val_aug={len(val_aug_loader.dataset)}")

    print("\n[3/4] Fine-tuning...")
    criterion     = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight]))
    optimizer     = optim.AdamW(model.parameters(), lr=args.lr)
    best_cal_loss = float("inf")
    stop          = False

    for epoch in range(args.max_epochs):
        model.train()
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
            if i % 100 == 0:
                print(f"  Epoch {epoch+1} | Batch {i}/{len(train_loader)} | Loss {loss.item():.4f} | {time.time()-START_TIME:.0f}s")

        print(f"  >> Epoch {epoch+1} done in {time.time()-epoch_start:.1f}s")

        # KORREKTUR: Speicherung nach cal_loss
        cal_probs, cal_labels, cal_loss = evaluate(model, cal_loader, device, criterion)
        threshold, cal_recall = find_threshold(cal_probs, cal_labels, target_fpr=0.16)

        if cal_loss < best_cal_loss:
            best_cal_loss = cal_loss
            torch.save({"state_dict": model.state_dict(), "k": k}, OUT_DIR / "model.pth")
            (OUT_DIR / "threshold.txt").write_text(str(threshold))
            print(f"  [BEST] cal_loss={cal_loss:.4f} recall={cal_recall:.3f} @ threshold={threshold:.2f} -- saved")
        else:
            print(f"  cal_loss={cal_loss:.4f} (no improvement vs {best_cal_loss:.4f})")

        if stop:
            break

    print("\n[4/4] Final validation...")
    ckpt_best  = torch.load(OUT_DIR / "model.pth", map_location=device, weights_only=True)
    best_model = build_model(ckpt_best["k"])
    best_model.load_state_dict(ckpt_best["state_dict"])
    best_model.to(device)

    # KORREKTUR: Finale Rekalibrierung mit 0.14 Puffer
    cal_probs_final, cal_labels_final, _ = evaluate(best_model, cal_loader, device)
    threshold, _ = find_threshold(cal_probs_final, cal_labels_final, target_fpr=0.17) # GEÄNDERT: Puffer reduziert für mehr Recall
    (OUT_DIR / "threshold.txt").write_text(str(threshold))
    print(f"  Final threshold: {threshold:.3f}")

    val_probs,     val_labels, _     = evaluate(best_model, val_loader,     device)
    val_aug_probs, val_aug_labels, _ = evaluate(best_model, val_aug_loader, device)

    print(f"\n=== Validation Results (threshold={threshold:.3f}) ===")
    r1, f1, p1, tp1, fp1, tn1, fn1 = report(val_probs,     val_labels,     "validation",           threshold)
    r2, f2, p2, tp2, fp2, tn2, fn2 = report(val_aug_probs, val_aug_labels, "validation_augmented", threshold)

    metrics = f"""Task 1.3: Augmented CNN
========================
Augmentations: RandomHorizontalFlip, RandomGrayscale(0.4), ColorJitter, GaussianBlur, JPEGCompression
Threshold : {threshold:.4f}

validation/:           Recall={r1:.4f}  FPR={f1:.4f}  Precision={p1:.4f}  TP={tp1} FP={fp1} TN={tn1} FN={fn1}
validation_augmented/: Recall={r2:.4f}  FPR={f2:.4f}  Precision={p2:.4f}  TP={tp2} FP={fp2} TN={tn2} FN={fn2}
Total time: {time.time()-START_TIME:.1f}s
"""
    (OUT_DIR / "metrics.txt").write_text(metrics)
    print(metrics)
    print(f"Saved to: {OUT_DIR}")

if __name__ == "__main__":
    train_augmented()