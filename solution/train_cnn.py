"""
Task 1.2: CNN Training Pipeline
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

parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds", type=int, default=1800)
# Standardwerte auf die experimentellen Bestwerte gesetzt
parser.add_argument("--pos_weight", type=float, default=0.4)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--k", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--max_epochs", type=int, default=20)
parser.add_argument("--max_train_samples", type=int, default=None)
parser.add_argument("--max_cal_samples", type=int, default=None)
parser.add_argument("--num_workers", type=int, default=0,
                     help="0 ist auf CPU/Windows meist am schnellsten.")
parser.add_argument("--num_threads", type=int, default=8,
                     help="8 Threads lasten die CPU gut aus.")
parser.add_argument("--jit_compile", action="store_true",
                     help="torch.jit.script auf das Modell anwenden (siehe 04 Compilation).")
args = parser.parse_args()

START_TIME = time.time()
TIMEOUT = args.timeout_seconds

def time_left():
    return TIMEOUT - (time.time() - START_TIME)

N_CPU = os.cpu_count() or 1
n_threads = args.num_threads
n_workers = args.num_workers

torch.set_num_threads(n_threads)
torch.set_num_interop_threads(1)
torch.manual_seed(42)

print(f"CPU cores erkannt: {N_CPU}")
print(f"Compute-Threads: {n_threads}  |  DataLoader-Worker: {n_workers}  |  Summe: {n_threads + n_workers}")
if n_threads + n_workers > N_CPU:
    print(f"  WARNUNG: Summe > verfuegbare Kerne -- evtl. Oversubscription!")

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
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]) if is_train else transforms.ToTensor()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(io.BytesIO(row["image"])).convert("RGB")
        return self.transform(img), torch.tensor(row["binary_label"], dtype=torch.float32)

def build_model(k):
    # OPTIMIERT: BatchNorm2d für schnellere Konvergenz hinzugefügt
    return nn.Sequential(
        nn.Conv2d(3, k, kernel_size=3, padding=1), nn.BatchNorm2d(k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(k, 2 * k, kernel_size=3, padding=1), nn.BatchNorm2d(2 * k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(2 * k, 4 * k, kernel_size=3, padding=1), nn.BatchNorm2d(4 * k), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * k, 1),
    )

model = build_model(args.k)

def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for images, y in loader:
            p = torch.sigmoid(model(images.to(device))).cpu().squeeze(1).tolist()
            probs.extend([p] if isinstance(p, float) else p)
            labels.extend(y.tolist())
    return np.array(probs), np.array(labels)

def find_threshold(probs, labels, target_fpr=0.20):
    best_t, best_recall = 0.5, 0.0
    for t in np.arange(0.01, 1.00, 0.01):
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if fpr <= target_fpr and recall > best_recall:
            best_recall, best_t = recall, t
    return best_t, best_recall

def save_checkpoint(model, threshold, k):
    sd = model.state_dict() if not isinstance(model, torch.jit.ScriptModule) else model.state_dict()
    torch.save({"state_dict": sd, "k": k}, OUT_DIR / "model.pth")
    (OUT_DIR / "threshold.txt").write_text(str(threshold))

def train_cnn():
    device = torch.device("cpu")
    global model
    model.to(device)

    if args.jit_compile:
        try:
            model = torch.jit.script(model)
            print("torch.jit.script erfolgreich angewendet (siehe Lecture 04, Ahead-of-Time Compilation).")
        except Exception as e:
            print(f"  jit.script fehlgeschlagen ({e}), fahre ohne JIT fort.")

    train_ds = ParquetImageDataset(CLEAN_DIR / "train.parquet", is_train=True,
                                    max_samples=args.max_train_samples)
    cal_ds   = ParquetImageDataset(PREP_DIR / "calibration.parquet",
                                    max_samples=args.max_cal_samples)
    val_ds   = ParquetImageDataset(PREP_DIR / "validation.parquet")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=n_workers, persistent_workers=(n_workers > 0))
    cal_loader = DataLoader(cal_ds, batch_size=128, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=128, num_workers=0)

    print(f"Train: {len(train_ds)}  Cal: {len(cal_ds)}  Val: {len(val_ds)}")
    print(f"k={args.k}  batch_size={args.batch_size}  lr={args.lr}  pos_weight={args.pos_weight}")

    pos_weight = torch.tensor([args.pos_weight])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    best_recall_overall = -1.0
    stop = False

    for epoch in range(args.max_epochs):
        epoch_start = time.time()
        model.train()
        n_batches_done = 0
        for i, (images, labels) in enumerate(train_loader):
            if time_left() < 90:
                print("\nZeitbudget fast aufgebraucht -- breche Training ab.")
                stop = True
                break

            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            n_batches_done += 1

            if i % 100 == 0:
                print(f"  Epoche {epoch+1} | Batch {i}/{len(train_loader)} "
                      f"| Loss {loss.item():.4f} | {time.time()-START_TIME:.0f}s")

        epoch_duration = time.time() - epoch_start
        batches_per_sec = n_batches_done / epoch_duration if epoch_duration > 0 else 0
        print(f"  >> Epochendauer: {epoch_duration:.1f}s  "
              f"({n_batches_done} Batches, {batches_per_sec:.2f} Batches/s)")

        cal_probs, cal_labels = evaluate(model, cal_loader, device)
        threshold, cal_recall = find_threshold(cal_probs, cal_labels)

        if cal_recall > best_recall_overall:
            best_recall_overall = cal_recall
            save_checkpoint(model, threshold, args.k)
            print(f"  [NEUER BESTWERT] Epoche {epoch+1}: cal_recall={cal_recall:.3f} "
                  f"@ threshold={threshold:.2f} -- gespeichert")
        else:
            print(f"  Epoche {epoch+1}: cal_recall={cal_recall:.3f} "
                  f"(keine Verbesserung ggue. {best_recall_overall:.3f}, kein Save)")

        if stop:
            break

    if best_recall_overall < 0:
        print("WARNUNG: Keine einzige Epoche abgeschlossen -- kein Checkpoint vorhanden!")
        return

    print("\nLade besten Checkpoint fuer finale Validation...")
    ckpt = torch.load(OUT_DIR / "model.pth", map_location=device, weights_only=True)
    eval_model = build_model(ckpt["k"])
    eval_model.load_state_dict(ckpt["state_dict"])
    eval_model.to(device)
    threshold = float((OUT_DIR / "threshold.txt").read_text().strip())

    val_probs, val_labels = evaluate(eval_model, val_loader, device)
    val_preds = (val_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(val_labels, val_preds, labels=[0, 1]).ravel()
    val_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    val_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    val_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    print(f"\n=== Unabhaengige Validation (bester Checkpoint) ===")
    print(f"  Threshold : {threshold:.2f}")
    print(f"  Recall_ai : {val_recall:.3f}  (Ziel >= 0.80)")
    print(f"  FPR       : {val_fpr:.3f}  (Grenze <= 0.20)")
    print(f"  Precision : {val_precision:.3f}")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")

    if val_fpr > 0.20:
        print("  WARNUNG: FPR-Grenze auf Validation verletzt!")
    else:
        print("  FPR-Grenze eingehalten.")

    with open(OUT_DIR / "metrics.txt", "w") as f:
        f.write(f"k={args.k}\nbatch_size={args.batch_size}\nlr={args.lr}\n"
                 f"pos_weight={args.pos_weight}\nthreshold={threshold:.4f}\n"
                 f"recall_ai={val_recall:.4f}\nfpr={val_fpr:.4f}\nprecision={val_precision:.4f}\n"
                 f"TP={tp} FP={fp} TN={tn} FN={fn}\n"
                 f"cal_recall_best_epoch={best_recall_overall:.4f}\n"
                 f"total_time={time.time()-START_TIME:.1f}s\n")

if __name__ == "__main__":
    print("Starte Task 1.2 Pipeline (CNN)...")
    train_cnn()