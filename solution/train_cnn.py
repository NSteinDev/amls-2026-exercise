import io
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

# CLI Setup (bleibt für Container-Kompatibilität aktiv)
parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds", type=int, default=1800)
args = parser.parse_args()

START_TIME = time.time()

BASE_DIR  = Path(__file__).parent
CLEAN_DIR = BASE_DIR / "artifacts" / "cleaned"
PREP_DIR  = BASE_DIR / "artifacts" / "prepared"
OUT_DIR   = BASE_DIR / "artifacts" / "task02_cnn"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# 1. PyTorch Dataset loader
class ParquetImageDataset(Dataset):
    """Reads image bytes from parquet and converts them to PyTorch Tensors."""
    def __init__(self, parquet_path):
        self.df = pd.read_parquet(parquet_path)
        # Konvertiert Bilder direkt in standardisierte Float-Tensoren im Bereich [0.0, 1.0]
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(io.BytesIO(row["image"])).convert("RGB")
        tensor_img = self.transform(img)
        # Float-Labels sind zwingend für PyTorch Binary-Cross-Entropy erforderlich
        label = torch.tensor(row["binary_label"], dtype=torch.float32)
        return tensor_img, label


# 2. Reference CNN appendix B
k = 32
model = nn.Sequential(
    nn.Conv2d(3, k, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),
    nn.Conv2d(k, 2 * k, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),
    nn.Conv2d(2 * k, 4 * k, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(4 * k, 1), # 1 Ausgangs-Neuron für binäre Klassifikation
)


# 3. Training Loop Setup
def train_cnn():
    print("Setup Dataloader...")
    train_dataset = ParquetImageDataset(CLEAN_DIR / "train.parquet")
    cal_dataset = ParquetImageDataset(PREP_DIR / "calibration.parquet")
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    cal_loader = DataLoader(cal_dataset, batch_size=32, shuffle=False)

    device = torch.device("cpu")
    model.to(device)

    # Gewichtung gegen das 1:5 Klassenungleichgewicht (Real:AI)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([0.2]).to(device))
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)

    print(f"\nStarte CNN Training (3 Epochen)...")
    epochs = 3
    
    for epoch in range(epochs):
        model.train()
        
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            # Fügt eine innere Dimension [Batch, 1] hinzu, passend zum BCE Loss
            labels = labels.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            if i % 100 == 0:
                elapsed = time.time() - START_TIME
                print(f"  Epoche {epoch+1}/{epochs} | Batch {i}/{len(train_loader)} | Loss: {loss.item():.4f} ({elapsed:.0f}s)")


    # 4. Calibration threshold FPR < 20%
    print("\nKalibriere Threshold...")
    model.eval()
    cal_probs, cal_labels = [], []
    
    with torch.no_grad():
        for images, labels in cal_loader:
            outputs = model(images.to(device))
            # Sigmoid konvertiert rohe Modell-Outputs in echte Wahrscheinlichkeiten [0.0, 1.0]
            probs = torch.sigmoid(outputs).cpu().squeeze().tolist()
            
            if isinstance(probs, float): 
                probs = [probs]
                
            cal_probs.extend(probs)
            cal_labels.extend(labels.tolist())
            
    best_threshold = 0.5
    best_recall = 0.0
    
    # Testet Schwellenwerte von 0.01 bis 0.99 in 1%-Schritten
    for t in np.arange(0.01, 1.00, 0.01):
        preds = [1 if p >= t else 0 for p in cal_probs]
        tn, fp, fn, tp = confusion_matrix(cal_labels, preds, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        if fpr <= 0.20 and recall > best_recall:
            best_recall = recall
            best_threshold = t
            
    print(f"  Bester Threshold: {best_threshold:.2f}")
    print(f"  Recall_ai: {best_recall:.3f}")


    # 5. Save Artifacts
    print("\nSpeichere Artefakte...")
    torch.save(model.state_dict(), OUT_DIR / "model.pth")
    with open(OUT_DIR / "threshold.txt", "w") as f:
        f.write(str(best_threshold))
        
    print(f"Fertig! Gesamtdauer: {time.time() - START_TIME:.1f}s")

if __name__ == "__main__":
    train_cnn()