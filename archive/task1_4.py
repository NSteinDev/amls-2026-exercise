"""
Task 1.4: Explainability -- Occlusion Analysis + FP/FN Examples

Laeuft LOKAL, nicht im Docker-Eval.
Erzeugt Grafiken fuer den Report.

Run:
    python explainability.py

Outputs:
    artifacts/explainability/occlusion_real_*.png
    artifacts/explainability/occlusion_ai_*.png
    artifacts/explainability/fp_examples.png
    artifacts/explainability/fn_examples.png
    artifacts/explainability/summary.txt
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# ==========================================
# Setup
# ==========================================
BASE_DIR   = Path(__file__).parent
PREP_DIR   = BASE_DIR / "artifacts" / "prepared"
# GEÄNDERT: Lade das finale, beste Modell aus Task 1.3
MODEL_DIR  = BASE_DIR / "artifacts" / "task03" 
OUT_DIR    = BASE_DIR / "artifacts" / "explainability"
OUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(8)


def build_model(k):
    return nn.Sequential(
        nn.Conv2d(3, k, 3, padding=1), nn.BatchNorm2d(k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(k, 2*k, 3, padding=1), nn.BatchNorm2d(2*k), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(2*k, 4*k, 3, padding=1), nn.BatchNorm2d(4*k), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.1), nn.Linear(4*k, 1),
    )


def get_prob(model, img_tensor, device):
    """Gibt die AI-Wahrscheinlichkeit fuer einen einzelnen Tensor zurueck."""
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(img_tensor.unsqueeze(0).to(device))).item()


def occlusion_map(model, img_tensor, device, patch_size=16, stride=8):
    """
    Verschiebt ein grau gefuelltes Rechteck (patch_size x patch_size)
    ueber das Bild und misst die Aenderung der AI-Wahrscheinlichkeit.

    Rueckgabe: 2D-Heatmap (gleiche Groesse wie Eingabebild).
    """
    C, H, W = img_tensor.shape
    baseline_prob = get_prob(model, img_tensor, device)

    heatmap = np.zeros((H, W), dtype=np.float32)
    counts  = np.zeros((H, W), dtype=np.float32)

    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            occluded = img_tensor.clone()
            # Patch mit mittlerem Grau (0.5) ueberdecken
            occluded[:, y:y+patch_size, x:x+patch_size] = 0.5

            prob = get_prob(model, occluded, device)
            # Positiver Wert = Patch war wichtig fuer AI-Vorhersage
            delta = baseline_prob - prob
            heatmap[y:y+patch_size, x:x+patch_size] += delta
            counts[y:y+patch_size, x:x+patch_size]  += 1

    counts = np.maximum(counts, 1)
    return heatmap / counts, baseline_prob


def save_occlusion_figure(img_pil, heatmap, prob, true_label, pred_label, path):
    """Speichert Originalbild + Heatmap nebeneinander."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(img_pil)
    axes[0].set_title(
        f"Original\nWahr: {'AI' if true_label==1 else 'Real'} | "
        f"Pred: {'AI' if pred_label==1 else 'Real'} ({prob:.2f})"
    )
    axes[0].axis("off")

    im = axes[1].imshow(heatmap, cmap="RdYlGn_r", interpolation="nearest")
    axes[1].set_title("Occlusion-Heatmap\n(rot = wichtig fuer AI-Vorhersage)")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def save_example_grid(images_pil, probs, true_labels, pred_labels, title, path, n=8):
    """Speichert ein Grid aus Beispielbildern (FP oder FN)."""
    n = min(n, len(images_pil))
    fig, axes = plt.subplots(2, n//2, figsize=(n*2, 5))
    axes = axes.flatten()
    fig.suptitle(title, fontsize=13)

    for i in range(n):
        axes[i].imshow(images_pil[i])
        axes[i].set_title(
            f"Wahr: {'AI' if true_labels[i]==1 else 'Real'}\n"
            f"Pred: {'AI' if pred_labels[i]==1 else 'Real'} ({probs[i]:.2f})",
            fontsize=8
        )
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


# ==========================================
# Main
# ==========================================
def main():
    device = torch.device("cpu")

    # Modell laden
    print("Lade Modell...")
    ckpt = torch.load(MODEL_DIR / "model.pth", map_location=device, weights_only=True)
    model = build_model(ckpt["k"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    threshold = float((MODEL_DIR / "threshold.txt").read_text().strip())
    print(f"  Threshold: {threshold:.3f}")

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])

    # Validation-Daten laden
    print("Lade Validation-Daten...")
    val_df = pd.read_parquet(PREP_DIR / "validation.parquet")

    all_probs, all_preds, all_true = [], [], []
    all_imgs_pil = []

    print("Laufe Inferenz auf Validation-Set...")
    for row in val_df.itertuples(index=False):
        img = Image.open(io.BytesIO(row.image)).convert("RGB")
        t   = transform(img)
        p   = get_prob(model, t, device)
        all_probs.append(p)
        all_preds.append(1 if p >= threshold else 0)
        all_true.append(int(row.binary_label))
        all_imgs_pil.append(img.resize((128, 128)))

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_true  = np.array(all_true)

    # Metriken
    tn, fp, fn, tp = confusion_matrix(all_true, all_preds, labels=[0, 1]).ravel()
    fpr     = fp / (fp + tn)
    recall  = tp / (tp + fn)
    print(f"\n  Recall_ai={recall:.3f}  FPR={fpr:.3f}")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")

    # ==========================================
    # 1. FP/FN-Beispiele
    # ==========================================
    fp_idx = [i for i in range(len(all_true)) if all_true[i]==0 and all_preds[i]==1]
    fn_idx = [i for i in range(len(all_true)) if all_true[i]==1 and all_preds[i]==0]

    print(f"\nFalse Positives: {len(fp_idx)}  (reale Bilder faelschlicherweise als AI erkannt)")
    print(f"False Negatives: {len(fn_idx)}  (AI-Bilder faelschlicherweise als real erkannt)")

    if len(fp_idx) >= 8:
        save_example_grid(
            [all_imgs_pil[i] for i in fp_idx[:8]],
            [all_probs[i]   for i in fp_idx[:8]],
            [all_true[i]    for i in fp_idx[:8]],
            [all_preds[i]   for i in fp_idx[:8]],
            "False Positives: Reale Bilder, als AI klassifiziert",
            OUT_DIR / "fp_examples.png"
        )
        print("  Gespeichert: fp_examples.png")

    if len(fn_idx) >= 8:
        save_example_grid(
            [all_imgs_pil[i] for i in fn_idx[:8]],
            [all_probs[i]   for i in fn_idx[:8]],
            [all_true[i]    for i in fn_idx[:8]],
            [all_preds[i]   for i in fn_idx[:8]],
            "False Negatives: AI-Bilder, als real klassifiziert",
            OUT_DIR / "fn_examples.png"
        )
        print("  Gespeichert: fn_examples.png")

    # ==========================================
    # 2. Occlusion Maps (je 3 Real + 3 AI)
    # ==========================================
    print("\nBerechne Occlusion Maps (dauert ~2-3 Min.)...")

    real_idx = [i for i in range(len(all_true))
                if all_true[i]==0 and all_preds[i]==0][:3]
    ai_idx   = [i for i in range(len(all_true))
                if all_true[i]==1 and all_preds[i]==1][:3]

    for group, indices, label in [("real", real_idx, "Real"), ("ai", ai_idx, "AI")]:
        for j, idx in enumerate(indices):
            img = all_imgs_pil[idx]
            t   = transform(img)
            heatmap, prob = occlusion_map(model, t, device, patch_size=16, stride=8)

            out_path = OUT_DIR / f"occlusion_{group}_{j+1}.png"
            save_occlusion_figure(
                img, heatmap, prob,
                all_true[idx], all_preds[idx],
                out_path
            )
            print(f"  Gespeichert: {out_path.name}")

    # ==========================================
    # 3. Summary
    # ==========================================
    summary = f"""Task 1.4 -- Explainability Summary
====================================
Modell      : CNN + BatchNorm + Dropout(0.1)
k           : {ckpt['k']}
Threshold   : {threshold:.3f}

Validation Metriken:
  Recall_ai : {recall:.4f}
  FPR       : {fpr:.4f}
  TP={tp}  FP={fp}  TN={tn}  FN={fn}

False Positives : {len(fp_idx)} reale Bilder als AI klassifiziert
False Negatives : {len(fn_idx)} AI-Bilder als real klassifiziert

Methode: Occlusion Analysis
  Patch-Groesse : 16x16 Pixel
  Stride        : 8 Pixel
  Baseline-Grau : 0.5

Erzeugte Grafiken:
  fp_examples.png        -- Beispiele False Positives
  fn_examples.png        -- Beispiele False Negatives
  occlusion_real_*.png   -- Occlusion Maps fuer korrekt klassifizierte reale Bilder
  occlusion_ai_*.png     -- Occlusion Maps fuer korrekt klassifizierte AI-Bilder
"""
    (OUT_DIR / "summary.txt").write_text(summary)
    print(f"\n{summary}")
    print(f"Alle Ergebnisse in: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()