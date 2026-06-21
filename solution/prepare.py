import argparse
import time
from pathlib import Path
import pandas as pd
from clean import clean_image

# CLI scripts
parser = argparse.ArgumentParser()
parser.add_argument("--timeout_seconds", type=int, default=600)
args = parser.parse_args()

START_TIME = time.time()

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
PREP_DIR = BASE_DIR / "artifacts" / "prepared"

def process_split(split_name: str):
    input_dir = DATA_DIR / split_name
    
    if not input_dir.exists():
        print(f"Überspringe {split_name}: Ordner fehlt.")
        return
        
    print(f"\nLade {split_name}...")
    
    dfs = []
    # Sucht und lädt alle .parquet Dateien im Ordner (falls Daten aufgeteilt wurden)
    for p in input_dir.glob("*.parquet"):
        dfs.append(pd.read_parquet(p))
        
    if not dfs:
        print("Keine Daten gefunden.")
        return
        
    df = pd.concat(dfs, ignore_index=True)

    cleaned_images = []
    cleaned_labels = []
    skipped = 0

    # Iteriert zeilenweise durch die Tabelle
    for i, row in enumerate(df.itertuples(index=False), start=1):
        cleaned = clean_image(row.image)
        
        if cleaned is None:
            skipped += 1
            continue

        cleaned_images.append(cleaned)
        label = 0 if row.source_class == 0 else 1
        cleaned_labels.append(label)

        if i % 500 == 0:
            elapsed = time.time() - START_TIME
            print(f"  {i}/{len(df)} verarbeitet (Dauer bisher: {elapsed:.1f}s)")

    out_file = PREP_DIR / f"{split_name}.parquet"
    out_df = pd.DataFrame({
        "image": cleaned_images,
        "binary_label": pd.array(cleaned_labels, dtype="int8"),        # 8 Bit Int verbraucht sehr wenig ram
    })
    out_df.to_parquet(out_file, index=False)
    
    print(f"Gespeichert: {out_file.name} (Übersprungen: {skipped})")

# Entry
if __name__ == "__main__":
    print("Starte Daten-Vorbereitung...")
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    
    process_split("validation")
    process_split("calibration")
        
    print(f"\nFertig! Gesamtdauer: {time.time() - START_TIME:.1f}s")

    process_split("calibration_augmented")
    process_split("validation_augmented")