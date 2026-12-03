import argparse
import time
from pathlib import Path
import pandas as pd
from clean import clean_image

# Command line interface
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
        print(f"Skipping {split_name}: the directory is missing.")
        return
        
    print(f"\nLoading {split_name}...")
    
    dfs = []
    # Collect every .parquet file in the directory, in case the split was written in parts
    for p in input_dir.glob("*.parquet"):
        dfs.append(pd.read_parquet(p))
        
    if not dfs:
        print("No data found.")
        return
        
    df = pd.concat(dfs, ignore_index=True)

    cleaned_images = []
    cleaned_labels = []
    skipped = 0

    # Walk through the table row by row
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
            print(f"  {i}/{len(df)} processed (elapsed: {elapsed:.1f}s)")

    out_file = PREP_DIR / f"{split_name}.parquet"
    out_df = pd.DataFrame({
        "image": cleaned_images,
        "binary_label": pd.array(cleaned_labels, dtype="int8"),        # An 8 bit integer keeps the memory footprint small
    })
    out_df.to_parquet(out_file, index=False)
    
    print(f"Saved: {out_file.name} (skipped: {skipped})")

# Entry
if __name__ == "__main__":
    print("Starting data preparation...")
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    
    process_split("validation")
    process_split("calibration")
    process_split("calibration_augmented")
    process_split("validation_augmented")
        
    print(f"\nDone. Total time: {time.time() - START_TIME:.1f}s")