# AI Image Detection

A binary classifier that separates real photographs from AI-generated images
(Stable Diffusion 2.1, SDXL, SD 3, DALL-E 3, Midjourney). Built as a PyTorch
CNN that trains and runs on CPU only, inside Docker, with no network access at
runtime.

The task is asymmetric: flagging a real photograph as generated is the
expensive mistake, so the objective is to catch as many generated images as
possible while keeping the false positive rate under a fixed budget. The
decision threshold is therefore not left at 0.5 but calibrated on a separate
calibration split against that budget.

## Result

| Metric | Target | Measured |
|--------|--------|----------|
| Recall on AI images | at least 80 % | 81.23 % |
| False positive rate | at most 20 % | 19.22 % |

Measured with `--pos_weight 0.75 --batch_size 64 --k 32 --lr 5e-4` and the
threshold calibrated against an FPR budget of 0.185.

The `train.py` in this repository calibrates against 0.155 instead, which is
the more conservative setting: a rerun lands at a lower false positive rate
and, with it, a lower recall. Pass `--pos_weight` and the other values above to
reproduce the measurement.

## Pipeline

Four steps, each a separate script with a `--timeout_seconds` budget so a run
stops cleanly instead of being killed:

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `clean.py` | Explores the data (class distribution, image sizes, colour statistics, sample grid) or cleans it: decode, centre crop, resize to 224x224 |
| 2 | `prepare.py` | Reads the parquet splits, applies the cleaning, writes `artifacts/prepared/*.parquet` with an int8 label column |
| 3 | `train.py` | Trains the CNN, searches the decision threshold on the calibration split, saves the best checkpoint |
| 4 | `predict.py` | Loads the checkpoint and writes `artifacts/task02/predictions.csv` |

`train_augmented.py` and `predict_augmented.py` are the same pipeline for the
augmented splits. They add a random JPEG recompression to the training
transform, so the model does not key on compression artefacts that happen to
correlate with the generator.

## Model

Three convolutional blocks, each Conv2d followed by BatchNorm and ReLU, with
max pooling after the first two. Then adaptive average pooling, dropout of 0.1
and a single linear output. The loss is `BCEWithLogitsLoss` with a `pos_weight`
that counteracts the class imbalance.

## What the parameter search showed

The configuration above is the end of a documented series of experiments. The
findings that mattered:

- Without `pos_weight` the model simply ignores the generated images: recall
  stays around 21 %. Weighting the positive class is what makes the problem
  learnable at all.
- BatchNorm roughly doubled the convergence speed. Within the same time budget
  the network reached after one epoch what it previously needed several for.
- `num_workers=0` beat worker processes clearly. The prepared parquet data sits
  in RAM, so the usual data loading parallelism only adds overhead.
- Larger batches were worse on CPU. A batch size of 128 means fewer weight
  updates per unit of time, and time, not memory, is the binding constraint
  here.
- Dropout of 0.3 collapsed the training in the third epoch; 0.1 stayed stable.
- A wider network (`k=48`) ran into the timeout after a single epoch.

## Data

The dataset is not part of this repository. The scripts expect parquet files
under `solution/data/`:

```
solution/data/train/*.parquet
solution/data/validation/*.parquet
solution/data/calibration/*.parquet
solution/data/validation_augmented/*.parquet
solution/data/calibration_augmented/*.parquet
solution/data/predict/*.parquet
```

Each row carries the raw image bytes and a `source_class` column, where 0 is a
real photograph and 1 to 5 are the generators listed above. Everything the
scripts produce is written to `solution/artifacts/`.

## Running it

Build the image:

```
docker build -t amls-detector solution
```

Then run a step, mounting the data in and the artifacts out:

```
docker run --rm \
  -v "$(pwd)/solution/data:/workspace/solution/data" \
  -v "$(pwd)/solution/artifacts:/workspace/solution/artifacts" \
  amls-detector python prepare.py --timeout_seconds 600
```

Replace the script name for the other steps: `clean.py --explore`,
`train.py --timeout_seconds 1800`, `predict.py --timeout_seconds 600`.

The image installs the CPU build of PyTorch, so no GPU is required and nothing
is downloaded while a step runs.

## Repository layout

```
solution/clean.py                Data exploration and cleaning
solution/prepare.py              Builds the prepared parquet splits
solution/train.py                Trains the CNN and calibrates the threshold
solution/predict.py              Writes predictions.csv
solution/train_augmented.py      Training on the augmented splits
solution/predict_augmented.py    Prediction for the augmented splits
solution/Dockerfile              CPU-only PyTorch image
solution/requirements.txt        Everything except torch, which is pinned in the Dockerfile
```

## Who wrote what

Coursework for Advanced Machine Learning Systems, done in a team of two with
Kai Zhang. The training and inference pipeline is my work: `prepare.py`,
`train.py`, `predict.py` and `predict_augmented.py`. The data exploration and
cleaning in `clean.py` is Kai's.
