# Experiments

Everything the research needs to run: the dataset CSVs, the split, the training code, and the saved results. Run every command from this folder, since the code finds its data relative to it.

## Structure

| Folder | What's in it |
| --- | --- |
| `dataset/`, `dataset_v2/`, `dataset_v3/` | Dataset CSVs (see [the dataset page](../dataset/README.md)) |
| `splits/` | The train, validation and test split, plus older cross-validation folds |
| `src/` | Handcrafted features, classical models, augmentation |
| `dl/` | Shared deep learning code: image cache, models, resumable training, frozen embeddings |
| `holdout/` | Training and scoring every model on the fixed split |
| `lora/` | LoRA fine-tuning |
| `configs/`, `features/` | Small CNN search grid and feature groups |
| `results/` | Per-run results, test predictions, summaries |
| `reports/` | Figures |

## Setup

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r requirements-dl.txt --extra-index-url https://download.pytorch.org/whl/cu134
.venv/bin/pip install -r requirements-lora.txt
```

The screenshots need to sit in `dataset/images/` and `dataset_v3/images/` (see [the dataset page](../dataset/README.md#download)). Caches, checkpoints and weights go to `cache/`, `runs/` and `models/`, which git ignores.

## Running

All models on the fixed split:

```
python -m holdout.split                 # rebuild the split and print its SHA-256
python -m holdout.augment all           # augmented copies, features, caches, embeddings
python -m holdout.classical             # classical models
python -m holdout.heads                 # heads on frozen embeddings
python -m holdout.run --all             # small CNNs and full fine-tuning (GPU)
python -m holdout.selection             # lock in the chosen configs
python -m holdout.score                 # read the test labels and score
python -m holdout.report && python -m holdout.summary
```

LoRA:

```
python -m lora.prepare cache --backbone pe_core_b16
python -m lora.prepare parity --backbone pe_core_b16
python -m lora.warmstart refit && python -m lora.warmstart epoch0
python -m lora.run                      # every backbone (GPU)
python -m lora.selection
python -m lora.score
python -m lora.summary
```

Modules that take arguments explain them with `--help`. Both scoring scripts refuse to run when test results already exist.
