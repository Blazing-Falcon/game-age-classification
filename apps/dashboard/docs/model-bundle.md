# Model Bundles

Both trained bundles are in `dashboard-models.zip`; [Setup and running](setup.md) has the download
link. This page describes what's inside them.

`predict.bundles` lists the model bundle directories in order. The first one found is the
default model on the Predict page, and the folder name is the model's key in the form.
The defaults, `data/bundles/pe_core_b16/` and `data/bundles/resnet50_ft/`, are inside
Docker's read-only data mount. The app verifies every listed checksum at startup. The first
prediction starts a separate model process. Only one model process runs at a time: a request
for the other model stops it and starts the requested one. The app stops the process after
`predict.idle_unload_s` idle seconds (600 by default). An absent directory leaves that model
out, and Predict is unavailable if none exists. A directory with missing files, bad checksums
or invalid metadata stops startup.

A bundle has one of two kinds, set by the `kind` key in `manifest.json`:

- `embedding_head` is a frozen PE-Core B-16 trunk with a logistic regression head. A manifest
  without `kind` has this kind.
- `classifier` is the fine-tuned ResNet-50, which outputs the three class logits directly.

`train_split` names the training data: `e5` (default for `embedding_head`) or `holdout`
(the fixed split in `experiments/splits/holdout_split.csv`).

## Embedding Head

`manifest.json` uses this format. Replace the example hashes and source commit with
the actual lowercase hexadecimal values. Unknown keys are rejected, including
inside the nested objects.

```json
{
  "kind": "embedding_head",
  "train_split": "e5",
  "name": "PE-Core B-16",
  "timm_model": "vit_pe_core_base_patch16_224",
  "create_kwargs": {"num_classes": 1024, "global_pool": "map"},
  "preprocess": {
    "image_size": 224,
    "resize_mode": "squash",
    "interpolation": "bilinear",
    "mean": [0.5, 0.5, 0.5],
    "std": [0.5, 0.5, 0.5]
  },
  "files": {
    "visual.safetensors": "<sha256>",
    "head.npz": "<sha256>",
    "rule.json": "<sha256>",
    "parity.csv": "<sha256>",
    "parity_embeddings.npy": "<sha256>"
  },
  "source_commit": "<commit>",
  "display": {"cv_macro_f1": 0.7933, "test_macro_f1": null}
}
```

- `visual.safetensors` stores the full timm model state dict in fp32.
- `head.npz` stores the string array `classes` in order `anak`, `remaja`, `dewasa`.
  Its finite floating-point arrays are `scaler_mean` and `scaler_scale` (1024 each),
  `coef` (3 × 1024) and `intercept` (3). All scales are positive.
- Each entry in `files` is a 64-digit SHA-256. Both weight files are required.
  When provided, list both parity files together. An omitted `rule.json` selects `mean`.
- `source_commit` is an abbreviated or full Git commit hash. Each `display` score
  is a number from 0 to 1, `null` or omitted. Use `{}` if both scores are absent.
- `parity.csv` has 20 training screenshots with columns
  `appid,order_idx,sha256,p_anak,p_remaja,p_dewasa`. Here `sha256` hashes the original
  screenshot file. The rows match the order in `parity_embeddings.npy`, a
  floating-point array of shape (20, 1024).

## Classifier

```json
{
  "kind": "classifier",
  "train_split": "holdout",
  "name": "ResNet-50 fine-tuned",
  "architecture": "torchvision_resnet50_finetune",
  "preprocess": {
    "height": 224,
    "width": 400,
    "resize_mode": "letterbox_v1",
    "interpolation": "bilinear",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225]
  },
  "files": {
    "weights.safetensors": "<sha256>",
    "rule.json": "<sha256>",
    "parity.csv": "<sha256>"
  },
  "source_commit": "<commit>",
  "display": {"val_macro_f1": 0.79, "test_macro_f1": 0.68}
}
```

- `weights.safetensors` stores the fp32 state dict of a module with `base` (torchvision
  ResNet-50 without its pooling and final layer) and `head` (average pool, flatten, dropout,
  linear layer with three outputs in order `anak`, `remaja`, `dewasa`).
- `letterbox_v1` resizes to the height with the aspect ratio kept, then crops the center or
  pads with black to the width.
- `weights.safetensors` and `rule.json` are required. The page shows `test_macro_f1` only,
  because the validation games chose the training epoch.

## Game Rule

`rule.json` is a JSON object with `family`, `params` and an optional `cv` object
for research metadata. Parameter keys depend on the family. Unknown keys outside
`cv` are rejected.

| Family | Parameters |
| --- | --- |
| `mean` | `{}` |
| `count` | `{"k": 2, "t_d": 0.5, "t_r": 0.5}` |
| `mean_threshold` | `{"t_d": 0.5, "t_r": 0.5}` |

`k` is a positive integer, capped at the number of screenshots. Both thresholds
are between 0 and 1 inclusive.

## Checks

Run these commands from `apps/dashboard/` with the project Python. The tools
use `config.yaml` by default. Use `--config` to point them at a separate configuration.

```sh
.venv/bin/python -m scripts.parity_check
.venv/bin/python -m scripts.benchmark_predict
.venv/bin/python -m scripts.predict_example
```

The parity check covers every bundle found. The example generator writes
`research/predict_example.json` from the trained bundle.
The benchmark reports cold starts, warm predictions, the time to switch models, both
explanation methods and the worker's peak memory. For a local run,
`python -m scripts.make_dev_bundle <empty-directory> [--kind classifier]` builds a
random-weight bundle entirely offline. Point a separate config at it for benchmarking.
