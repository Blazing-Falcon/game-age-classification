# Model Bundle

Set `predict.bundle_dir` to the PE-Core B-16 bundle directory. The default,
`data/bundles/pe_core_b16/`, is inside Docker's read-only data mount. The app verifies
every listed checksum at startup. The first prediction starts a separate model
process. The app stops it after `predict.idle_unload_s` idle seconds (600 by default).
An absent directory leaves Predict unavailable. A directory with missing files,
bad checksums or invalid metadata stops startup.

`manifest.json` uses this format. Replace the example hashes and source commit with
the actual lowercase hexadecimal values. Unknown keys are rejected, including
inside the nested objects.

```json
{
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

Run these commands from the repository root with the project Python. The tools
use `config.yaml` by default. Use `--config` to point the checks and example
generator at a separate configuration.

```sh
.venv/bin/python -m scripts.parity_check
.venv/bin/python -m scripts.benchmark_predict
.venv/bin/python -m scripts.predict_example
```

The example generator writes `research/predict_example.json` from the trained bundle.
The benchmark reports the first prediction with a fresh worker and subsequent warm predictions.
For a local timing run, `python -m scripts.make_dev_bundle <empty-directory>` builds a
random-weight bundle entirely offline. Point a separate config at it for benchmarking.
