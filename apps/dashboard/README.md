# Steam Age Dataset

A read-only website for a frozen collection of Steam games and screenshots. It shows
PEGI and ESRB labels, age groups, annotations, dataset quality, and export downloads
in Indonesian and English. Research pages show the frozen experiment results.
Predict uses a local PE-Core B-16 bundle to estimate a game's age group from screenshots.

## Run

Copy `config.example.yaml` to `config.yaml` and set the paths and frozen export name.
The app checks `db.expected_revision` and loads the export manifest at startup.

```sh
docker compose up --build
```

Open `http://127.0.0.1:8000`. Set `APP_PORT` to change the port. `APP_PASSWORD` is
empty by default. Set it to enable HTTP Basic authentication.

With project dependencies installed, use `python -m uvicorn app.main:app --port 8020
--workers 1` for local development and `python -m app.cli stats` for database totals.

## Data Layout

Paths in `config.yaml` are relative to the config file. Use `APP_CONFIG` to select
a different file.

- `data/db/app.sqlite` holds the frozen SQLite database at revision `0003`.
- `data/images/` holds local screenshots at the paths stored in the database.
- `data/exports/<export_name>/` holds the manifest and downloadable files.
- `data/exports/<export_name>.zip` and `<export_name>.zip.sha256` hold the archive and checksum.
- `data/raw/appdetails/` can hold optional saved Steam metadata for game detail pages.

Give the web service read access to these files. Alembic migrations are used to build
test databases.

## Model Bundle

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
- `parity.csv` has 20 E5 training screenshots with columns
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
