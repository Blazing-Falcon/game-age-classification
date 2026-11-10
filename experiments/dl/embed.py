"""Frozen pixel embeddings and grouped nested logistic regression heads."""
import argparse
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from PIL import Image

from dl.common import (CACHE, CLASSES, IMAGENET_MEAN, IMAGENET_STD, RESULTS_DL,
                       ROOT, TARGET_COL, atomic_to_csv, atomic_write_json,
                       git_commit, load_cache, manifest_check, sha256_file,
                       test_table, train_table, write_manifest)

BACKBONE_NAMES = ("mobilenet_v3_large", "resnet50", "vgg16", "vgg16_fc7", "clip_vitb16",
                  "pe_core_b16", "pe_core_l14_336")
DIMS = dict(zip(BACKBONE_NAMES, (960, 2048, 512, 4096, 512, 1024, 1024)))
OPEN_CLIP_MODELS = {"clip_vitb16": ("ViT-B-16", "laion2b_s34b_b88k"),
                    "pe_core_b16": ("PE-Core-B-16", "meta"),
                    "pe_core_l14_336": ("PE-Core-L-14-336", "meta")}
C_GRID = [0.001, 0.01, 0.1, 1]
N_ROWS = 6955


class EmbeddingDataset:
    def __init__(self, n_rows, files=None, preprocess=None):
        self.n_rows = n_rows
        self.files = files
        self.preprocess = preprocess
        self.cache = None

    def __len__(self):
        return self.n_rows

    def __getstate__(self):
        state = self.__dict__.copy()
        state["cache"] = None
        return state

    def __getitem__(self, row):
        if self.files is not None:
            with Image.open(ROOT / self.files[row]) as image:
                return self.preprocess(image.convert("RGB"))
        import torch

        if self.cache is None:
            self.cache, _ = load_cache()
        return torch.from_numpy(self.cache[row].copy()).permute(2, 0, 1)


def embedding_spec(name):
    from dl.models import BACKBONES

    cache_manifest = json.loads((CACHE / "images_224x400.manifest.json").read_text(encoding="utf-8"))
    clip = name in OPEN_CLIP_MODELS
    inputs = {"n_rows": N_ROWS}
    if clip:
        inputs["file_list_sha256"] = cache_manifest["inputs"]["file_list_sha256"]
    else:
        inputs["cache_content_hash"] = cache_manifest["content_hash"]
    params = {"backbone": name,
              "weights": OPEN_CLIP_MODELS[name][1] if clip else BACKBONES[name.removesuffix("_fc7")][0],
              "pooling": "clip_image" if clip else "fc7" if name == "vgg16_fc7" else "gap",
              "normalization": "clip" if clip else "imagenet", "dtype": "float32"}
    if name.startswith("pe_core_"):
        from huggingface_hub import try_to_load_from_cache

        model, _ = OPEN_CLIP_MODELS[name]
        cache_dir = Path(os.environ["HF_HOME"]) / "hub"
        weights = try_to_load_from_cache(f"timm/{model}", "open_clip_model.safetensors",
                                         cache_dir=cache_dir)
        if not isinstance(weights, str) or not Path(weights).is_file():
            raise FileNotFoundError(
                f"offline PE-Core weights missing: timm/{model}/open_clip_model.safetensors "
                f"under {cache_dir}; populate the local Hugging Face cache before embedding")
        params.update(open_clip_model=model, normalization="open_clip",
                      batch_size=16 if name == "pe_core_l14_336" else 32,
                      weights_sha256=sha256_file(weights))
    return inputs, params


def embedding_check(name, inputs, params):
    path = CACHE / f"emb_{name}.npy"
    manifest_path = CACHE / f"emb_{name}.manifest.json"
    matches, reason = manifest_check(manifest_path, inputs, params)
    if matches:
        if not path.exists():
            return False, "missing embedding file"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sha256_file(path) != manifest.get("content_hash"):
            return False, "embedding content hash"
        try:
            array = np.load(path, mmap_mode="r")
            if array.shape != (N_ROWS, DIMS[name]) or array.dtype != np.float32:
                return False, "embedding shape or dtype"
        except (ValueError, OSError):
            return False, "invalid embedding file"
    return matches, reason


def embed(name):
    inputs, params = embedding_spec(name)
    matches, reason = embedding_check(name, inputs, params)
    if matches:
        print("embed: up to date, skipping", flush=True)
        return
    print(f"embed: rebuilding ({reason})", flush=True)
    started = time.monotonic()
    import torch
    from torch.utils.data import DataLoader

    cache, index = load_cache()
    assert len(index) == len(cache) == N_ROWS
    assert np.array_equal(index.row, np.arange(N_ROWS)), "cache index is not in row order"
    del cache
    clip = name in OPEN_CLIP_MODELS
    if clip:
        # Hugging Face must resolve the supplied weights entirely from its local cache.
        os.environ["HF_HUB_OFFLINE"] = "1"
        import open_clip

        model_name, tag = OPEN_CLIP_MODELS[name]
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=tag)
        files = pd.concat([train_table(), test_table()]).set_index("image_id").loc[index.image_id, "file"]
        dataset = EmbeddingDataset(N_ROWS, files.to_list(), preprocess)
    else:
        from torchvision import models
        from dl.models import EmbedNet

        weights = models.get_model_weights(name.removesuffix("_fc7"))[params["weights"]]
        checkpoint = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / Path(urlparse(weights.url).path).name
        if not checkpoint.is_file():
            raise FileNotFoundError(f"offline weights missing: {checkpoint}")
        model = EmbedNet(name)
        dataset = EmbeddingDataset(N_ROWS)
    model = model.float().eval().cuda()
    loader = DataLoader(dataset, batch_size=params.get("batch_size", 32), shuffle=False, num_workers=2,
                        persistent_workers=True, pin_memory=True)
    mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
    path = CACHE / f"emb_{name}.npy"
    temporary = path.with_name(path.name + ".tmp")
    embeddings = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                          shape=(N_ROWS, DIMS[name]))
    offset = 0
    with torch.no_grad():
        for images in loader:
            images = images.cuda(non_blocking=True).float()
            if clip:
                features = torch.nn.functional.normalize(model.encode_image(images).float(), dim=-1)
            else:
                images.div_(255).sub_(mean).div_(std)
                features = model(images)
            values = features.cpu().numpy()
            assert values.shape == (len(images), DIMS[name])
            assert np.isfinite(values).all(), "non-finite embedding"
            embeddings[offset:offset + len(values)] = values
            offset += len(values)
    assert offset == N_ROWS
    mean_norm = float(np.linalg.norm(embeddings, axis=1).mean())
    embeddings.flush()
    del embeddings
    os.replace(temporary, path)
    write_manifest(CACHE / f"emb_{name}.manifest.json", inputs, params, sha256_file(path))
    print(f"embed: shape {(N_ROWS, DIMS[name])}, mean norm {mean_norm:.6f}, "
          f"minutes {(time.monotonic() - started) / 60:.2f}", flush=True)


def head(name, target_col=TARGET_COL):
    import train
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from dl.train import append_experiment, config_id
    from evaluate import metrics

    inputs, params = embedding_spec(name)
    matches, reason = embedding_check(name, inputs, params)
    if not matches:
        raise ValueError(f"embedding is unavailable or stale ({reason}); run embed first")
    manifest = json.loads((CACHE / f"emb_{name}.manifest.json").read_text(encoding="utf-8"))
    index = pd.read_csv(CACHE / "images_index.csv")
    rows = index.loc[index.split == "train"]
    table = train_table(target_col)
    assert len(rows) == len(table) == 5681
    assert np.array_equal(rows.image_id, table.image_id), "training image order differs"
    # Only training rows are materialized; the remaining memmap rows stay unread.
    embeddings = np.load(CACHE / f"emb_{name}.npy", mmap_mode="r")
    X = embeddings[rows.row.to_numpy()]
    del embeddings
    assert np.isfinite(X).all(), "non-finite training embedding"
    y = table.target.to_numpy()
    assert np.isin(y, CLASSES).all(), "unknown target label"
    groups, folds = table.cv_group.to_numpy(), table.fold.to_numpy()
    cfg = {"arm": "t5" if name.startswith("pe_core_") else "r" if name in OPEN_CLIP_MODELS else "t1",
           "backbone": name,
           "target_col": target_col, "C_grid": C_GRID, "scaler": "standard",
           "max_iter": 5000, "class_weight": "balanced", "inner_cv": "train.inner_cv()",
           "embedding_hash": manifest["content_hash"]}
    identifier = config_id(cfg)
    scores = []
    for k in range(5):
        directory = RESULTS_DL / "runs" / cfg["arm"] / name / identifier / f"fold{k}"
        if (directory / "done.json").exists():
            done = json.loads((directory / "done.json").read_text(encoding="utf-8"))
            scores.append(done["outer"]["macro_f1"])
            print(f"head: fold{k} skipping (done)", flush=True)
            continue
        started = time.monotonic()
        atomic_write_json(directory / "config.json", {**cfg, "config_id": identifier})
        try:
            tr, val = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            search = GridSearchCV(
                Pipeline([("scale", StandardScaler()),
                          ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
                {"clf__C": C_GRID}, scoring="f1_macro", cv=train.inner_cv(), n_jobs=4, refit=True)
            search.fit(X[tr], y[tr], groups=groups[tr])
            pred = search.predict(X[val])
            probabilities = search.predict_proba(X[val])[:, [list(search.classes_).index(c) for c in CLASSES]]
            predictions = pd.DataFrame({"image_id": table.image_id.to_numpy()[val],
                                        "true": y[val], "pred": pred})
            predictions[[f"p_{c}" for c in CLASSES]] = probabilities
            atomic_to_csv(predictions, directory / "preds.csv")
            inner = pd.DataFrame({"C": [p["clf__C"] for p in search.cv_results_["params"]],
                                  "mean_test_score": search.cv_results_["mean_test_score"],
                                  "std_test_score": search.cv_results_["std_test_score"]})
            atomic_to_csv(inner, directory / "inner_cv.csv")
            done = {"config_id": identifier, "cfg": cfg, "fold": k,
                    "outer": metrics(y[val], pred), "best_C": search.best_params_["clf__C"],
                    "inner_macro_f1": float(search.best_score_),
                    "minutes": (time.monotonic() - started) / 60,
                    "finished": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit()}
            append_experiment(cfg, k, f"C={done['best_C']}",
                              inner_val_macro_f1=done["inner_macro_f1"],
                              outer_macro_f1=done["outer"]["macro_f1"], minutes=done["minutes"])
            atomic_write_json(directory / "done.json", done)
        except Exception as error:
            append_experiment(cfg, k, f"failed: {type(error).__name__}: {error}")
            raise
        scores.append(done["outer"]["macro_f1"])
        print(f"head: fold{k} macro F1 {scores[-1]:.4f}, C={done['best_C']}, "
              f"inner {done['inner_macro_f1']:.4f}, minutes {done['minutes']:.2f}", flush=True)
    print(f"head: outer macro F1 mean {np.mean(scores):.4f}, sd {np.std(scores, ddof=1):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("embed", "head"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--backbone", choices=BACKBONE_NAMES, required=True)
        if command == "head":
            subparser.add_argument("--target-col", default=TARGET_COL)
    args = parser.parse_args()
    if args.command == "embed":
        embed(args.backbone)
    else:
        head(args.backbone, args.target_col)


if __name__ == "__main__":
    main()
