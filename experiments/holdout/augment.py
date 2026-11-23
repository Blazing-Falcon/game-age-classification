"""Saved training copies and their pixel-derived artifacts for Experiment H."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from dl import common as dc
import augment
import features as pixel_features
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from dl import embed as de
from holdout.common import (AUG_DIR, AUG_INDEX, FIG_H, RESULTS_H, ROOT, SEED,
                            SPLIT_FILE, labelled_table, split_hash, train_table)

N_COPIES = 754
PARAMS_FILE = RESULTS_H / "aug_params.csv"
COPY_MANIFEST = AUG_DIR / "manifest.json"
IMAGE_CACHE = dc.CACHE / "images_224x400_holdout_aug.npy"
IMAGE_MANIFEST = dc.CACHE / "images_224x400_holdout_aug.manifest.json"
IMAGE_INDEX = dc.CACHE / "images_224x400_holdout_aug.index.csv"
FEATURE_FILE = ROOT / "features" / "holdout_aug.parquet"
FEATURE_MANIFEST = FEATURE_FILE.with_suffix(".manifest.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def csv_bytes(table):
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


def current(path, manifest, inputs, params):
    matches, _ = dc.manifest_check(manifest, inputs, params)
    return (matches and path.is_file()
            and dc.sha256_file(path) == read_json(manifest).get("content_hash"))


def params():
    sources = labelled_table("train")
    sources = sources.loc[sources.target == "dewasa"]
    assert len(sources) == 377
    rng = np.random.default_rng(SEED)
    rows = []
    for r in sources.to_dict("records"):
        for copy in (0, 1):
            rows.append({"aug_id": f"{r['image_id']}_c{copy}", "image_id": r["image_id"],
                         "copy": copy, "appid": r["appid"], "cv_group": r["cv_group"],
                         "target": r["target"], "file": r["file"], "flip": int(copy == 0),
                         "area": rng.uniform(0.85, 1.0), "x0": rng.uniform(), "y0": rng.uniform(),
                         "brightness": rng.uniform(-0.1, 0.1), "contrast": rng.uniform(-0.1, 0.1),
                         "jpeg_quality": int(rng.integers(75, 96))})
    content = csv_bytes(pd.DataFrame(rows))
    manifest = dc.CACHE / "holdout_aug_params.manifest.json"
    inputs = {"split_sha256": split_hash()}
    settings = {"seed": SEED, "copies_per_source": 2}
    if (current(PARAMS_FILE, manifest, inputs, settings)
            and PARAMS_FILE.read_bytes() == content):
        print("params: up to date, skipping", flush=True)
        return
    atomic_bytes(PARAMS_FILE, content)
    dc.write_manifest(manifest, inputs, settings, dc.sha256_file(PARAMS_FILE))
    print(f"params: {len(rows)} rows", flush=True)


def copies_spec():
    return ({"split_sha256": split_hash(), "params_sha256": dc.sha256_file(PARAMS_FILE),
             "n_copies": N_COPIES}, {"transform": "src/augment.py transform", "format": "png"})


def files_hash(files):
    return dc.sha256_text(json.dumps(files, sort_keys=True))


def copies_hash():
    assert dc.manifest_check(COPY_MANIFEST, *copies_spec())[0], "copies manifest is stale"
    return read_json(COPY_MANIFEST)["content_hash"]


def copy_worker(p):
    out = augment.transform(cv2.imread(str(ROOT / p["file"]), cv2.IMREAD_COLOR), p)
    ok, buffer = cv2.imencode(".png", out)
    assert ok, f"PNG encoding failed: {p['aug_id']}"
    path = AUG_DIR / f"{p['aug_id']}.png"
    atomic_bytes(path, buffer.tobytes())
    return p["aug_id"], dc.sha256_file(path)


def copies():
    inputs, settings = copies_spec()
    table = pd.read_csv(PARAMS_FILE)
    assert len(table) == N_COPIES and table.aug_id.is_unique
    index = table[["aug_id", "image_id", "appid", "cv_group", "target", "copy"]].copy()
    index["file"] = [f"cache/holdout_aug/{key}.png" for key in table.aug_id]
    if (dc.manifest_check(COPY_MANIFEST, inputs, settings)[0] and AUG_INDEX.exists()
            and (AUG_DIR / "files.json").exists()):
        files = read_json(AUG_DIR / "files.json")
        if (AUG_INDEX.read_bytes() == csv_bytes(index)
                and set(files) == set(table.aug_id)
                and files_hash(files) == read_json(COPY_MANIFEST)["content_hash"]
                and all((AUG_DIR / f"{key}.png").is_file()
                        and dc.sha256_file(AUG_DIR / f"{key}.png") == value
                        for key, value in files.items())):
            print("copies: up to date, skipping", flush=True)
            return
    AUG_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        files = dict(pool.map(copy_worker, table.to_dict("records"), chunksize=8))
    atomic_bytes(AUG_INDEX, csv_bytes(index))
    dc.atomic_write_json(AUG_DIR / "files.json", files)
    dc.write_manifest(COPY_MANIFEST, inputs, settings, files_hash(files))
    print(f"copies: {len(files)} PNGs", flush=True)


def feature_worker(file):
    return pixel_features.extract(ROOT / file)


def features():
    inputs = {"copies_hash": copies_hash()}
    settings = {"n_features": len(pixel_features.COLUMNS)}
    if current(FEATURE_FILE, FEATURE_MANIFEST, inputs, settings):
        print("features: up to date, skipping", flush=True)
        return
    index = pd.read_csv(AUG_INDEX)
    with ProcessPoolExecutor(max_workers=8) as pool:
        values = np.vstack(list(pool.map(feature_worker, index.file, chunksize=8))).astype(np.float32)
    assert values.shape == (N_COPIES, 3367) and np.isfinite(values).all()
    table = pd.DataFrame(values, columns=pixel_features.COLUMNS)
    table.insert(0, "aug_id", index.aug_id)
    FEATURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = FEATURE_FILE.with_name(FEATURE_FILE.name + ".tmp")
    table.to_parquet(temporary, index=False)
    os.replace(temporary, FEATURE_FILE)
    dc.write_manifest(FEATURE_MANIFEST, inputs, settings, dc.sha256_file(FEATURE_FILE))
    print(f"features: {values.shape}", flush=True)


def cache_spec():
    return ({"copies_hash": copies_hash(), "n_rows": N_COPIES},
            {"height": 224, "width": 400, "method": "letterbox_v1"})


def cache():
    inputs, settings = cache_spec()
    index = pd.read_csv(AUG_INDEX)
    row_index = pd.DataFrame({"row": np.arange(N_COPIES), "aug_id": index.aug_id})
    if (current(IMAGE_CACHE, IMAGE_MANIFEST, inputs, settings) and IMAGE_INDEX.exists()
            and IMAGE_INDEX.read_bytes() == csv_bytes(row_index)):
        print("cache: up to date, skipping", flush=True)
        return
    temporary = IMAGE_CACHE.with_name(IMAGE_CACHE.name + ".tmp")
    images = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8,
                                      shape=(N_COPIES, 224, 400, 3))
    for row, file in enumerate(index.file):
        images[row] = dc.letterbox(ROOT / file)
    images.flush()
    del images
    os.replace(temporary, IMAGE_CACHE)
    atomic_bytes(IMAGE_INDEX, csv_bytes(row_index))
    dc.write_manifest(IMAGE_MANIFEST, inputs, settings, dc.sha256_file(IMAGE_CACHE))
    print(f"cache: {(N_COPIES, 224, 400, 3)}", flush=True)


class ImageRows:
    def __init__(self, n_rows, cache_path=None, files=None):
        self.n_rows = n_rows
        self.cache_path = cache_path
        self.files = files
        self.preprocess = None
        self.images = None

    def __len__(self):
        return self.n_rows

    def __getstate__(self):
        state = self.__dict__.copy()
        state["images"] = None
        return state

    def __getitem__(self, row):
        if self.files is not None:
            with Image.open(ROOT / self.files[row]) as image:
                return self.preprocess(image.convert("RGB"))
        import torch

        if self.images is None:
            self.images = np.load(self.cache_path, mmap_mode="r")
        return torch.from_numpy(self.images[row].copy()).permute(2, 0, 1)


def embed_rows(name, dataset):
    import torch
    from torch.utils.data import DataLoader

    _, settings = de.embedding_spec(name)
    clip = name in de.OPEN_CLIP_MODELS
    if clip:
        os.environ["HF_HUB_OFFLINE"] = "1"
        import open_clip

        model_name, tag = de.OPEN_CLIP_MODELS[name]
        model, _, dataset.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=tag)
    else:
        from torchvision import models
        from dl.models import EmbedNet

        weights = models.get_model_weights(name.removesuffix("_fc7"))[settings["weights"]]
        checkpoint = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / Path(urlparse(weights.url).path).name
        if not checkpoint.is_file():
            raise FileNotFoundError(f"offline weights missing: {checkpoint}")
        model = EmbedNet(name)
    model = model.float().eval().cuda()
    loader = DataLoader(dataset, batch_size=settings.get("batch_size", 32), shuffle=False,
                        num_workers=2, persistent_workers=True, pin_memory=True)
    mean = torch.tensor(dc.IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(dc.IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
    values = []
    with torch.no_grad():
        for images in loader:
            images = images.cuda(non_blocking=True).float()
            if clip:
                output = torch.nn.functional.normalize(model.encode_image(images).float(), dim=-1)
            else:
                images.div_(255).sub_(mean).div_(std)
                output = model(images)
            values.append(output.cpu().numpy())
    result = np.concatenate(values)
    assert result.shape == (len(dataset), de.DIMS[name]) and result.dtype == np.float32
    assert np.isfinite(result).all()
    return result


def copy_embedding_spec(name):
    _, settings = de.embedding_spec(name)
    inputs = {"copies_hash": copies_hash(), "n_rows": N_COPIES}
    if name not in de.OPEN_CLIP_MODELS:
        assert current(IMAGE_CACHE, IMAGE_MANIFEST, *cache_spec()), "copy image cache is stale"
        inputs["cache_content_hash"] = read_json(IMAGE_MANIFEST)["content_hash"]
    return inputs, settings


def copy_embedding_check(name):
    path = dc.CACHE / f"emb_{name}_holdout_aug.npy"
    manifest = path.with_suffix(".manifest.json")
    if not current(path, manifest, *copy_embedding_spec(name)):
        return False
    values = np.load(path, mmap_mode="r")
    return values.shape == (N_COPIES, de.DIMS[name]) and values.dtype == np.float32


def embed(name):
    inputs, settings = copy_embedding_spec(name)
    if copy_embedding_check(name):
        print(f"embed {name}: up to date, skipping", flush=True)
        return
    assert de.embedding_check(name, *de.embedding_spec(name))[0], "E5 embedding is stale"
    clip = name in de.OPEN_CLIP_MODELS
    index = pd.read_csv(AUG_INDEX)
    dataset = ImageRows(N_COPIES, IMAGE_CACHE, index.file.tolist() if clip else None)
    values = embed_rows(name, dataset)
    original_cache, original_index = dc.load_cache()
    assert len(original_cache) == len(original_index) == de.N_ROWS
    assert np.array_equal(original_index.row, np.arange(de.N_ROWS))
    del original_cache
    files = None
    if clip:
        file_table = pd.read_csv(ROOT / "dataset_v3" / "images_v3.csv", usecols=["image_id", "file"])
        files = file_table.set_index("image_id").loc[original_index.image_id.iloc[:64], "file"].tolist()
    originals = embed_rows(name, ImageRows(64, dc.CACHE / "images_224x400.npy", files))
    expected = np.load(dc.CACHE / f"emb_{name}.npy", mmap_mode="r")
    difference = float(np.max(np.abs(originals - expected[:64])))
    print(f"embed {name}: self-check max absolute difference {difference:.9g}", flush=True)
    assert difference <= 1e-3, f"embedding pipeline mismatch: {difference}"
    path = dc.CACHE / f"emb_{name}_holdout_aug.npy"
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values)
    os.replace(temporary, path)
    dc.write_manifest(path.with_suffix(".manifest.json"), inputs, settings, dc.sha256_file(path))
    print(f"embed {name}: {values.shape}", flush=True)


def check():
    index = pd.read_csv(AUG_INDEX)
    files = read_json(AUG_DIR / "files.json")
    assert len(index) == len(files) == len(list(AUG_DIR.glob("*.png"))) == N_COPIES
    assert index.aug_id.is_unique and set(index.aug_id) == set(files)
    assert files_hash(files) == copies_hash()
    for r in index.to_dict("records"):
        assert r["file"] == f"cache/holdout_aug/{r['aug_id']}.png"
        assert dc.sha256_file(ROOT / r["file"]) == files[r["aug_id"]]
        assert r["aug_id"] == f"{r['image_id']}_c{r['copy']}"
    sources = labelled_table("train").set_index("image_id")
    assert set(index.image_id) == set(sources.index[sources.target == "dewasa"])
    for image_id, rows in index.groupby("image_id"):
        assert sorted(rows["copy"].tolist()) == [0, 1]
        source = sources.loc[image_id]
        assert source.target == "dewasa"
        for column in ("target", "appid", "cv_group"):
            assert (rows[column] == source[column]).all()
    original_manifest = read_json(dc.CACHE / "images_224x400.manifest.json")
    assert dc.sha256_file(dc.CACHE / "images_224x400.npy") == original_manifest["content_hash"]
    original_index = pd.read_csv(dc.CACHE / "images_index.csv")
    split_ids = pd.read_csv(SPLIT_FILE, usecols=["image_id"]).image_id
    assert len(original_index) == len(split_ids) == 6955
    assert original_index.image_id.is_unique and set(original_index.image_id) == set(split_ids)
    for name in de.BACKBONE_NAMES:
        original = de.embedding_check(name, *de.embedding_spec(name))
        print(f"{name}: E5 {original}; copies manifest matches: {copy_embedding_check(name)}", flush=True)
        assert original[0], f"E5 {name}: {original[1]}"
    print("check: ok", flush=True)


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for label, table in (("train none", train_table("none")), ("train aug", train_table("aug")),
                         ("val", labelled_table("val"))):
        counts = table.target.value_counts()
        rows.append({"role": label, **{c: int(counts.get(c, 0)) for c in dc.CLASSES}})
    test = pd.read_csv(RESULTS_H / "split_counts.csv").set_index("role").loc["test"]
    rows.append({"role": "test", **{c: int(test[c]) for c in dc.CLASSES}})
    table = pd.DataFrame(rows)
    path = FIG_H / "class_counts.png"
    csv_path = RESULTS_H / "class_counts.csv"
    manifest = dc.CACHE / "holdout_class_counts.manifest.json"
    inputs = {"counts_sha256": dc.sha256_text(csv_bytes(table).decode("utf-8"))}
    if (current(path, manifest, inputs, {"figure": "class_counts_v1"}) and csv_path.exists()
            and csv_path.read_bytes() == csv_bytes(table)):
        print("figure: up to date, skipping", flush=True)
        return
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(table))
    for i, category in enumerate(dc.CLASSES):
        bars = ax.bar(x + (i - 1) * 0.25, table[category], width=0.25, label=category)
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xticks(x, table.role)
    ax.set_ylabel("Images")
    ax.set_title("Experiment H: Class Counts")
    ax.set_ylim(0, table[dc.CLASSES].to_numpy().max() * 1.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    fig.savefig(temporary, format="png", dpi=160)
    plt.close(fig)
    os.replace(temporary, path)
    atomic_bytes(csv_path, csv_bytes(table))
    dc.write_manifest(manifest, inputs, {"figure": "class_counts_v1"}, dc.sha256_file(path))
    print(table.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("params", "copies", "features", "cache", "embed", "check", "figure", "all"))
    parser.add_argument("--backbone", choices=(*de.BACKBONE_NAMES, "all"), default="all")
    args = parser.parse_args()
    for stage in (("params", "copies", "features", "cache", "embed", "check", "figure")
                  if args.stage == "all" else (args.stage,)):
        if stage == "embed":
            for name in de.BACKBONE_NAMES if args.backbone == "all" else (args.backbone,):
                embed(name)
        else:
            globals()[stage]()


if __name__ == "__main__":
    main()
