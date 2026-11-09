"""Prepare local images, the shared pixel cache and fixed experiment inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dl.common import (CACHE, CLASSES, CONFIGS, FIG_DL, H, ROOT, SEED, SPLITS,
                       TARGET_COL, W, atomic_to_csv, atomic_write_json, letterbox,
                       load_cache, manifest_check, sha256_file, sha256_text,
                       test_table, train_table, write_manifest)


def blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def copy():
    images = pd.read_csv(ROOT / "dataset_v3" / "images_v3.csv")
    extras = images.loc[images.extra == 1]
    assert len(extras) == 1909, f"expected 1909 extras, got {len(extras)}"
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", "origin/master", "--", "dataset/images"], cwd=ROOT)
    blobs = {}
    for entry in listing.split(b"\0"):
        if entry:
            metadata, name = entry.split(b"\t", 1)
            blobs[name.decode()] = metadata.split()[2].decode()
    copied = present = 0
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            for row in extras.itertuples(index=False):
                source = f"dataset/images/{row.appid}/{Path(row.file).name}"
                assert source in blobs, f"missing master blob: {source}"
                expected = blobs[source]
                destination = ROOT / row.file
                if destination.exists() and blob_id(destination.read_bytes()) == expected:
                    present += 1
                else:
                    process.stdin.write((expected + "\n").encode())
                    process.stdin.flush()
                    header = process.stdout.readline().split()
                    assert len(header) == 3 and header[1] == b"blob", f"cannot read blob {source}"
                    data = process.stdout.read(int(header[2]))
                    assert process.stdout.read(1) == b"\n", f"invalid blob response: {source}"
                    assert blob_id(data) == expected, f"blob hash mismatch: {source}"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_name(destination.name + ".tmp")
                    temporary.write_bytes(data)
                    os.replace(temporary, destination)
                    copied += 1
                assert blob_id(destination.read_bytes()) == expected, f"destination hash mismatch: {destination}"
        finally:
            process.stdin.close()
        assert process.wait() == 0, "git cat-file failed"
    files = pd.concat([train_table(), test_table()], ignore_index=True)
    assert len(files) == 6955, f"expected 6955 required images, got {len(files)}"
    for file in files.file:
        assert (ROOT / file).is_file(), f"missing required image: {file}"
    print(f"extras: copied {copied}, already present {present}, total {len(extras)}", flush=True)


def check():
    folds = pd.read_csv(SPLITS / "cv_folds.csv")
    assert len(folds) == 5681, f"cv row count: {len(folds)}"
    counts = folds.target.value_counts().to_dict()
    assert counts == {"anak": 2653, "remaja": 2532, "dewasa": 496}, f"target counts: {counts}"
    sizes = folds.groupby("fold").size()
    assert set(sizes.index) == set(range(5)) and sizes.isin([1136, 1137]).all(), f"fold sizes: {sizes.to_dict()}"
    print("PASS training rows, targets and folds", flush=True)
    test = test_table()
    labels = pd.read_csv(ROOT / "dataset_v3" / "images_v3.csv",
                         usecols=["image_id", "visual_age_v2"]).set_index("image_id")
    adults = (labels.loc[test.image_id, "visual_age_v2"] == "dewasa").sum()
    assert len(test) == 1274 and adults == 53, f"test count: {len(test)}, dewasa: {adults}"
    print("PASS test selection: 1274 images, 53 dewasa", flush=True)
    assert not set(test.appid) & set(folds.appid), "test appid overlaps training"
    assert not set(test.image_id) & set(folds.image_id), "test image_id overlaps training"
    print("PASS test/train appid and image_id separation", flush=True)
    digest = sha256_file(SPLITS / "test_appids.csv")
    assert digest == "d552fc355d9842c31349ab5cdb8fd150852e8136156865810033d556ed478201", f"test_appids sha256: {digest}"
    print("PASS test_appids SHA-256", flush=True)
    score = pd.read_csv(ROOT / "results/cv/main__linear_svc.folds.csv").macro_f1.mean()
    assert round(score, 4) == 0.5442, f"baseline mean macro_f1: {score}"
    print("PASS LinearSVC mean macro_f1: 0.5442", flush=True)


def cache():
    train, test = train_table(), test_table()
    table = pd.concat([train[["image_id", "file"]], test[["image_id", "file"]]], ignore_index=True)
    assert len(table) == 6955, f"cache row count: {len(table)}"
    lines = [f"{row.image_id},{row.file},{(ROOT / row.file).stat().st_size}"
             for row in table.itertuples(index=False)]
    inputs = {"n_rows": len(table), "file_list_sha256": sha256_text("\n".join(lines))}
    params = {"height": H, "width": W, "method": "letterbox_v1"}
    path = CACHE / "images_224x400.npy"
    index_path = CACHE / "images_index.csv"
    manifest = CACHE / "images_224x400.manifest.json"
    valid, reason = manifest_check(manifest, inputs, params)
    if valid and path.exists() and index_path.exists():
        print("cache: up to date, skipping", flush=True)
        return
    if valid:
        reason = "missing cache or index"
    print(f"cache: rebuilding ({reason})", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(len(table), H, W, 3))
    for i, file in enumerate(table.file):
        array[i] = letterbox(ROOT / file)
        if (i + 1) % 1000 == 0:
            print(f"cache: {i + 1}/{len(table)} images", flush=True)
    array.flush()
    del array
    os.replace(temporary, path)
    index = pd.DataFrame({"row": np.arange(len(table)), "image_id": table.image_id,
                          "split": ["train"] * len(train) + ["test"] * len(test)})
    atomic_to_csv(index, index_path)
    write_manifest(manifest, inputs, params, sha256_file(path))
    print(f"cache: wrote {len(table)} images", flush=True)


def contact():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    array, index = load_cache()
    rows = np.random.default_rng(SEED).choice(len(index), size=12, replace=False)
    figure, axes = plt.subplots(3, 4, figsize=(16, 7.5))
    for axis, row in zip(axes.flat, rows):
        axis.imshow(array[row])
        axis.set_title(str(index.iloc[row].image_id))
        axis.axis("off")
    figure.tight_layout()
    path = FIG_DL / "cache_check.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    figure.savefig(temporary, format="png", dpi=100)
    plt.close(figure)
    os.replace(temporary, path)
    print("contact: wrote reports/figures_dl/cache_check.png (12 images)", flush=True)


def split(target_col=TARGET_COL):
    suffix = "" if target_col == TARGET_COL else f"_{target_col}"
    path = SPLITS / f"dl_inner_val{suffix}.csv"
    manifest = path.with_suffix(".manifest.json")
    inputs = {"cv_folds.csv": sha256_file(SPLITS / "cv_folds.csv"), "target_col": target_col}
    params = {"n_splits": 5, "seed": SEED, "selection": "first split is val"}
    valid, reason = manifest_check(manifest, inputs, params)
    table = train_table(target_col)
    if valid and path.exists():
        output = pd.read_csv(path)
        print("split: up to date, skipping", flush=True)
    else:
        print(f"split: rebuilding ({reason if not valid else 'missing split file'})", flush=True)
        parts = []
        for fold in range(5):
            outer = table.loc[table.fold != fold].reset_index(drop=True)
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
            _, val = next(splitter.split(outer, outer.target, outer.cv_group))
            part = outer[["image_id"]].copy()
            part["outer_fold"] = fold
            part["inner_role"] = "train"
            part.loc[val, "inner_role"] = "val"
            parts.append(part)
        output = pd.concat(parts, ignore_index=True)
    for fold in range(5):
        part = output.loc[output.outer_fold == fold]
        outer = table.loc[table.fold != fold]
        assert part.image_id.tolist() == outer.image_id.tolist(), f"fold {fold}: outer rows or order differ"
        assert part.inner_role.isin(["train", "val"]).all(), f"fold {fold}: invalid inner role"
        val = table.loc[table.image_id.isin(part.loc[part.inner_role == "val", "image_id"])]
        train = table.loc[table.image_id.isin(part.loc[part.inner_role == "train", "image_id"])]
        share = len(val) / len(part)
        assert 0.17 <= share <= 0.23, f"fold {fold}: val share {share:.4f}"
        assert not set(val.cv_group) & set(train.cv_group), f"fold {fold}: group overlap"
        assert not set(part.image_id) & set(table.loc[table.fold == fold, "image_id"]), f"fold {fold}: outer leakage"
        assert set(CLASSES) <= set(val.target), f"fold {fold}: missing validation class"
        print(f"split: fold {fold}: train {len(train)}, val {len(val)}, val share {share:.4f}, checks passed", flush=True)
    if not (valid and path.exists()):
        atomic_to_csv(output, path)
        write_manifest(manifest, inputs, params, sha256_file(path))


def t3():
    rng = np.random.default_rng(SEED)
    configs = []
    for i in range(12):
        configs.append({"config_index": i,
                        "lr": float(f"{np.exp(rng.uniform(np.log(3e-4), np.log(3e-3))):.6g}"),
                        "width_mult": float(rng.choice([0.5, 1, 2])),
                        "dropout": float(rng.choice([0.2, 0.3, 0.5])),
                        "weight_decay": float(rng.choice([1e-5, 1e-4, 1e-3])),
                        "batch_size": int(rng.choice([32, 64]))})
    sampled = {"seed": SEED, "configs": configs}
    path = CONFIGS / "t3_search.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == sampled, "existing T3 configs differ from seeded sample"
        print("t3: 12 configs unchanged", flush=True)
    else:
        atomic_write_json(path, sampled)
        print("t3: wrote 12 configs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["copy", "check", "cache", "contact", "split", "t3", "all"])
    parser.add_argument("--target-col", default=TARGET_COL)
    args = parser.parse_args()
    commands = {"copy": copy, "check": check, "cache": cache, "contact": contact,
                "split": lambda: split(args.target_col), "t3": t3}
    for command in commands if args.command == "all" else [args.command]:
        commands[command]()


if __name__ == "__main__":
    main()
