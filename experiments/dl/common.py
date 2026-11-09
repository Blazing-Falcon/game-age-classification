"""Shared paths, data tables and cache helpers for E5."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
CACHE = ROOT / "cache"
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"
RESULTS_DL = ROOT / "results" / "dl"
FIG_DL = ROOT / "reports" / "figures_dl"
CONFIGS = ROOT / "configs"
SPLITS = ROOT / "splits"
CLASSES = ["anak", "remaja", "dewasa"]
SEED = 20261109
TARGET_COL = "visual_age_v2"
H, W = 224, 400
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))


def train_table(target_col=TARGET_COL) -> pd.DataFrame:
    folds = pd.read_csv(SPLITS / "cv_folds.csv")
    images = pd.read_csv(ROOT / "dataset_v3" / "images_v3.csv").set_index("image_id")
    rows = images.loc[folds.image_id]
    targets = rows[target_col].to_numpy()
    if target_col == TARGET_COL:
        assert np.array_equal(targets, folds.target.to_numpy()), "training targets differ from cv_folds.csv"
    table = folds[["image_id", "appid", "cv_group", "fold"]].copy()
    table["file"] = rows.file.to_numpy()
    table["target"] = targets
    return table


def test_table() -> pd.DataFrame:
    images = pd.read_csv(ROOT / "dataset_v3" / "images_v3.csv",
                         usecols=["image_id", "appid", "file", "exp1_split", "in_target_v2", "order_idx"])
    selected = images.loc[(images.exp1_split == "test") & (images.in_target_v2 == 1)
                          & (images.order_idx <= 4)]
    return selected.sort_values("image_id")[["image_id", "appid", "file"]].reset_index(drop=True)


def letterbox(path) -> np.ndarray:
    with Image.open(path) as source:
        rgb = source.convert("RGB")
        width = round(rgb.width * H / rgb.height)
        resized = np.asarray(rgb.resize((width, H), Image.BILINEAR))
    if width > W:
        left = (width - W) // 2
        return resized[:, left:left + W].copy()
    result = np.zeros((H, W, 3), dtype=np.uint8)
    left = (W - width) // 2
    result[:, left:left + width] = resized
    return result


def git_commit() -> str:
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    return commit + ("-dirty" if changes else "")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(s) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2) + "\n")


def atomic_to_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    df.to_csv(temporary, index=False)
    os.replace(temporary, path)


def manifest_check(path, inputs: dict, params: dict) -> tuple[bool, str]:
    path = Path(path)
    if not path.exists():
        return False, "no manifest"
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        return False, "invalid manifest"
    if not isinstance(stored, dict):
        return False, "invalid manifest"
    for section, expected in (("inputs", inputs), ("params", params)):
        actual = stored.get(section)
        if not isinstance(actual, dict):
            return False, section
        for key in dict.fromkeys([*expected, *actual]):
            if key not in expected or key not in actual or actual[key] != expected[key]:
                return False, f"{section}.{key}"
    return True, "up to date"


def write_manifest(path, inputs, params, content_hash):
    atomic_write_json(path, {"inputs": inputs, "params": params, "code_version": git_commit(),
                             "content_hash": content_hash, "created": datetime.now(timezone.utc).isoformat()})


def load_cache() -> tuple[np.memmap, pd.DataFrame]:
    return (np.load(CACHE / "images_224x400.npy", mmap_mode="r"),
            pd.read_csv(CACHE / "images_index.csv"))


def inner_split(outer_fold, target_col=TARGET_COL) -> tuple[np.ndarray, np.ndarray]:
    suffix = "" if target_col == TARGET_COL else f"_{target_col}"
    table = pd.read_csv(SPLITS / f"dl_inner_val{suffix}.csv")
    selected = table.loc[table.outer_fold == outer_fold]
    return (selected.loc[selected.inner_role == "train", "image_id"].to_numpy(),
            selected.loc[selected.inner_role == "val", "image_id"].to_numpy())
