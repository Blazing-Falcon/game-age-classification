"""Shared constants, grids, run names and logging for Experiment L."""
from datetime import datetime, timezone

import pandas as pd

from dl.common import CACHE, CLASSES, ROOT, RUNS, sha256_file
from holdout.common import ARMS, EXPERIMENT_COLUMNS as H_COLUMNS, RESULTS_H, SEED, read_json, split_hash

SPLIT_SHA256 = "41c95f89bb575937d538858d78c7e118aa1ab3ed95b8aea245ac0cfae0b11a29"
PARITY_SEED = 20261202
RESULTS_L = ROOT / "results" / "lora"
RUNS_L = RUNS / "lora"
WARM_DIR = RUNS_L / "warmstart"
FIG_L = ROOT / "reports" / "figures_lora"
# Training order of Steps 3 and 4.
BACKBONES = ("mobilenet_v3_large", "resnet50", "vgg16", "pe_core_b16")
CNNS = BACKBONES[:3]
DIMS = {"mobilenet_v3_large": 960, "resnet50": 2048, "vgg16": 512, "pe_core_b16": 1024}
H_FROZEN = {"mobilenet_v3_large": "t1_mobilenet_v3_large", "resnet50": "t1_resnet50",
            "vgg16": "t1_vgg16", "pe_core_b16": "t5_pe_core_b16"}
H_FULL = {name: f"t4_{name}" for name in CNNS}
GRIDS = {"pe_core_b16": {"r": [8, 16], "lr": [1e-4, 3e-4], "max_epochs": 8, "patience": 3}}
GRIDS.update({name: {"r": [16], "lr": [3e-4, 1e-3], "max_epochs": 25, "patience": 5} for name in CNNS})
EXPERIMENT_COLUMNS = H_COLUMNS + ["r", "lr", "trainable_params", "peak_vram_gb"]
CNN_CACHES = (CACHE / "images_224x400.npy", CACHE / "images_224x400_holdout_aug.npy")
PE_CACHES = (CACHE / "images_pe224.npy", CACHE / "images_pe224_holdout_aug.npy")
PE_MEAN = PE_STD = (0.5, 0.5, 0.5)


def caches(backbone):
    return PE_CACHES if backbone == "pe_core_b16" else CNN_CACHES


def cache_hashes(backbone):
    return [read_json(path.with_suffix(".manifest.json"))["content_hash"] for path in caches(backbone)]


def run_name(backbone, arm):
    return f"L__lora_{backbone}__{arm}"


def h_run(model, arm):
    return f"TL__{model}__{arm}"


def warm_files(backbone, arm):
    """The head parameters stay in runs/ (ignored); the json with the refit check is a result."""
    return WARM_DIR / f"{backbone}__{arm}.npz", RESULTS_L / "warmstart" / f"{backbone}__{arm}.json"


def target_modules(backbone):
    """Explicit module paths, from the root of lora.models.LoraNet, that receive LoRA."""
    from torch import nn

    from lora.models import feature_net

    net = feature_net(backbone, pretrained=False)
    if backbone == "pe_core_b16":
        blocks = [n for n, m in net.named_modules() if type(m).__name__ == "EvaBlock"]
        assert len(blocks) == 12, f"expected 12 transformer blocks, found {len(blocks)}"
        names = [f"{block}.attn.qkv" for block in blocks]
        modules = dict(net.named_modules())
        assert all(isinstance(modules[n], nn.Linear) and modules[n].out_features == 3 * modules[n].in_features
                   for n in names), "attention input projection is not a fused qkv Linear"
    else:
        names = [n for n, m in net.named_modules() if isinstance(m, nn.Conv2d) and m.groups == 1]
    return [f"backbone.{n}" for n in names]


def configs(backbone, arm, warm_sha256=None):
    """Every training of one (backbone, arm) in tie-break order: r ascending, then learning rate ascending."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    grid = GRIDS[backbone]
    if warm_sha256 is None:
        warm_sha256 = read_json(warm_files(backbone, arm)[1])["head_sha256"]
    targets = target_modules(backbone)
    hashes = cache_hashes(backbone)
    return [{"experiment": "L", "backbone": backbone, "data_arm": arm, "r": r, "alpha": 2 * r,
             "lora_dropout": 0.1, "lr": lr, "weight_decay": 1e-4, "batch_size": 32,
             "max_epochs": grid["max_epochs"], "patience": grid["patience"], "seed": SEED,
             "target_modules": targets, "split_sha256": SPLIT_SHA256, "image_cache_hash": hashes[0],
             "copy_cache_hash": hashes[1] if arm == "aug" else None, "warm_head_sha256": warm_sha256}
            for r in grid["r"] for lr in grid["lr"]]


def check_split():
    if split_hash() != SPLIT_SHA256:
        raise ValueError("splits/holdout_split.csv changed")


def log_experiment(backbone, arm, notes="", **values):
    path = RESULTS_L / "experiments.csv"
    row = dict.fromkeys(EXPERIMENT_COLUMNS, "")
    row.update(timestamp=datetime.now(timezone.utc).isoformat(), family="L", model=f"lora_{backbone}",
               arm=arm, notes=notes)
    unknown = set(values) - set(EXPERIMENT_COLUMNS)
    if unknown:
        raise KeyError(f"unknown experiment columns: {sorted(unknown)}")
    row.update(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=EXPERIMENT_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)
