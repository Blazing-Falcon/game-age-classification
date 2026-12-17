"""Create a local random-weight bundle of either kind for timing, memory checks and tests."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from app.config import PROJECT_ROOT
from app.core.labels import AGE_GROUPS
from app.services.predict import MANIFEST_SCHEMA, sha256


def _embedding_head(directory: Path, **model_kwargs: Any) -> dict[str, Any]:
    import timm
    from safetensors.torch import save_file

    name = "vit_pe_core_base_patch16_224"
    create_kwargs = {"num_classes": 1024, "global_pool": "map"}
    model = timm.create_model(name, pretrained=False, **create_kwargs, **model_kwargs)
    save_file(model.float().state_dict(), directory / "visual.safetensors")
    rng = np.random.default_rng(0)
    dimensions = create_kwargs["num_classes"]
    np.savez(
        directory / "head.npz",
        classes=AGE_GROUPS,
        scaler_mean=rng.normal(scale=0.01, size=dimensions),
        scaler_scale=rng.uniform(0.02, 0.04, size=dimensions),
        coef=rng.normal(scale=0.01, size=(3, dimensions)),
        intercept=rng.normal(scale=0.1, size=3),
    )
    return {
        "kind": "embedding_head",
        "name": "PE-Core B-16",
        "timm_model": name,
        "create_kwargs": create_kwargs,
        "preprocess": {
            "image_size": 224,
            "resize_mode": "squash",
            "interpolation": "bilinear",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
    }


def _classifier(directory: Path) -> dict[str, Any]:
    from safetensors.torch import save_file
    from torch import nn
    from torchvision.models import resnet50

    net = nn.Module()
    net.base = nn.Sequential(*list(resnet50(weights=None).children())[:-2])
    net.head = nn.Sequential(
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(2048, 3)
    )
    save_file(net.float().state_dict(), directory / "weights.safetensors")
    return {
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
            "std": [0.229, 0.224, 0.225],
        },
    }


def make_dev_bundle(directory: Path, kind: str = "embedding_head", **model_kwargs: Any) -> None:
    """`model_kwargs` shrink the PE-Core trunk for tests."""
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise SystemExit(f"Bundle directory must be empty: {directory}")

    torch.manual_seed(0)
    data = (
        _classifier(directory)
        if kind == "classifier"
        else _embedding_head(directory, **model_kwargs)
    )
    (directory / "rule.json").write_text('{"family": "mean", "params": {}}', encoding="utf-8")
    data["files"] = {path.name: sha256(path) for path in sorted(directory.iterdir())}
    data["source_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()
    data["display"] = {}
    text = json.dumps(data, indent=2) + "\n"
    MANIFEST_SCHEMA.validate_json(text)
    (directory / "manifest.json").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--kind", choices=("embedding_head", "classifier"), default="embedding_head"
    )
    args = parser.parse_args()
    make_dev_bundle(args.directory, args.kind)


if __name__ == "__main__":
    main()
