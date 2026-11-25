"""Create a local random-weight PE-Core B-16 bundle for timing and memory checks."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from app.config import PROJECT_ROOT, PredictConfig
from app.core.labels import AGE_GROUPS
from app.services.predict import BundleManifest, CreateKwargs, Display, Preprocess, sha256


def make_dev_bundle(directory: Path) -> None:
    import timm
    import torch
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise SystemExit(f"Bundle directory must be empty: {directory}")

    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()
    torch.set_num_threads(PredictConfig().threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    timm_model = "vit_pe_core_base_patch16_224"
    create_kwargs = CreateKwargs(num_classes=1024, global_pool="map")
    model = timm.create_model(timm_model, pretrained=False, **create_kwargs.model_dump())
    weights = directory / "visual.safetensors"
    save_file(model.float().state_dict(), weights)
    dimensions = create_kwargs.num_classes
    head = directory / "head.npz"
    np.savez(
        head,
        classes=AGE_GROUPS,
        scaler_mean=np.zeros(dimensions),
        scaler_scale=np.ones(dimensions),
        coef=rng.standard_normal((3, dimensions)),
        intercept=rng.standard_normal(3),
    )
    manifest = BundleManifest(
        name="PE-Core B-16",
        timm_model=timm_model,
        create_kwargs=create_kwargs,
        preprocess=Preprocess(
            image_size=224,
            resize_mode="squash",
            interpolation="bilinear",
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
        files={"visual.safetensors": sha256(weights), "head.npz": sha256(head)},
        source_commit=source_commit,
        display=Display(),
    )
    (directory / "manifest.json").write_text(
        manifest.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    make_dev_bundle(args.directory)


if __name__ == "__main__":
    main()
