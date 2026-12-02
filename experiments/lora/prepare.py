"""PE-Core uint8 input caches and their parity with the E5 and H embeddings."""
import argparse
import os

import numpy as np
import pandas as pd

from dl import common as dc
from dl import embed as de
from holdout import augment
from holdout.common import AUG_INDEX, labelled_table, read_json
from lora.common import PARITY_SEED, PE_MEAN, PE_MODELS, PE_STD, RESULTS_L, pe_caches

N_PARITY = 20
TENSOR_STEPS = ("ToTensor", "MaybeToTensor")


def pil_steps(backbone):
    """The open_clip preprocess of E5 up to, not including, the tensor conversion."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import open_clip

    _, _, preprocess = open_clip.create_model_and_transforms(PE_MODELS[backbone][0], pretrained="meta")
    steps = list(preprocess.transforms)
    cut = next(i for i, s in enumerate(steps) if type(s).__name__ in TENSOR_STEPS)
    rest = steps[cut:]
    assert [type(s).__name__ for s in rest] in (["ToTensor", "Normalize"], ["MaybeToTensor", "Normalize"])
    assert tuple(rest[1].mean) == PE_MEAN and tuple(rest[1].std) == PE_STD, "PE-Core normalization changed"
    return steps[:cut]


def sources():
    index = pd.read_csv(dc.CACHE / "images_index.csv")
    assert np.array_equal(index.row, np.arange(de.N_ROWS))
    files = pd.read_csv(dc.ROOT / "dataset_v3" / "images_v3.csv", usecols=["image_id", "file"]).set_index("image_id")
    originals = files.loc[index.image_id, "file"].tolist()
    copies = pd.read_csv(AUG_INDEX)
    copy_rows = pd.read_csv(augment.IMAGE_INDEX)
    assert np.array_equal(copies.aug_id.astype(str), copy_rows.aug_id.astype(str)), "copy order differs from H"
    return originals, copies.file.tolist()


def specs(backbone, steps):
    originals, copies = sources()
    params = {"model": PE_MODELS[backbone][0], "steps": [repr(s) for s in steps], "dtype": "uint8",
              "weights_sha256": de.embedding_spec(backbone)[1]["weights_sha256"]}
    return ((originals, {"n_rows": len(originals), "file_list_sha256": dc.sha256_text("\n".join(originals))}, params),
            (copies, {"n_rows": len(copies), "copies_hash": augment.copies_hash()}, params))


def current(path, inputs, params):
    manifest = path.with_suffix(".manifest.json")
    if not dc.manifest_check(manifest, inputs, params)[0] or not path.exists():
        return False
    return dc.sha256_file(path) == read_json(manifest)["content_hash"]


def build(backbone):
    from PIL import Image
    from torchvision.transforms import Compose

    steps = pil_steps(backbone)
    transform = Compose(steps)
    side = PE_MODELS[backbone][1]
    for path, (files, inputs, params) in zip(pe_caches(backbone), specs(backbone, steps)):
        if current(path, inputs, params):
            print(f"{path.name}: up to date, skipping", flush=True)
            continue
        temporary = path.with_name(path.name + ".tmp")
        images = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(len(files), side, side, 3))
        for row, file in enumerate(files):
            with Image.open(dc.ROOT / file) as image:
                array = np.asarray(transform(image.convert("RGB")))
            assert array.shape == (side, side, 3) and array.dtype == np.uint8, f"unexpected preprocess output: {file}"
            images[row] = array
        images.flush()
        del images
        os.replace(temporary, path)
        dc.write_manifest(path.with_suffix(".manifest.json"), inputs, params, dc.sha256_file(path))
        print(f"{path.name}: {(len(files), side, side, 3)}", flush=True)


def parity(backbone):
    """Cosine similarity of cache-path embeddings against the stored embeddings, 20 originals and 20 copies."""
    import torch
    from torch.nn import functional as F

    from lora.models import feature_net

    steps = pil_steps(backbone)
    paths = pe_caches(backbone)
    for path, (_, inputs, params) in zip(paths, specs(backbone, steps)):
        assert current(path, inputs, params), f"{path.name} is missing or stale"
    rng = np.random.default_rng(PARITY_SEED)
    index = pd.read_csv(dc.CACHE / "images_index.csv").set_index("image_id")["row"]
    train_ids = labelled_table("train").image_id.to_numpy()
    original_rows = index.loc[rng.choice(train_ids, N_PARITY, replace=False)].to_numpy()
    copy_rows = np.sort(rng.choice(augment.N_COPIES, N_PARITY, replace=False))
    model = feature_net(backbone).float().eval().cuda()
    mean = torch.tensor(PE_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(PE_STD, device="cuda").view(1, 3, 1, 1)
    result = {}
    for name, path, embedding, rows in (
            ("originals", paths[0], f"emb_{backbone}.npy", original_rows),
            ("copies", paths[1], f"emb_{backbone}_holdout_aug.npy", copy_rows)):
        images = torch.from_numpy(np.load(path, mmap_mode="r")[rows].copy()).permute(0, 3, 1, 2)
        with torch.no_grad():
            # Contiguous NCHW: a permuted input makes cuDNN pick a TF32 patch-embedding kernel.
            x = images.contiguous().cuda().float().div_(255).sub_(mean).div_(std)
            values = F.normalize(model(x).float(), dim=-1).cpu().numpy()
        expected = np.load(dc.CACHE / embedding, mmap_mode="r")[rows]
        cosine = (values * expected).sum(1) / np.linalg.norm(values, axis=1) / np.linalg.norm(expected, axis=1)
        result[name] = {"rows": rows.tolist(), "min_cosine": float(cosine.min()), "mean_cosine": float(cosine.mean()),
                        "max_abs_difference": float(np.abs(values - expected).max())}
        print(f"parity {name}: min cosine {cosine.min():.8f}, max abs diff {result[name]['max_abs_difference']:.3g}",
              flush=True)
    name = "pe_cache_parity.json" if backbone == "pe_core_b16" else f"pe_cache_parity_{backbone}.json"
    dc.atomic_write_json(RESULTS_L / name, {"seed": PARITY_SEED, "backbone": backbone, **result})
    assert all(r["min_cosine"] >= 0.9999 for r in result.values()), "PE-Core cache parity failed"
    print("parity: ok", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("cache", "parity"))
    parser.add_argument("--backbone", default="pe_core_b16", choices=list(PE_MODELS))
    args = parser.parse_args()
    build(args.backbone) if args.stage == "cache" else parity(args.backbone)


if __name__ == "__main__":
    main()
