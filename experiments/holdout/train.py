"""Resumable network training on the fixed Experiment H split."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from dl.common import (CACHE, CLASSES, H, W, IMAGENET_MEAN, IMAGENET_STD, RUNS,
                       TARGET_COL, atomic_to_csv, atomic_write_json, atomic_write_text,
                       git_commit, sha256_file)
from dl.models import FineTuneNet, StockCNN
from dl.run import t2_configs, t3_configs, t4_configs
from dl.train import (CHANNELS_LAST, MAX_MICRO_BATCH, EpochSampler, config_id, rng_state,
                      restore_rng, load_checkpoint, save_weights, phase_for, optimizer_for,
                      make_loader, run_epoch, predict)
from holdout.common import (SEED, RESULTS_H, split_hash, labelled_table, train_table,
                            test_table, log_experiment, read_json)
from evaluate import metrics

CACHE_PATHS = (CACHE / "images_224x400.npy", CACHE / "images_224x400_holdout_aug.npy")
MANIFESTS = (CACHE / "images_224x400.manifest.json",
             CACHE / "images_224x400_holdout_aug.manifest.json")
VERIFIED_CACHES = {}


class HoldoutDataset(Dataset):
    def __init__(self, sources, rows, labels):
        self.sources = np.asarray(sources, dtype=np.int64)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.caches = [None, None]

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["caches"] = [None, None]
        return state

    def __getitem__(self, index):
        source = self.sources[index]
        if self.caches[source] is None:
            self.caches[source] = np.load(CACHE_PATHS[source], mmap_mode="r")
        image = torch.from_numpy(self.caches[source][self.rows[index]].copy()).permute(2, 0, 1)
        return image, int(self.labels[index])


def holdout_configs(model, data_arm, backbone=None) -> list[dict]:
    if data_arm not in ("none", "aug"):
        raise ValueError(f"unknown data arm: {data_arm}")
    if model == "t2":
        configs = t2_configs(TARGET_COL)
    elif model == "t3":
        configs = t3_configs(TARGET_COL)
    elif model == "t4":
        configs = t4_configs(backbone, TARGET_COL)
    else:
        raise ValueError(f"unknown model: {model}")
    configs = deepcopy(configs)
    for cfg in configs:
        cfg.update(seed=SEED, augmentation=None, data_arm=data_arm, split_sha256=split_hash(),
                   image_cache_hash=read_json(MANIFESTS[0])["content_hash"],
                   copy_cache_hash=read_json(MANIFESTS[1])["content_hash"] if data_arm == "aug" else None)
    return configs


def unit_dir(cfg):
    root = RUNS / ("holdout_check" if cfg.get("check") else "holdout")
    return root / cfg["arm"] / cfg["backbone"] / config_id(cfg)


def model_name(cfg):
    return {"t2": ("D", "t2_stock"), "t3": ("H", "t3_stock"),
            "t4": ("TL", f"t4_{cfg['backbone']}")}[cfg["arm"]]


def log_unit(cfg, notes="", **values):
    if not cfg.get("check"):
        log_experiment(*model_name(cfg), cfg["data_arm"], config_id=config_id(cfg),
                       notes=notes, **values)


def verify_caches(cfg):
    for source in range(2 if cfg["data_arm"] == "aug" else 1):
        expected = cfg["image_cache_hash" if source == 0 else "copy_cache_hash"]
        path = CACHE_PATHS[source]
        if read_json(MANIFESTS[source])["content_hash"] != expected:
            raise ValueError(f"cache manifest changed: {path}")
        if VERIFIED_CACHES.get(path) != expected:
            print(f"verifying {path}", flush=True)
            if sha256_file(path) != expected:
                raise ValueError(f"cache content hash mismatch: {path}")
            cache = np.load(path, mmap_mode="r")
            expected_rows = 6955 if source == 0 else 754
            if cache.dtype != np.uint8 or cache.shape != (expected_rows, H, W, 3):
                raise ValueError(f"invalid cache shape or dtype: {path}")
            del cache
            VERIFIED_CACHES[path] = expected


def train_unit(cfg, runtime):
    directory = unit_dir(cfg)
    if (directory / "done.json").exists():
        print(f"skip {directory}", flush=True)
        return read_json(directory / "done.json")
    try:
        return _train_unit(cfg, runtime, directory)
    except Exception as error:
        log_unit(cfg, f"failed: {type(error).__name__}: {error}")
        raise


def _train_unit(cfg, runtime, directory):
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json(directory / "config.json", {**cfg, "config_id": config_id(cfg)})
    if cfg["split_sha256"] != split_hash():
        raise ValueError("split hash changed")
    verify_caches(cfg)
    training = train_table(cfg["data_arm"])
    validation = labelled_table("val")
    testing = test_table()
    if cfg.get("subset"):
        stride = max(1, round(len(training) / cfg["subset"]))
        training = training.iloc[::stride]
        validation = validation.iloc[:100]
    original_rows = pd.read_csv(CACHE / "images_index.csv").set_index("image_id")["row"]
    copy_rows = (pd.read_csv(CACHE / "images_224x400_holdout_aug.index.csv").set_index("aug_id")["row"]
                 if cfg["data_arm"] == "aug" else None)
    datasets = []
    for table, is_train, is_test in ((training, True, False), (validation, False, False),
                                     (testing, False, True)):
        sources = (table["copy"].ge(0).to_numpy(dtype=np.int64) if is_train else
                   np.zeros(len(table), dtype=np.int64))
        rows = np.empty(len(table), dtype=np.int64)
        originals = sources == 0
        rows[originals] = original_rows.loc[table.loc[originals, "image_id"]].to_numpy()
        if (~originals).any():
            rows[~originals] = copy_rows.loc[table.loc[~originals, "sample_id"]].to_numpy()
        labels = (np.zeros(len(table), dtype=np.int64) if is_test else
                  pd.Categorical(table.target, categories=CLASSES).codes)
        if (labels < 0).any():
            raise ValueError("unknown target label")
        datasets.append(HoldoutDataset(sources, rows, labels))
    steps = len(datasets[0]) // cfg["batch_size"]
    if steps == 0:
        raise ValueError("inner training split is smaller than one effective batch")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    model = (FineTuneNet(cfg["backbone"]) if cfg["arm"] == "t4" else
             StockCNN(cfg["width_mult"], cfg["dropout"]))
    model = model.cuda()
    if cfg["backbone"] in CHANNELS_LAST:
        # A channels_last model makes conv outputs channels_last even for NCHW input.
        model = model.to(memory_format=torch.channels_last)
    counts = np.bincount(datasets[0].labels, minlength=3)
    if (counts == 0).any():
        raise ValueError("inner training split must contain all three classes")
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(len(datasets[0]) / (3 * counts),
                                                        dtype=torch.float32, device="cuda"))
    mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    initial_rng = rng_state()
    checkpoint = load_checkpoint(directory)
    micro = min(cfg["batch_size"], MAX_MICRO_BATCH, runtime.get("micro_batch", MAX_MICRO_BATCH))
    batch = {"micro_batch": micro, "accum": cfg["batch_size"] // micro}
    if checkpoint:
        batch.update({key: checkpoint[key] for key in batch})
    if (directory / "batch.json").exists():
        batch.update(json.loads((directory / "batch.json").read_text(encoding="utf-8")))
    workers = runtime.get("num_workers", 4)
    sampler = EpochSampler(len(datasets[0]), seed)
    train_loader = val_loader = None
    max_epoch = cfg["max_epochs"] + (cfg["phase1_epochs"] if cfg["arm"] == "t4" else 0)
    while True:
        epoch = checkpoint["epoch"] + 1 if checkpoint else 1
        best_score = checkpoint["best_score"] if checkpoint else -1.0
        best_epoch = checkpoint["best_epoch"] if checkpoint else 0
        bad_epochs = checkpoint["bad_epochs"] if checkpoint else 0
        minutes = checkpoint["minutes"] if checkpoint else 0.0
        best_model = checkpoint["best_model"] if checkpoint else None
        model.load_state_dict(checkpoint["model"] if checkpoint else initial)
        phase = phase_for(cfg, min(epoch, max_epoch))
        optimizer, scheduler, scaler = optimizer_for(model, cfg, phase, steps)
        if checkpoint and checkpoint["phase"] == phase:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"] if checkpoint else initial_rng)
        log_path = directory / "log.csv"
        log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
        if not log.empty:
            log = log.loc[log.epoch < epoch].copy()
        if checkpoint and (log.empty or checkpoint["epoch"] not in log.epoch.values):
            # The process can die between saving the checkpoint and writing its log row.
            log = pd.concat([log, pd.DataFrame([checkpoint["log_row"]])], ignore_index=True)
        if not log.empty:
            atomic_to_csv(log, log_path)
        if checkpoint:
            save_weights(directory / "best.pt", best_model)
            print(f"resuming {directory} at epoch {epoch}", flush=True)
        train_loader = make_loader(datasets[0], batch["micro_batch"], workers, sampler)
        val_loader = make_loader(datasets[1], batch["micro_batch"], workers)
        oom_message = None
        try:
            while epoch <= max_epoch and bad_epochs < cfg["patience"]:
                next_phase = phase_for(cfg, epoch)
                if phase != next_phase:
                    phase = next_phase
                    optimizer, scheduler, scaler = optimizer_for(model, cfg, phase, steps)
                sampler.set_epoch(epoch)
                started = time.monotonic()
                lr = optimizer.param_groups[0]["lr"]
                train_loss, val_loss, scores = run_epoch(
                    model, train_loader, val_loader, criterion, optimizer, scheduler, scaler,
                    batch["accum"], steps, cfg["arm"] == "t4" and phase == 1, mean, std)
                seconds = time.monotonic() - started
                minutes += seconds / 60
                improved = scores["macro_f1"] > best_score
                if improved:
                    best_score, best_epoch = scores["macro_f1"], epoch
                    best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    save_weights(directory / "best.pt", best_model)
                if cfg["arm"] != "t4" or phase == 2:
                    bad_epochs = 0 if improved else bad_epochs + 1
                row = {"epoch": epoch, "phase": phase, "lr": lr, "train_loss": train_loss,
                       "val_loss": val_loss, "val_macro_f1": scores["macro_f1"],
                       "val_accuracy": scores["accuracy"], "seconds": seconds, **batch}
                # Keep the best snapshot consistent even when falling back one checkpoint.
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "epoch": epoch, "phase": phase, "best_score": best_score,
                         "best_epoch": best_epoch, "bad_epochs": bad_epochs, **batch,
                         "minutes": minutes, "rng": rng_state(), "best_model": best_model,
                         "log_row": row}
                torch.save(state, directory / "last.pt.tmp")
                if (directory / "last.pt").exists():
                    os.replace(directory / "last.pt", directory / "last_prev.pt")
                os.replace(directory / "last.pt.tmp", directory / "last.pt")
                del state
                log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
                atomic_to_csv(log, log_path)
                atomic_write_json(directory / "progress.json", {
                    "epoch": epoch, "best_epoch": best_epoch, "best_score": best_score,
                    "minutes": minutes, "max_epoch_total": max_epoch})
                print(f"{directory} epoch {epoch} phase {phase} train {train_loss:.4f} "
                      f"val_f1 {scores['macro_f1']} best {best_score:.4f} {seconds:.1f}s", flush=True)
                if os.environ.get("HOLDOUT_STOP_AFTER_EPOCH") == str(epoch):
                    os._exit(3)
                epoch += 1
        except torch.cuda.OutOfMemoryError as error:
            oom_message = str(error)
        if oom_message is None:
            break
        old = batch["micro_batch"]
        if old // 2 < 4:
            raise torch.cuda.OutOfMemoryError(f"micro-batch below 4: {oom_message}")
        batch = {"micro_batch": old // 2, "accum": batch["accum"] * 2}
        atomic_write_json(directory / "batch.json", batch)
        log_unit(cfg, f"oom: micro_batch {old} -> {batch['micro_batch']}")
        del optimizer, scheduler, scaler, train_loader, val_loader
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        checkpoint = load_checkpoint(directory)
    del optimizer, scheduler, scaler, train_loader, val_loader
    model.load_state_dict(torch.load(directory / "best.pt", map_location="cpu", weights_only=True))
    val_scores = None
    for table, dataset, name in ((validation, datasets[1], "val"), (testing, datasets[2], "test")):
        loader = make_loader(dataset, batch["micro_batch"], workers)
        _, probabilities, labels = predict(model, loader, mean, std)
        pred = np.asarray(CLASSES)[probabilities.argmax(1)]
        predictions = pd.DataFrame({"image_id": table.image_id.to_numpy(), "pred": pred})
        if name == "val":
            true = np.asarray(CLASSES)[labels]
            predictions.insert(1, "true", true)
            val_scores = metrics(true, pred)
        else:
            assert np.array_equal(predictions.image_id, test_table().image_id), "test ids differ"
        predictions[[f"p_{c}" for c in CLASSES]] = probabilities
        atomic_to_csv(predictions, directory / f"{name}_preds.csv")
    print(f"best validation macro F1 {best_score}; predicted validation macro F1 {val_scores['macro_f1']}",
          flush=True)
    done = {"config_id": config_id(cfg), "cfg": cfg, "best_epoch": best_epoch,
            "best_val_macro_f1": best_score, "val": val_scores, "epochs_run": epoch - 1,
            **batch, "minutes": minutes, "finished": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit()}
    atomic_write_json(directory / "done.json", done)
    for name in ("last.pt", "last_prev.pt", "best.pt"):
        (directory / name).unlink(missing_ok=True)
    if not cfg.get("check"):
        destination = RESULTS_H / "dl_units" / cfg["arm"] / cfg["backbone"] / config_id(cfg)
        for name in ("config.json", "log.csv", "val_preds.csv", "test_preds.csv", "done.json"):
            atomic_write_text(destination / name, (directory / name).read_text(encoding="utf-8"))
        notes = ""
        if cfg["arm"] == "t3":
            notes = f"config_index={cfg['config_index']}"
        elif cfg["arm"] == "t4":
            notes = f"lr={cfg['lr']}"
        log_unit(cfg, notes, epochs=done["epochs_run"], best_epoch=best_epoch,
                 val_macro_f1=best_score, minutes=minutes)
    return done


if __name__ == "__main__":
    raise SystemExit("Use python -m holdout.run or python -m holdout.check_resume")
