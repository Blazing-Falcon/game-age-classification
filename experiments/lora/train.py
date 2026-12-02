"""Resumable LoRA training on the fixed Experiment H split, with blind test prediction."""
from datetime import datetime, timezone
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from dl.common import (CACHE, CLASSES, IMAGENET_MEAN, IMAGENET_STD, atomic_to_csv, atomic_write_json,
                       atomic_write_text, git_commit, sha256_file)
from dl.train import (CHANNELS_LAST, MAX_MICRO_BATCH, EpochSampler, config_id, load_checkpoint, make_loader,
                      predict, restore_rng, rng_state, save_weights)
from evaluate import metrics
from holdout.common import RUN_RESULTS, labelled_table, read_json, test_table, train_table
from lora import models
from lora.common import (PE_MEAN, PE_MODELS, PE_STD, RESULTS_L, RUNS_L, caches, check_split, h_run, H_FROZEN,
                         log_experiment, warm_files)

VERIFIED = {}
# The Windows driver spills GPU memory to system RAM past about 6.5 GB instead of raising out-of-memory.
VRAM_LIMIT_GB = 6.0


class LoraDataset(Dataset):
    """uint8 HWC cache rows; source 0 is the original cache, source 1 the saved-copy cache."""

    def __init__(self, paths, sources, rows, labels):
        self.paths = tuple(str(p) for p in paths)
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
            self.caches[source] = np.load(self.paths[source], mmap_mode="r")
        image = torch.from_numpy(self.caches[source][self.rows[index]].copy()).permute(2, 0, 1)
        return image, int(self.labels[index])


def verify_caches(cfg):
    paths = caches(cfg["backbone"])
    for source, key in enumerate(("image_cache_hash", "copy_cache_hash")):
        expected = cfg[key]
        if expected is None:
            continue
        path = paths[source]
        if read_json(path.with_suffix(".manifest.json"))["content_hash"] != expected:
            raise ValueError(f"cache manifest changed: {path}")
        if VERIFIED.get(path) != expected:
            print(f"verifying {path}", flush=True)
            if sha256_file(path) != expected:
                raise ValueError(f"cache content hash mismatch: {path}")
            VERIFIED[path] = expected


def datasets(cfg):
    """Train (arm as configured), validation and test datasets; test labels are zeros, never targets."""
    check_split()
    verify_caches(cfg)
    training, validation, testing = train_table(cfg["data_arm"]), labelled_table("val"), test_table()
    assert len(training) == (4768 if cfg["data_arm"] == "none" else 5522)
    assert len(validation) == 795 and len(testing) == 1392 and "target" not in testing
    original_rows = pd.read_csv(CACHE / "images_index.csv").set_index("image_id")["row"]
    copy_rows = pd.read_csv(CACHE / "images_224x400_holdout_aug.index.csv").set_index("aug_id")["row"]
    result = []
    for table, is_train, is_test in ((training, True, False), (validation, False, False), (testing, False, True)):
        sources = table["copy"].ge(0).to_numpy(dtype=np.int64) if is_train else np.zeros(len(table), dtype=np.int64)
        rows = np.empty(len(table), dtype=np.int64)
        originals = sources == 0
        rows[originals] = original_rows.loc[table.loc[originals, "image_id"]].to_numpy()
        if (~originals).any():
            rows[~originals] = copy_rows.loc[table.loc[~originals, "sample_id"]].to_numpy()
        labels = (np.zeros(len(table), dtype=np.int64) if is_test else
                  pd.Categorical(table.target, categories=CLASSES).codes)
        if (labels < 0).any():
            raise ValueError("unknown target label")
        result.append(LoraDataset(caches(cfg["backbone"]), sources, rows, labels))
    return (training, validation, testing), result


def normalization(backbone):
    mean, std = (PE_MEAN, PE_STD) if backbone in PE_MODELS else (IMAGENET_MEAN, IMAGENET_STD)
    return (torch.tensor(mean, device="cuda").view(1, 3, 1, 1), torch.tensor(std, device="cuda").view(1, 3, 1, 1))


def build_model(cfg):
    """Warm-started head plus LoRA (B = 0); the seed fixes the LoRA A initialization."""
    head_path, _ = warm_files(cfg["backbone"], cfg["data_arm"])
    head = models.load_head(head_path)
    if models.head_hash(head) != cfg["warm_head_sha256"]:
        raise ValueError("warm-start head differs from the configured hash")
    torch.manual_seed(cfg["seed"])
    model = models.add_lora(models.LoraNet(cfg["backbone"], head), cfg).cuda()
    if cfg["backbone"] in CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last)
    return model


def h_val_f1(cfg):
    return read_json(RUN_RESULTS / f"{h_run(H_FROZEN[cfg['backbone']], cfg['data_arm'])}.json")["val_macro_f1"]


def scheduler_for(optimizer, steps, max_epochs):
    """Linear warm-up over the first epoch, then cosine decay to zero at the epoch cap."""
    total = max_epochs * steps

    def multiplier(step):
        if step < steps:
            return (step + 1) / steps
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - steps) / max(1, total - steps))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def optimizer_for(model, cfg, steps):
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    return optimizer, scheduler_for(optimizer, steps, cfg["max_epochs"]), torch.amp.GradScaler("cuda")


def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, accum, steps, mean, std, max_steps=None):
    models.train_mode(model)
    optimizer.zero_grad(set_to_none=True)
    loss_sum, count, done = 0.0, 0, 0
    for batch, (images, labels) in enumerate(loader):
        if batch >= steps * accum or (max_steps is not None and done >= max_steps):
            break
        images = images.cuda(non_blocking=True).to(dtype=torch.float32).div_(255).sub_(mean).div_(std)
        labels = labels.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = criterion(model(images), labels)
        scaler.scale(loss / accum).backward()
        loss_sum += loss.item() * len(labels)
        count += len(labels)
        if (batch + 1) % accum == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            done += 1
    return loss_sum / count


def evaluate(model, loader, mean, std, criterion=None):
    loss, probabilities, labels = predict(model, loader, mean, std, criterion)
    scores = metrics(np.asarray(CLASSES)[labels], np.asarray(CLASSES)[probabilities.argmax(1)])
    return loss, probabilities, scores


def unit_dir(cfg):
    return RUNS_L / ("check" if cfg.get("check") else cfg["backbone"]) / config_id(cfg)


def log_unit(cfg, notes="", **values):
    if not cfg.get("check"):
        log_experiment(cfg["backbone"], cfg["data_arm"], notes=notes, config_id=config_id(cfg), r=cfg["r"],
                       lr=cfg["lr"], **values)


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
    (training, validation, testing), (train_set, val_set, test_set) = datasets(cfg)
    if cfg.get("subset"):
        train_set.rows, train_set.sources, train_set.labels = (a[::len(a) // cfg["subset"]][:cfg["subset"]]
                                                               for a in (train_set.rows, train_set.sources,
                                                                         train_set.labels))
    steps = len(train_set) // cfg["batch_size"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    model = build_model(cfg)
    counts = models.parameter_counts(model)
    weights = len(train_set) / (3 * np.bincount(train_set.labels, minlength=3))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device="cuda"))
    mean, std = normalization(cfg["backbone"])
    initial = models.trainable_state(model)
    initial_rng = rng_state()
    checkpoint = load_checkpoint(directory)
    micro = min(cfg["batch_size"], MAX_MICRO_BATCH, runtime.get("micro_batch", MAX_MICRO_BATCH))
    batch = {"micro_batch": micro, "accum": cfg["batch_size"] // micro}
    if checkpoint:
        batch.update({key: checkpoint[key] for key in batch})
    if (directory / "batch.json").exists():
        batch.update(read_json(directory / "batch.json"))
    workers = runtime.get("num_workers", 4)
    sampler = EpochSampler(len(train_set), seed)
    log_path = directory / "log.csv"
    while True:
        models.load_trainable(model, checkpoint["model"] if checkpoint else initial)
        optimizer, scheduler, scaler = optimizer_for(model, cfg, steps)
        if checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"] if checkpoint else initial_rng)
        train_loader = make_loader(train_set, batch["micro_batch"], workers, sampler)
        val_loader = make_loader(val_set, batch["micro_batch"], workers)
        log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
        if checkpoint:
            epoch, best_score, best_epoch = checkpoint["epoch"] + 1, checkpoint["best_score"], checkpoint["best_epoch"]
            bad_epochs, minutes, best_model = checkpoint["bad_epochs"], checkpoint["minutes"], checkpoint["best_model"]
            log = log.loc[log.epoch < epoch].copy() if not log.empty else log
            if log.empty or checkpoint["epoch"] not in log.epoch.values:
                # The process can die between saving the checkpoint and writing its log row.
                log = pd.concat([log, pd.DataFrame(checkpoint["log_row"])], ignore_index=True)
            print(f"resuming {directory} at epoch {epoch}", flush=True)
        else:
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            val_loss, _, scores = evaluate(model, val_loader, mean, std, criterion)
            seconds = time.monotonic() - started
            if not cfg.get("subset") and abs(scores["macro_f1"] - h_val_f1(cfg)) > 0.005:
                raise ValueError(f"epoch 0 validation macro F1 {scores['macro_f1']} is not within 0.005 of H")
            epoch, best_score, best_epoch, bad_epochs, minutes = 1, scores["macro_f1"], 0, 0, seconds / 60
            best_model = initial
            log = pd.DataFrame([{"epoch": 0, "lr": 0.0, "train_loss": "", "val_loss": val_loss,
                                 "val_macro_f1": scores["macro_f1"], "val_accuracy": scores["accuracy"],
                                 "seconds": seconds, "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
                                 **batch}])
        atomic_to_csv(log, log_path)
        save_weights(directory / "best.pt", best_model)
        oom_message = None
        try:
            while epoch <= cfg["max_epochs"] and bad_epochs < cfg["patience"]:
                sampler.set_epoch(epoch)
                torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
                lr = optimizer.param_groups[0]["lr"]
                train_loss = train_epoch(model, train_loader, criterion, optimizer, scheduler, scaler,
                                         batch["accum"], steps, mean, std)
                val_loss, _, scores = evaluate(model, val_loader, mean, std, criterion)
                seconds = time.monotonic() - started
                peak = torch.cuda.max_memory_allocated() / 1024 ** 3
                minutes += seconds / 60
                improved = scores["macro_f1"] > best_score
                if improved:
                    best_score, best_epoch = scores["macro_f1"], epoch
                    best_model = models.trainable_state(model)
                    save_weights(directory / "best.pt", best_model)
                bad_epochs = 0 if improved else bad_epochs + 1
                row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "val_loss": val_loss,
                       "val_macro_f1": scores["macro_f1"], "val_accuracy": scores["accuracy"],
                       "seconds": seconds, "peak_vram_gb": peak, **batch}
                state = {"model": models.trainable_state(model), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                         "phase": 1, "best_score": best_score, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                         **batch, "minutes": minutes, "rng": rng_state(), "best_model": best_model,
                         "log_row": [row]}
                torch.save(state, directory / "last.pt.tmp")
                if (directory / "last.pt").exists():
                    os.replace(directory / "last.pt", directory / "last_prev.pt")
                os.replace(directory / "last.pt.tmp", directory / "last.pt")
                del state
                log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
                atomic_to_csv(log, log_path)
                atomic_write_json(directory / "progress.json", {
                    "epoch": epoch, "best_epoch": best_epoch, "best_score": best_score, "minutes": minutes,
                    "max_epochs": cfg["max_epochs"], "peak_vram_gb": peak})
                print(f"{directory} epoch {epoch} train {train_loss:.4f} val_f1 {scores['macro_f1']:.4f} "
                      f"best {best_score:.4f} ({best_epoch}) {seconds:.1f}s {peak:.2f} GB", flush=True)
                if peak > VRAM_LIMIT_GB:
                    log_unit(cfg, f"warning: peak VRAM {peak:.2f} GB above {VRAM_LIMIT_GB} GB at epoch {epoch}")
                if os.environ.get("LORA_STOP_AFTER_EPOCH") == str(epoch):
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
    best_model = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    models.load_trainable(model, best_model)
    val_scores = None
    for table, dataset, name in ((validation, val_set, "val"), (testing, test_set, "test")):
        _, probabilities, labels = predict(model, make_loader(dataset, batch["micro_batch"], workers), mean, std)
        pred = np.asarray(CLASSES)[probabilities.argmax(1)]
        frame = pd.DataFrame({"image_id": table.image_id.to_numpy(), "pred": pred})
        if name == "val":
            true = np.asarray(CLASSES)[labels]
            frame.insert(1, "true", true)
            val_scores = metrics(true, pred)
        else:
            assert np.array_equal(frame.image_id, test_table().image_id), "test ids differ"
        frame[[f"p_{c}" for c in CLASSES]] = probabilities
        atomic_to_csv(frame, directory / f"{name}_preds.csv")
    print(f"best validation macro F1 {best_score:.6f}; predicted again {val_scores['macro_f1']:.6f}", flush=True)
    peak = float(pd.to_numeric(log.peak_vram_gb).max())
    done = {"config_id": config_id(cfg), "cfg": cfg, "best_epoch": int(best_epoch), "best_val_macro_f1": best_score,
            "val": val_scores, "epochs_run": int(epoch - 1), **batch, "minutes": minutes, "peak_vram_gb": peak,
            **counts, "finished": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit()}
    save_weights(directory / "best_adapter.pt", best_model)
    atomic_write_json(directory / "done.json", done)
    for name in ("last.pt", "last_prev.pt", "best.pt"):
        (directory / name).unlink(missing_ok=True)
    if not cfg.get("check"):
        destination = RESULTS_L / "units" / cfg["backbone"] / config_id(cfg)
        for name in ("config.json", "log.csv", "val_preds.csv", "test_preds.csv", "done.json"):
            atomic_write_text(destination / name, (directory / name).read_text(encoding="utf-8"))
        log_unit(cfg, "", epochs=done["epochs_run"], best_epoch=best_epoch, val_macro_f1=best_score,
                 minutes=minutes, trainable_params=counts["trainable_params"], peak_vram_gb=peak)
    return done


def time_steps(cfg, n_steps=30, warmup_steps=5, workers=4, micro=MAX_MICRO_BATCH):
    """Seconds per optimizer step of 32 images (after warm-up steps) and peak VRAM; nothing is saved."""
    _, (train_set, val_set, _) = datasets(cfg)
    torch.backends.cudnn.benchmark = True
    model = build_model(cfg)
    weights = len(train_set) / (3 * np.bincount(train_set.labels, minlength=3))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device="cuda"))
    mean, std = normalization(cfg["backbone"])
    steps = len(train_set) // cfg["batch_size"]
    optimizer, scheduler, scaler = optimizer_for(model, cfg, steps)
    accum = cfg["batch_size"] // micro
    loader = make_loader(train_set, micro, workers, EpochSampler(len(train_set), cfg["seed"]))
    train_epoch(model, loader, criterion, optimizer, scheduler, scaler, accum, steps, mean, std,
                max_steps=warmup_steps)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    train_epoch(model, loader, criterion, optimizer, scheduler, scaler, accum, steps, mean, std, max_steps=n_steps)
    torch.cuda.synchronize()
    step_seconds = (time.monotonic() - started) / n_steps
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    started = time.monotonic()
    evaluate(model, make_loader(val_set, micro, workers), mean, std)
    val_seconds = time.monotonic() - started
    counts = models.parameter_counts(model)
    del model, optimizer, loader
    torch.cuda.empty_cache()
    return {"backbone": cfg["backbone"], "r": cfg["r"], "micro_batch": micro, "step_seconds": step_seconds, "val_seconds": val_seconds,
            "peak_vram_gb": peak, "steps_per_epoch_none": 4768 // 32, "steps_per_epoch_aug": 5522 // 32, **counts}


if __name__ == "__main__":
    raise SystemExit("Use python -m lora.run")
