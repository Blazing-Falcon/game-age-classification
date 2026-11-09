"""One resumable inner-training and outer-validation run unit."""
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import v2

from dl.common import (CACHE, CLASSES, H, W, IMAGENET_MEAN, IMAGENET_STD,
                       RESULTS_DL, RUNS, SPLITS, atomic_to_csv, atomic_write_json, atomic_write_text,
                       git_commit, inner_split, load_cache, train_table)
from dl.models import FineTuneNet, StockCNN
from evaluate import metrics

AUGMENTATION = {"scale": [0.8, 1.0], "ratio": [0.9 * W / H, 1.1 * W / H],
                "flip": 0.5, "brightness": 0.1, "contrast": 0.1}
# channels_last makes BatchNorm models 7 to 9 times slower with this torch build on Windows;
# only VGG16 (no BatchNorm) gains from it.
CHANNELS_LAST = {"vgg16"}
# Larger batches reach their effective size by accumulation: past about 6.5 GB the Windows driver
# spills GPU memory to system RAM (10 times slower) instead of raising out-of-memory.
MAX_MICRO_BATCH = 32
EXPERIMENT_COLUMNS = ["timestamp", "arm", "backbone", "config_id", "fold", "epochs",
                      "best_epoch", "inner_val_macro_f1", "outer_macro_f1", "minutes",
                      "micro_batch", "accum", "notes"]


class CacheDataset(Dataset):
    def __init__(self, rows, labels, train, augmentation=None):
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.path = CACHE / "images_224x400.npy"
        self.cache = None
        aug = AUGMENTATION if augmentation is None else augmentation
        self.transform = v2.Compose([
            v2.RandomResizedCrop((H, W), scale=tuple(aug["scale"]),
                                 ratio=tuple(aug["ratio"]), antialias=True),
            v2.RandomHorizontalFlip(aug["flip"]),
            v2.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"]),
        ]) if train else None

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["cache"] = None
        return state

    def __getitem__(self, index):
        if self.cache is None:
            self.cache = np.load(self.path, mmap_mode="r")
        image = torch.from_numpy(self.cache[self.rows[index]].copy()).permute(2, 0, 1)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


class EpochSampler(Sampler):
    def __init__(self, n, seed):
        self.n, self.seed, self.epoch = n, seed, 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.n

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        return iter(torch.randperm(self.n, generator=generator).tolist())


def config_id(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def unit_dir(cfg, fold):
    if "final_epochs" in cfg:
        return RUNS / "final" / cfg["backbone"] / config_id(cfg) / str(fold)
    root = RUNS / "_timing" if cfg.get("timing") else RUNS
    return root / cfg["arm"] / cfg["backbone"] / config_id(cfg) / f"fold{fold}"


def rng_state():
    return {"random": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def load_checkpoint(directory):
    for name in ("last.pt", "last_prev.pt"):
        path = directory / name
        if path.exists():
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                required = {"model", "optimizer", "scheduler", "scaler", "epoch", "phase",
                            "best_score", "best_epoch", "bad_epochs", "rng", "best_model",
                            "micro_batch", "accum", "minutes", "log_row"}
                if not required <= checkpoint.keys():
                    raise ValueError("incomplete checkpoint")
                print(f"loaded {path}", flush=True)
                return checkpoint
            except Exception as error:
                print(f"cannot load {path}: {type(error).__name__}: {error}", flush=True)
    print(f"starting fresh {directory}: no usable checkpoint", flush=True)
    return None


def save_weights(path, state):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def append_experiment(cfg, fold, notes, **values):
    if cfg["arm"] == "selftest" or cfg.get("timing"):
        return
    path = RESULTS_DL / "experiments.csv"
    row = dict.fromkeys(EXPERIMENT_COLUMNS, "")
    row.update(timestamp=datetime.now(timezone.utc).isoformat(), arm=cfg["arm"],
               backbone=cfg["backbone"], config_id=config_id(cfg), fold=fold, notes=notes)
    if "final_epochs" in cfg:
        row["arm"] = "final"
    row.update(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Append instead of rewrite: several processes (GPU runs, the T1 head) may log at the same time.
    pd.DataFrame([row], columns=EXPERIMENT_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


def phase_for(cfg, epoch):
    return 1 if cfg["arm"] != "t4" or epoch <= cfg["phase1_epochs"] else 2


def optimizer_for(model, cfg, phase, steps):
    fine = cfg["arm"] == "t4"
    frozen = fine and phase == 1
    if fine:
        model.base.requires_grad_(not frozen)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["phase1_lr"] if frozen else cfg["lr"],
        weight_decay=1e-4 if fine else cfg["weight_decay"])
    warmup = 0 if fine else cfg["warmup_epochs"] * steps
    total = cfg["max_epochs"] * steps

    def multiplier(step):
        if frozen:
            return 1.0
        if warmup and step < warmup:
            return 0.01 + 0.99 * step / warmup
        fraction = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.5 * (1 + math.cos(math.pi * fraction))

    return (optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier),
            torch.amp.GradScaler("cuda"))


def make_loader(dataset, batch, workers, sampler=None):
    return DataLoader(dataset, batch_size=batch, sampler=sampler, num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=True,
                      drop_last=sampler is not None)


def normalize(images, mean, std):
    return images.cuda(non_blocking=True).to(dtype=torch.float32).div_(255).sub_(mean).div_(std)


def run_epoch(model, train_loader, val_loader, criterion, optimizer, scheduler,
              scaler, accum, steps, frozen, mean, std, timing=None):
    if timing is not None:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
    model.train()
    if frozen:
        model.base.eval()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    count = 0
    for batch, (images, labels) in enumerate(train_loader):
        if batch >= steps * accum:
            break
        images = normalize(images, mean, std)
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
    if timing is not None:
        torch.cuda.synchronize()
        timing["train_seconds"] = time.monotonic() - started
        started = time.monotonic()
    if val_loader is None:
        return loss_sum / count, "", {"macro_f1": "", "accuracy": ""}
    val_loss, probabilities, labels = predict(model, val_loader, mean, std, criterion)
    if timing is not None:
        torch.cuda.synchronize()
        timing["val_seconds"] = time.monotonic() - started
        timing["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1024 ** 3
    scores = metrics(np.asarray(CLASSES)[labels], np.asarray(CLASSES)[probabilities.argmax(1)])
    return loss_sum / count, val_loss, scores


@torch.no_grad()
def predict(model, loader, mean, std, criterion=None):
    model.eval()
    probabilities, targets = [], []
    loss_sum, denominator = 0.0, 0.0
    for images, labels in loader:
        images = normalize(images, mean, std)
        labels = labels.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(images)
            if criterion is not None:
                weight = criterion.weight[labels].sum().item()
                loss_sum += criterion(logits, labels).item() * weight
                denominator += weight
        probabilities.append(logits.float().softmax(1).cpu().numpy())
        targets.append(labels.cpu().numpy())
    return loss_sum / max(denominator, 1e-12), np.concatenate(probabilities), np.concatenate(targets)


def train_unit(cfg, fold, runtime):
    directory = unit_dir(cfg, fold)
    if (directory / "done.json").exists():
        print(f"skip {directory}", flush=True)
        return json.loads((directory / "done.json").read_text(encoding="utf-8"))
    try:
        return _train_unit(cfg, fold, runtime, directory)
    except Exception as error:
        append_experiment(cfg, fold, f"failed: {type(error).__name__}: {error}")
        raise


def _train_unit(cfg, fold, runtime, directory):
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json(directory / "config.json", {**cfg, "config_id": config_id(cfg)})
    final = "final_epochs" in cfg
    if final:
        table = pd.read_csv(SPLITS / "cv_folds.csv").set_index("image_id")
        train_ids = table.index[table.fold != 0].to_numpy() if fold == "dryrun" else table.index.to_numpy()
        val_ids = np.array([], dtype=train_ids.dtype)
        outer_ids = np.asarray(runtime["evaluation_ids"])
    else:
        train_ids, val_ids = inner_split(fold, cfg["target_col"])
        table = train_table(cfg["target_col"]).set_index("image_id")
        outer_ids = table.index[table.fold == fold].to_numpy()
    if cfg.get("subset"):
        n = int(0.8 * cfg["subset"])
        train_ids, val_ids = train_ids[:n], val_ids[:cfg["subset"] - n]
        outer_ids = outer_ids[:50]
    cache, index = load_cache()
    del cache
    cache_rows = index.set_index("image_id")["row"]
    datasets = []
    for ids, training in ((train_ids, True), (val_ids, False), (outer_ids, False)):
        labels = (np.zeros(len(ids), dtype=np.int64) if final and not training and
                  not runtime.get("evaluation_has_labels", False) else
                  pd.Categorical(table.loc[ids, "target"], categories=CLASSES).codes)
        if (labels < 0).any():
            raise ValueError("unknown target label")
        datasets.append(CacheDataset(cache_rows.loc[ids].to_numpy(), labels, training,
                                     cfg.get("augmentation", AUGMENTATION)))
    steps = len(datasets[0]) // cfg["batch_size"]
    if steps == 0:
        raise ValueError("inner training split is smaller than one effective batch")
    seed = cfg["seed"] if final else cfg["seed"] + fold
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
    if final:
        max_epoch = cfg["final_epochs"]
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
        val_loader = None if final else make_loader(datasets[1], batch["micro_batch"], workers)
        oom_message = None
        try:
            while epoch <= max_epoch and (final or bad_epochs < cfg["patience"]):
                next_phase = phase_for(cfg, epoch)
                if phase != next_phase:
                    phase = next_phase
                    optimizer, scheduler, scaler = optimizer_for(model, cfg, phase, steps)
                sampler.set_epoch(epoch)
                started = time.monotonic()
                lr = optimizer.param_groups[0]["lr"]
                timing = {} if cfg.get("timing") else None
                train_loss, val_loss, scores = run_epoch(
                    model, train_loader, val_loader, criterion, optimizer, scheduler, scaler,
                    batch["accum"], steps, cfg["arm"] == "t4" and phase == 1, mean, std,
                    timing=timing)
                seconds = time.monotonic() - started
                minutes += seconds / 60
                improved = final or scores["macro_f1"] > best_score
                if improved:
                    best_score, best_epoch = (0.0 if final else scores["macro_f1"]), epoch
                    best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    save_weights(directory / "best.pt", best_model)
                if cfg["arm"] != "t4" or phase == 2:
                    bad_epochs = 0 if improved else bad_epochs + 1
                row = {"epoch": epoch, "phase": phase, "lr": lr, "train_loss": train_loss,
                       "val_loss": val_loss, "val_macro_f1": scores["macro_f1"],
                       "val_accuracy": scores["accuracy"], "seconds": seconds, **batch}
                if timing is not None:
                    row.update(timing)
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
                if os.environ.get("DL_STOP_AFTER_EPOCH") == str(epoch):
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
        if not final:
            append_experiment(cfg, fold, f"oom: micro_batch {old} -> {batch['micro_batch']}", **batch)
        del optimizer, scheduler, scaler, train_loader, val_loader
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        checkpoint = load_checkpoint(directory)
    del optimizer, scheduler, scaler, train_loader, val_loader
    if cfg.get("timing"):
        return log.to_dict("records")
    model.load_state_dict(torch.load(directory / "best.pt", map_location="cpu", weights_only=True))
    outer_loader = make_loader(datasets[2], batch["micro_batch"] if final else 64, workers)
    if final and (directory / "preds.csv").exists():
        predictions = pd.read_csv(directory / "preds.csv")
        assert np.array_equal(predictions.image_id, outer_ids), "saved evaluation ids differ"
    else:
        _, probabilities, labels = predict(model, outer_loader, mean, std)
        true = np.asarray(CLASSES)[labels]
        pred = np.asarray(CLASSES)[probabilities.argmax(1)]
        predictions = pd.DataFrame({"image_id": outer_ids, "pred": pred})
        if not final:
            predictions.insert(1, "true", true)
        predictions[[f"p_{c}" for c in CLASSES]] = probabilities
    atomic_to_csv(predictions, directory / "preds.csv")
    done = {"config_id": config_id(cfg), "cfg": cfg, "fold": fold,
            "outer": None if final else metrics(true, pred), "best_epoch": best_epoch,
            "best_val_macro_f1": best_score, "epochs_run": epoch - 1, **batch,
            "minutes": minutes, "finished": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit()}
    if final:
        for key in ("outer", "best_val_macro_f1"):
            done.pop(key)
    if final:
        append_experiment(cfg, fold, str(fold), epochs=done["epochs_run"],
                          best_epoch=best_epoch, minutes=minutes, **batch)
    atomic_write_json(directory / "done.json", done)
    for name in ("last.pt", "last_prev.pt", "best.pt"):
        (directory / name).unlink(missing_ok=True)
    if not final and cfg["arm"] != "selftest":
        destination = RESULTS_DL / "runs" / directory.relative_to(RUNS)
        for name in ("config.json", "log.csv", "preds.csv", "done.json"):
            atomic_write_text(destination / name, (directory / name).read_text(encoding="utf-8"))
        append_experiment(cfg, fold, "", epochs=done["epochs_run"], best_epoch=best_epoch,
                          inner_val_macro_f1=best_score, outer_macro_f1=done["outer"]["macro_f1"],
                          minutes=minutes, **batch)
    return done


if __name__ == "__main__":
    raise SystemExit("Use train_unit(cfg, fold, runtime) or python -m dl.check_resume")
