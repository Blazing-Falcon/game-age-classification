"""Runs the Experiment L grid, the step timing or the resume check."""
import argparse
import shutil

import pandas as pd

from dl.common import atomic_to_csv
from holdout.common import ARMS
from lora import train as lt
from lora.common import BACKBONES, GRIDS, RESULTS_L, RUNS_L, configs


def timing(backbones, workers, micro, name):
    rows = []
    for backbone in backbones:
        cfg = configs(backbone, "none")[-1]
        row = lt.time_steps(cfg, workers=workers, micro=micro)
        print(row, flush=True)
        rows.append(row)
    frame = pd.DataFrame(rows)
    for arm in ARMS:
        steps = frame[f"steps_per_epoch_{arm}"]
        frame[f"epoch_minutes_{arm}"] = (steps * frame.step_seconds + frame.val_seconds) / 60
    grid = frame.backbone.map(lambda b: len(GRIDS[b]["r"]) * len(GRIDS[b]["lr"]))
    caps = frame.backbone.map(lambda b: GRIDS[b]["max_epochs"])
    # Upper bound: every training runs to its epoch cap; both arms.
    frame["projected_hours_at_cap"] = grid * caps * (frame.epoch_minutes_none + frame.epoch_minutes_aug) / 60
    atomic_to_csv(frame, RESULTS_L / name)
    print(frame.to_string(), flush=True)


def check_resume(workers):
    """Interrupts a small training after epoch 1, resumes it, and checks the log and the finished unit."""
    import os
    import subprocess
    import sys

    cfg = {**configs("mobilenet_v3_large", "aug")[0], "check": True, "subset": 320, "max_epochs": 3, "patience": 5}
    directory = lt.unit_dir(cfg)
    shutil.rmtree(directory, ignore_errors=True)
    code = ("from lora import train as lt; from lora.common import configs; "
            f"cfg = {{**configs('mobilenet_v3_large', 'aug')[0], 'check': True, 'subset': 320, "
            f"'max_epochs': 3, 'patience': 5}}; lt.train_unit(cfg, {{'num_workers': {workers}}})")
    first = subprocess.run([sys.executable, "-c", code], env={**os.environ, "LORA_STOP_AFTER_EPOCH": "1"})
    assert first.returncode == 3, f"interrupted run exited with {first.returncode}"
    assert (directory / "last.pt").exists() and not (directory / "done.json").exists()
    second = subprocess.run([sys.executable, "-c", code])
    assert second.returncode == 0, "resumed run failed"
    log = pd.read_csv(directory / "log.csv")
    assert log.epoch.tolist() == [0, 1, 2, 3], f"unexpected epochs {log.epoch.tolist()}"
    assert (directory / "done.json").exists() and (directory / "best_adapter.pt").exists()
    assert not (directory / "last.pt").exists()
    third = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert third.returncode == 0 and "skip" in third.stdout, "finished unit was not skipped"
    print(log.to_string(), flush=True)
    shutil.rmtree(RUNS_L / "check", ignore_errors=True)
    print("check_resume: ok", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--micro-batch", type=int, default=32)
    parser.add_argument("--timing-file", default="timing.csv")
    parser.add_argument("--time-steps", action="store_true")
    parser.add_argument("--check-resume", action="store_true")
    args = parser.parse_args()
    if args.time_steps:
        return timing(args.backbones, args.num_workers, args.micro_batch, args.timing_file)
    if args.check_resume:
        return check_resume(args.num_workers)
    for backbone in args.backbones:
        for arm in args.arms:
            for cfg in configs(backbone, arm):
                print(f"== {backbone} {arm} r={cfg['r']} lr={cfg['lr']}", flush=True)
                lt.train_unit(cfg, {"num_workers": args.num_workers, "micro_batch": args.micro_batch})


if __name__ == "__main__":
    main()
