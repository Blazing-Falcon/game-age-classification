"""Exercise checkpoint recovery with an abruptly terminated CUDA subprocess."""
import json
import os
import shutil
import subprocess
import sys

import pandas as pd

from dl.common import ROOT, RUNS, SEED, TARGET_COL
from dl.train import AUGMENTATION, train_unit, unit_dir

CFG = {"arm": "selftest", "backbone": "stock", "target_col": TARGET_COL,
       "width_mult": 0.5, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4,
       "batch_size": 32, "max_epochs": 2, "warmup_epochs": 1, "patience": 8,
       "seed": SEED, "subset": 200, "augmentation": AUGMENTATION}


def main():
    if "--worker" in sys.argv:
        train_unit(CFG, 0, {"num_workers": 2})
        return
    target = (RUNS / "selftest").resolve()
    assert target.parent == RUNS.resolve() and target.name == "selftest"
    if target.exists():
        shutil.rmtree(target)
    directory = unit_dir(CFG, 0)
    environment = os.environ.copy()
    environment["DL_STOP_AFTER_EPOCH"] = "1"
    command = [sys.executable, "-m", "dl.check_resume", "--worker"]
    first = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    print(first.stdout, end="", flush=True)
    assert first.returncode == 3, (first.returncode, first.stderr)
    assert (directory / "last.pt").exists()
    assert not (directory / "done.json").exists()
    environment.pop("DL_STOP_AFTER_EPOCH", None)
    second = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    print(second.stdout, end="", flush=True)
    assert second.returncode == 0, (second.returncode, second.stderr)
    assert "resuming" in second.stdout and "at epoch 2" in second.stdout
    assert pd.read_csv(directory / "log.csv").epoch.tolist() == [1, 2]
    assert (directory / "done.json").exists()
    assert (directory / "preds.csv").exists()
    assert len(pd.read_csv(directory / "preds.csv")) == 50
    assert not list(directory.glob("*.pt"))
    done = json.loads((directory / "done.json").read_text(encoding="utf-8"))
    assert done["epochs_run"] == 2
    third = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    print(third.stdout, end="", flush=True)
    assert third.returncode == 0, (third.returncode, third.stderr)
    assert "skip" in third.stdout
    print("RESUME TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
