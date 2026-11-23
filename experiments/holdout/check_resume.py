"""Exercise checkpoint recovery with an abruptly terminated CUDA subprocess."""
import json
import os
import shutil
import subprocess
import sys

import pandas as pd

from dl.common import ROOT, RUNS
from holdout.train import holdout_configs, train_unit, unit_dir

def check_config():
    cfg = holdout_configs("t2", "aug")[0]
    cfg.update(width_mult=0.5, max_epochs=2, warmup_epochs=1, subset=200, check=True)
    return cfg



def main():
    cfg = check_config()
    if "--worker" in sys.argv:
        train_unit(cfg, {"num_workers": 2})
        return
    target = (RUNS / "holdout_check").resolve()
    assert target.parent == RUNS.resolve() and target.name == "holdout_check"
    if target.exists():
        shutil.rmtree(target)
    directory = unit_dir(cfg)
    environment = os.environ.copy()
    environment["HOLDOUT_STOP_AFTER_EPOCH"] = "1"
    command = [sys.executable, "-m", "holdout.check_resume", "--worker"]
    first = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    print(first.stdout, end="", flush=True)
    assert first.returncode == 3, (first.returncode, first.stderr)
    assert (directory / "last.pt").exists()
    assert not (directory / "done.json").exists()
    environment.pop("HOLDOUT_STOP_AFTER_EPOCH", None)
    second = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    print(second.stdout, end="", flush=True)
    assert second.returncode == 0, (second.returncode, second.stderr)
    assert "resuming" in second.stdout and "at epoch 2" in second.stdout
    assert pd.read_csv(directory / "log.csv").epoch.tolist() == [1, 2]
    assert (directory / "done.json").exists()
    assert (directory / "test_preds.csv").exists()
    assert len(pd.read_csv(directory / "test_preds.csv")) == 1392
    assert "true" not in pd.read_csv(directory / "test_preds.csv").columns
    assert not list(directory.rglob("*.pt"))
    done = json.loads((directory / "done.json").read_text(encoding="utf-8"))
    assert done["epochs_run"] == 2
    third = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    print(third.stdout, end="", flush=True)
    assert third.returncode == 0, (third.returncode, third.stderr)
    assert "skip" in third.stdout
    print("RESUME TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
