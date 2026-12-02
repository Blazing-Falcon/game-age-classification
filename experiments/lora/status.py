"""Progress of every Experiment L training: done, partial or pending, with minutes and the best epoch so far."""
import pandas as pd

from dl.train import config_id
from holdout.common import ARMS, read_json
from lora.common import BACKBONES, configs
from lora.train import unit_dir


def main():
    rows = []
    for backbone in BACKBONES:
        for arm in ARMS:
            for cfg in configs(backbone, arm):
                directory = unit_dir(cfg)
                row = {"backbone": backbone, "arm": arm, "r": cfg["r"], "lr": cfg["lr"], "config_id": config_id(cfg)}
                if (directory / "done.json").exists():
                    done = read_json(directory / "done.json")
                    row.update(state="done", epoch=done["epochs_run"], best_epoch=done["best_epoch"],
                               best=done["best_val_macro_f1"], minutes=done["minutes"], peak_gb=done["peak_vram_gb"])
                elif (directory / "progress.json").exists():
                    progress = read_json(directory / "progress.json")
                    row.update(state="partial", epoch=progress["epoch"], best_epoch=progress["best_epoch"],
                               best=progress["best_score"], minutes=progress["minutes"],
                               peak_gb=progress["peak_vram_gb"])
                else:
                    row.update(state="pending")
                rows.append(row)
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(frame.state.value_counts().to_string())
    if "minutes" in frame:
        print(f"GPU minutes so far: {frame.minutes.sum():.1f}")


if __name__ == "__main__":
    main()
