"""Per-run config selection by validation macro F1 and results/lora/selection.json."""

import numpy as np
import pandas as pd

from dl.common import CLASSES, atomic_to_csv, atomic_write_json
from dl.train import config_id
from holdout.common import ARMS, read_json, split_hash, test_table
from lora.common import BACKBONES, RESULTS_L, check_split, configs, run_name
from lora.train import unit_dir


def main():
    check_split()
    expected_ids = test_table().image_id.to_numpy()
    entries, rows = [], []
    for backbone in BACKBONES:
        for arm in ARMS:
            units = []
            for order, cfg in enumerate(configs(backbone, arm)):
                cid = config_id(cfg)
                source = RESULTS_L / "units" / backbone / cid
                done = read_json(source / "done.json")
                assert done["config_id"] == cid and done["cfg"] == cfg, f"{backbone} {arm} {cid}: config differs"
                units.append((order, cfg, cid, done))
                rows.append({"run": run_name(backbone, arm), "backbone": backbone, "arm": arm, "order": order,
                             "r": cfg["r"], "lr": cfg["lr"], "config_id": cid,
                             "val_macro_f1": done["best_val_macro_f1"], "best_epoch": done["best_epoch"],
                             "epochs_run": done["epochs_run"], "minutes": done["minutes"],
                             "peak_vram_gb": done["peak_vram_gb"], "trainable_params": done["trainable_params"],
                             "micro_batch": done["micro_batch"]})
            # Ties go to the first config in the listed order.
            order, cfg, cid, done = max(units, key=lambda u: (u[3]["best_val_macro_f1"], -u[0]))
            run = run_name(backbone, arm)
            preds = pd.read_csv(RESULTS_L / "units" / backbone / cid / "test_preds.csv")
            assert len(preds) == 1392 and np.array_equal(preds.image_id, expected_ids), f"{run}: test ids differ"
            assert list(preds.columns) == ["image_id", "pred", *[f"p_{c}" for c in CLASSES]]
            atomic_to_csv(preds, RESULTS_L / "test_preds" / f"{run}.csv")
            for _, other, other_id, _ in units:
                if other_id != cid:
                    (unit_dir(other) / "best_adapter.pt").unlink(missing_ok=True)
            entries.append({"run": run, "family": "L", "model": f"lora_{backbone}", "backbone": backbone, "arm": arm,
                            "chosen": {"r": cfg["r"], "lr": cfg["lr"], "config_id": cid},
                            "best_epoch": done["best_epoch"], "val_macro_f1": done["best_val_macro_f1"],
                            "trainable_params": done["trainable_params"], "minutes": done["minutes"],
                            "run_minutes": sum(u[3]["minutes"] for u in units),
                            "test_preds": f"results/lora/test_preds/{run}.csv"})
    assert len(entries) == 2 * len(BACKBONES) and len({e["run"] for e in entries}) == len(entries)
    frame = pd.DataFrame(rows)
    frame["chosen"] = frame.config_id.isin({e["chosen"]["config_id"] for e in entries})
    atomic_to_csv(frame, RESULTS_L / "validation_summary.csv")
    atomic_write_json(RESULTS_L / "selection.json", {"split_sha256": split_hash(), "runs": entries})
    print(pd.DataFrame(entries)[["run", "chosen", "best_epoch", "val_macro_f1", "trainable_params", "minutes"]]
          .to_string(index=False))
    print(f"runs that chose epoch 0: {sum(e['best_epoch'] == 0 for e in entries)} of {len(entries)}; "
          f"trainings with best epoch 0: {int((frame.best_epoch == 0).sum())} of {len(frame)}")
    from lora import report
    report.validation_figures()


if __name__ == "__main__":
    main()
