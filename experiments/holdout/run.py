"""Run and finalize the fixed-split T2, T3 and T4 searches."""
import argparse
import traceback

import pandas as pd

from dl.common import CLASSES
from holdout.common import (read_json, run_done, run_name, write_run_result, write_test_preds)
from holdout.train import holdout_configs, model_name, train_unit, unit_dir

BACKBONES = ("mobilenet_v3_large", "resnet50", "vgg16")


def expected_runs():
    return [(model, backbone, arm)
            for model, backbone in (("t2", "stock"), ("t3", "stock"),
                                    *(("t4", name) for name in BACKBONES))
            for arm in ("none", "aug")]


def finalize(configs):
    cfg = configs[0]
    family, model = model_name(cfg)
    arm = cfg["data_arm"]
    if run_done(family, model, arm):
        return
    if not all((unit_dir(item) / "done.json").exists() for item in configs):
        return
    units = [read_json(unit_dir(item) / "done.json") for item in configs]
    index = max(range(len(units)), key=lambda i: units[i]["best_val_macro_f1"])
    selected = configs[index]
    chosen = {"lr": selected["lr"]} if cfg["arm"] == "t4" else {"config_index": index}
    chosen["config_id"] = units[index]["config_id"]
    predictions = pd.read_csv(unit_dir(selected) / "test_preds.csv")
    write_test_preds(run_name(family, model, arm), predictions.image_id, predictions.pred,
                     scores=predictions[[f"p_{c}" for c in CLASSES]].to_numpy())
    summaries = [{"config": item, **{key: done[key] for key in
                  ("config_id", "best_epoch", "epochs_run", "minutes")},
                  "val_macro_f1": done["best_val_macro_f1"]}
                 for item, done in zip(configs, units)]
    write_run_result(family, model, arm, chosen, units[index]["best_val_macro_f1"],
                     summaries, sum(done["minutes"] for done in units),
                     extra={"chosen_config": selected})
    print(f"finalized {run_name(family, model, arm)}: {chosen}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("t2", "t3", "t4"))
    parser.add_argument("--arm", choices=("none", "aug"))
    parser.add_argument("--backbone", choices=("stock", *BACKBONES))
    parser.add_argument("--configs", nargs="+", type=int)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.all:
        if any(value is not None for value in (args.model, args.arm, args.backbone, args.configs)):
            parser.error("--all cannot be combined with model, arm, backbone or configs")
        runs = expected_runs()
    else:
        if args.model is None or args.arm is None:
            parser.error("provide --model and --arm, or --all")
        if args.model == "t4" and args.backbone not in BACKBONES:
            parser.error("T4 requires a pretrained --backbone")
        if args.model != "t4" and args.backbone not in (None, "stock"):
            parser.error("T2 and T3 use backbone stock")
        runs = [(args.model, args.backbone or "stock", args.arm)]
    failed = False
    for model, backbone, arm in runs:
        try:
            configs = holdout_configs(model, arm, backbone)
        except Exception:
            traceback.print_exc()
            failed = True
            continue
        indices = list(range(len(configs))) if args.configs is None else sorted(set(args.configs))
        if any(index < 0 or index >= len(configs) for index in indices):
            parser.error(f"--configs indices must be between 0 and {len(configs) - 1}")
        for index in indices:
            try:
                print(f"{model} {backbone} {arm} config {index}", flush=True)
                train_unit(configs[index], {"num_workers": args.num_workers})
            except Exception:
                traceback.print_exc()
                failed = True
        try:
            finalize(configs)
        except Exception:
            traceback.print_exc()
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
