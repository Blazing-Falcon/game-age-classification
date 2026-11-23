"""Show progress of all 38 Experiment H network training units."""
from collections import Counter

from dl.run import arm_configs
from dl.common import TARGET_COL
from holdout.common import RUN_RESULTS, read_json, run_done
from holdout.run import expected_runs
from holdout.train import holdout_configs, model_name, unit_dir


def main():
    total = done_count = finished = 0
    minutes = 0.0
    for model, backbone, arm in expected_runs():
        try:
            configs = holdout_configs(model, arm, backbone)
            missing = None
        except FileNotFoundError as error:
            # Cache generation may still be running; no real config id exists yet.
            configs = arm_configs(model, backbone, TARGET_COL)
            missing = error.filename
        family, name = model_name(configs[0])
        finished += int(run_done(family, name, arm))
        for index, cfg in enumerate(configs):
            total += 1
            state, elapsed = "pending", 0.0
            if missing is None:
                directory = unit_dir(cfg)
                if (directory / "done.json").exists():
                    done = read_json(directory / "done.json")
                    state, elapsed = "done", done["minutes"]
                    done_count += 1
                elif (directory / "progress.json").exists():
                    progress = read_json(directory / "progress.json")
                    state = f"partial epoch {progress['epoch']} best {progress['best_score']:.6f}"
                    elapsed = progress["minutes"]
            minutes += elapsed
            config = f"lr={cfg['lr']}" if model == "t4" else str(index)
            print(f"{model} {backbone} {arm} config {config}: {state}; {elapsed:.2f} minutes")
        if missing:
            print(f"  awaiting cache manifest: {missing}")
    print(f"done units: {done_count}/{total}; GPU minutes: {minutes:.2f}; finished network runs: {finished}/10")
    counts = Counter(read_json(path)["family"] for path in RUN_RESULTS.glob("*.json"))
    for family in ("C", "D", "H", "TL"):
        print(f"run results {family}: {counts[family]}")


if __name__ == "__main__":
    main()
