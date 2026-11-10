"""Final fit and a single guarded evaluation opening."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dl.common import (CACHE, CLASSES, FIG_DL, RESULTS_DL, ROOT, RUNS, SEED,
                       SPLITS, TARGET_COL, atomic_to_csv, atomic_write_json,
                       atomic_write_text, git_commit, test_table)
from dl.embed import C_GRID, embedding_check, embedding_spec
from dl.train import append_experiment, config_id, train_unit, unit_dir
from evaluate import confusion, metrics
import train


def saved_config(candidate):
    arm, _, backbone = candidate.partition("_")
    if arm not in ("t1", "t2", "t3", "t4", "t5"):
        raise ValueError(f"unsupported final model: {candidate}")
    backbone = backbone if arm in ("t1", "t4", "t5") else "stock"
    scores = pd.read_csv(RESULTS_DL / "fold_scores.csv")
    scores = scores.loc[scores.candidate == candidate].sort_values("fold")
    if scores.fold.tolist() != list(range(5)):
        raise ValueError(f"{candidate}: need saved selections for all five folds")
    units = []
    for row in scores.itertuples():
        matches = []
        for path in (RESULTS_DL / "runs" / arm / backbone).glob(f"*/fold{row.fold}/done.json"):
            done = json.loads(path.read_text(encoding="utf-8"))
            cfg = done["cfg"]
            choice = (done["best_C"] if arm in ("t1", "t5") else cfg["config_index"] if arm == "t3"
                      else cfg["lr"] if arm == "t4" else 0)
            if choice == row.selected:
                assert done["fold"] == row.fold and cfg["arm"] == arm and cfg["backbone"] == backbone
                assert done["config_id"] == config_id(cfg), f"config hash mismatch: {path}"
                matches.append(done)
        if len(matches) != 1:
            raise ValueError(f"{candidate} fold {row.fold}: expected one matching saved unit, got {len(matches)}")
        units.append(matches[0])
    counts = Counter(scores.selected)
    chosen = min(counts, key=lambda choice: (-counts[choice], choice))
    cfg = dict(units[scores.selected.tolist().index(chosen)]["cfg"])
    assert cfg["target_col"] == TARGET_COL
    if arm not in ("t1", "t5"):
        epochs = [max(0, u["best_epoch"] - 3) if arm == "t4" else u["best_epoch"] for u in units]
        cfg["final_epochs"] = int(np.median(epochs)) + (3 if arm == "t4" else 0)
        if cfg["final_epochs"] < 1:
            raise ValueError("final epoch count must be positive")
        cfg["seed"] = SEED
    return cfg


def final_head(cfg, mode, training, evaluation):
    name = cfg["backbone"]
    matches, reason = embedding_check(name, *embedding_spec(name))
    if not matches:
        raise ValueError(f"embedding is unavailable or stale ({reason}); run dl.embed first")
    manifest = json.loads((CACHE / f"emb_{name}.manifest.json").read_text(encoding="utf-8"))
    assert cfg["embedding_hash"] == manifest["content_hash"], "CV embedding hash differs"
    directory = RUNS / "final" / name / config_id(cfg) / mode
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json(directory / "config.json", cfg)
    verify_evaluation(directory, evaluation.image_id)
    if (directory / "done.json").exists():
        print(f"skip {directory}", flush=True)
        return pd.read_csv(directory / "preds.csv"), json.loads((directory / "done.json").read_text())
    started = time.monotonic()
    index = pd.read_csv(CACHE / "images_index.csv").set_index("image_id")
    assert not index.index.duplicated().any()
    assert (index.loc[training.image_id, "split"] == "train").all()
    assert (index.loc[evaluation.image_id, "split"] == ("train" if mode == "dryrun" else "test")).all()
    embedding = np.load(CACHE / f"emb_{name}.npy", mmap_mode="r")
    model_path = directory / "head.joblib"
    if model_path.exists():
        search = joblib.load(model_path)
    else:
        search = GridSearchCV(
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
            {"clf__C": C_GRID}, scoring="f1_macro", cv=train.inner_cv(), n_jobs=1, refit=True)
        search.fit(embedding[index.loc[training.image_id, "row"].to_numpy()], training.target,
                   groups=training.cv_group)
        joblib.dump(search, model_path.with_suffix(".tmp"))
        os.replace(model_path.with_suffix(".tmp"), model_path)
    pred_path = directory / "preds.csv"
    if pred_path.exists():
        predictions = pd.read_csv(pred_path)
    else:
        probabilities = search.predict_proba(embedding[index.loc[evaluation.image_id, "row"].to_numpy()])
        probabilities = probabilities[:, [list(search.classes_).index(c) for c in CLASSES]]
        predictions = pd.DataFrame({"image_id": evaluation.image_id,
                                    "pred": np.asarray(CLASSES)[probabilities.argmax(1)]})
        predictions[[f"p_{c}" for c in CLASSES]] = probabilities
        atomic_to_csv(predictions, pred_path)
    done = {"cfg": cfg, "best_C": search.best_params_["clf__C"], "epochs": None,
            "minutes": (time.monotonic() - started) / 60}
    append_experiment(cfg, mode, mode, arm="final", minutes=done["minutes"])
    atomic_write_json(directory / "done.json", done)
    return predictions, done


def verify_evaluation(directory, ids):
    path = directory / "evaluation.json"
    expected = {"image_ids": list(ids)}
    if path.exists():
        assert json.loads(path.read_text()) == expected, "evaluation ids changed for resumed final unit"
    else:
        atomic_write_json(path, expected)


def baseline_predictions(evaluation, dry_run, folds):
    if dry_run:
        baseline = pd.read_csv(ROOT / "results/cv/main__linear_svc.preds.csv")
        baseline = baseline.loc[baseline.fold == 0].copy()
        assert not baseline.idx.duplicated().any()
        assert baseline.idx.between(0, len(folds) - 1).all()
        mapped = folds.iloc[baseline.idx.to_numpy()]
        assert (mapped.fold == 0).all()
        assert np.array_equal(mapped.target, baseline.y_true)
        baseline["image_id"] = mapped.image_id.to_numpy()
        baseline = baseline.rename(columns={"y_pred": "pred", "y_true": "target"})
    else:
        baseline = pd.read_csv(ROOT / "results/test_all_images_predictions.csv")
        baseline = baseline.loc[baseline.image_id.isin(evaluation.image_id)]
    assert not baseline.image_id.duplicated().any(), "duplicate baseline image ids"
    baseline = baseline.set_index("image_id").loc[evaluation.image_id]
    assert np.array_equal(baseline.target, evaluation.target), "baseline targets differ"
    assert baseline.pred.isin(CLASSES).all()
    return baseline.pred.to_numpy()


def bootstrap(predictions, baseline):
    games = [np.asarray(ids) for ids in predictions.groupby("appid", sort=True).indices.values()]
    rng = np.random.default_rng(SEED)
    truth, pred = predictions["true"].to_numpy(), predictions.pred.to_numpy()
    e5 = metrics(truth, pred)["macro_f1"]
    svc = metrics(truth, baseline)["macro_f1"]
    differences = []
    for _ in range(2000):
        rows = np.concatenate([games[i] for i in rng.integers(len(games), size=len(games))])
        differences.append(metrics(truth[rows], pred[rows])["macro_f1"] -
                           metrics(truth[rows], baseline[rows])["macro_f1"])
    differences = np.asarray(differences)
    return {"observed_difference": e5 - svc, "bootstrap_mean": float(differences.mean()),
            "ci_2.5": float(np.percentile(differences, 2.5)),
            "ci_97.5": float(np.percentile(differences, 97.5)),
            "share_le_zero": float((differences <= 0).mean()),
            "e5_macro_f1": e5, "linear_svc_macro_f1": svc,
            "n_games": len(games), "n_resamples": 2000, "seed": SEED}


def write_reports(output, predictions, baseline, details, dry_run):
    atomic_to_csv(predictions, output / "preds.csv")
    atomic_write_json(output / "metrics.json", {**metrics(predictions["true"], predictions.pred),
                                               "hyperparameters": details["cfg"],
                                               "epochs": details["cfg"].get("final_epochs"),
                                               "best_C": details.get("best_C")})
    atomic_write_text(output / "classification_report.txt", classification_report(
        predictions["true"], predictions.pred, labels=CLASSES, digits=4, zero_division=0))
    counts, _ = confusion(predictions["true"], predictions.pred)
    atomic_write_text(output / "confusion.csv", counts.to_csv(index_label="true"))
    fig, ax = plt.subplots(figsize=(5, 4))
    cells = ax.imshow(counts, cmap="Blues", vmin=0)
    fig.colorbar(cells, ax=ax, label="Count")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="True", title="E5 dry run" if dry_run else "E5 test")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(counts.iloc[i, j]), ha="center", va="center",
                    color="white" if counts.iloc[i, j] > counts.to_numpy().max() / 2 else "black")
    path = output / "confusion.png" if dry_run else FIG_DL / "test_confusion.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".tmp"), format="png", dpi=150)
    plt.close(fig)
    os.replace(path.with_suffix(".tmp"), path)
    atomic_write_json(output / "bootstrap.json", bootstrap(predictions, baseline))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gate", type=Path, default=RESULTS_DL / "gate.json")
    parser.add_argument("--resume-opening", action="store_true")
    parser.add_argument("--dry-epochs", type=int)
    parser.add_argument("--micro-batch", type=int)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.dry_epochs is not None and (not args.dry_run or args.dry_epochs < 1):
        parser.error("--dry-epochs requires --dry-run and a positive integer")
    if args.micro_batch is not None and (not args.dry_run or args.micro_batch not in (4, 8, 16, 32)):
        parser.error("--micro-batch requires --dry-run and one of 4, 8, 16, 32")
    if args.resume_opening and args.dry_run:
        parser.error("--resume-opening is only for real mode")
    if not args.gate.is_file():
        raise SystemExit(f"Gate missing: {args.gate}; a complete passing gate is required")
    gate = json.loads(args.gate.read_text(encoding="utf-8"))
    if "partial" in gate or gate.get("passed") is not True:
        raise SystemExit("Gate must be complete (no partial key) and passed=true")
    opening_path = RESULTS_DL / "test_opening.json"
    opening = None
    if not args.dry_run:
        if opening_path.exists():
            opening = json.loads(opening_path.read_text(encoding="utf-8"))
            if not args.resume_opening or opening.get("status") != "started":
                raise SystemExit("Test opening exists; only a started opening can use --resume-opening")
            if opening.get("final_model") != gate["final_model"] or opening.get("opening") != 6:
                raise SystemExit("Existing opening does not match this final model")
        elif args.resume_opening:
            raise SystemExit("No started test opening to resume")
    cfg = saved_config(gate["final_model"])
    if args.dry_epochs is not None:
        if cfg["arm"] in ("t1", "t5"):
            parser.error("--dry-epochs applies to T2, T3 and T4")
        cfg["final_epochs"] = args.dry_epochs
    mode = "dryrun" if args.dry_run else "test"
    if not args.dry_run:
        if opening is None:
            opening = {"opening": 6, "started": datetime.now(timezone.utc).isoformat(),
                       "git_commit": git_commit(), "final_model": gate["final_model"], "status": "started",
                       "config_id": config_id(cfg)}
            atomic_write_json(opening_path, opening)
        assert opening.get("config_id") == config_id(cfg), "opening configuration changed"
    folds = pd.read_csv(SPLITS / "cv_folds.csv")
    assert len(folds) == 5681 and not folds.image_id.duplicated().any()
    training = folds.loc[folds.fold != 0].copy() if args.dry_run else folds
    evaluation = folds.loc[folds.fold == 0].copy() if args.dry_run else test_table()
    if not args.dry_run:
        assert len(evaluation) == 1274
    if cfg["arm"] in ("t1", "t5"):
        pred, details = final_head(cfg, mode, training, evaluation)
    else:
        directory = unit_dir(cfg, mode)
        verify_evaluation(directory, evaluation.image_id)
        runtime = {"num_workers": args.num_workers, "evaluation_ids": evaluation.image_id.to_numpy(),
                   "evaluation_has_labels": args.dry_run}
        if args.micro_batch is not None:
            runtime["micro_batch"] = args.micro_batch
        details = train_unit(cfg, mode, runtime)
        pred = pd.read_csv(directory / "preds.csv")
    assert not pred.image_id.duplicated().any()
    assert set(pred.image_id) == set(evaluation.image_id)
    if not args.dry_run:
        labels = pd.read_csv(ROOT / "dataset_v3/images_v3.csv", usecols=["image_id", TARGET_COL])
        evaluation["target"] = labels.set_index("image_id").loc[evaluation.image_id, TARGET_COL].to_numpy()
    predictions = evaluation[["image_id", "appid", "target"]].rename(columns={"target": "true"}).merge(
        pred, on="image_id", validate="one_to_one", sort=False)
    predictions = predictions[["image_id", "appid", "true", "pred", *[f"p_{c}" for c in CLASSES]]]
    assert predictions["true"].isin(CLASSES).all() and predictions.pred.isin(CLASSES).all()
    baseline = baseline_predictions(evaluation, args.dry_run, folds)
    output = RESULTS_DL / mode
    write_reports(output, predictions, baseline, details, args.dry_run)
    if not args.dry_run:
        opening.update(finished=datetime.now(timezone.utc).isoformat(), status="done")
        atomic_write_json(opening_path, opening)
    print(f"{mode}: wrote {len(predictions)} predictions; games={predictions.appid.nunique()}; "
          f"macro_f1={metrics(predictions['true'], predictions.pred)['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
