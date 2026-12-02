"""Warm-start heads: CPU refit of the H frozen heads, the refit check and the epoch-0 check."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dl.common import CLASSES, atomic_write_json
from holdout import common as hc
from holdout import heads
from lora import models
from lora.common import BACKBONES, H_FROZEN, check_split, configs, h_run, read_json, warm_files


def refit(backbone, arm):
    """Refits H's chosen head on the training part and checks it against H's saved outcome."""
    check_split()
    run = h_run(H_FROZEN[backbone], arm)
    h = read_json(hc.RUN_RESULTS / f"{run}.json")
    C = h["chosen"]["C"]
    original, rows, copies, copy_index, _, _ = heads.load_embeddings(backbone, arm, None)
    train, val, test = hc.train_table(arm), hc.labelled_table("val"), hc.test_table()
    assert "target" not in test
    X_train = heads.materialize(train, original, rows, copies, copy_index)
    X_val = heads.materialize(val, original, rows)
    pipe, result, _ = heads.fit_point(C, X_train, train.target.to_numpy(), X_val, val.target.to_numpy())
    difference = abs(result["val_macro_f1"] - h["val_macro_f1"])
    X_test = heads.materialize(test, original, rows)
    with threadpool_limits(limits=1):
        test_pred = pipe.predict(X_test)
        val_pred = pipe.predict(X_val)
    saved = pd.read_csv(hc.TEST_PREDS / f"{run}.csv", usecols=["image_id", "pred"])
    assert np.array_equal(saved.image_id, test.image_id), "H test prediction order differs"
    agree = int((saved.pred.to_numpy() == test_pred).sum())
    scaler, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]
    order = [list(clf.classes_).index(c) for c in CLASSES]
    head = {"mean": scaler.mean_, "scale": scaler.scale_, "weight": clf.coef_[order], "bias": clf.intercept_[order]}
    logits = (X_val - head["mean"]) / head["scale"] @ head["weight"].T + head["bias"]
    assert np.array_equal(np.asarray(CLASSES)[logits.argmax(1)], val_pred), "exported head disagrees with sklearn"
    head_path, json_path = warm_files(backbone, arm)
    head_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(head_path, **head)
    outcome = {"backbone": backbone, "arm": arm, "h_run": run, "C": C, "h_val_macro_f1": h["val_macro_f1"],
               "refit_val_macro_f1": result["val_macro_f1"], "val_difference": difference,
               "converged": result["converged"], "test_pred_agreement": agree, "test_rows": len(test),
               "head_sha256": models.head_hash(head),
               "val_pred": {"image_id": val.image_id.tolist(), "pred": val_pred.tolist()}}
    atomic_write_json(json_path, outcome)
    print(f"{backbone} {arm}: C {C}, val diff {difference:.3g}, test agreement {agree}/{len(test)}", flush=True)
    assert difference <= 1e-9, "refit validation macro F1 differs from H"
    assert agree == len(test), "refit test predictions differ from H"
    return outcome


def epoch0(backbone, arm):
    """The full PyTorch model with LoRA B = 0, in eval mode under fp16 autocast, before any training step."""
    import torch

    from dl.train import make_loader
    from lora import train as lt

    _, json_path = warm_files(backbone, arm)
    outcome = read_json(json_path)
    cfg = configs(backbone, arm)[-1]
    (_, validation, _), (_, val_set, _) = lt.datasets(cfg)
    torch.backends.cudnn.benchmark = True
    model = lt.build_model(cfg)
    counts = models.parameter_counts(model)
    mean, std = lt.normalization(backbone)
    _, probabilities, scores = lt.evaluate(model, make_loader(val_set, 32, 4), mean, std)
    pred = np.asarray(CLASSES)[probabilities.argmax(1)]
    refit_pred = pd.Series(outcome["val_pred"]["pred"], index=outcome["val_pred"]["image_id"])
    agree = int((refit_pred.loc[validation.image_id].to_numpy() == pred).sum())
    difference = abs(scores["macro_f1"] - outcome["h_val_macro_f1"])
    outcome.update(epoch0_val_macro_f1=scores["macro_f1"], epoch0_difference=difference,
                   epoch0_val_pred_agreement=agree, epoch0_r=cfg["r"], **counts)
    atomic_write_json(json_path, outcome)
    print(f"{backbone} {arm}: epoch 0 val macro F1 {scores['macro_f1']:.6f} (H {outcome['h_val_macro_f1']:.6f}, "
          f"diff {difference:.2g}), val agreement {agree}/{len(validation)}, trainable {counts['trainable_params']}",
          flush=True)
    del model
    torch.cuda.empty_cache()
    assert difference <= 0.005, "epoch-0 validation macro F1 is not within 0.005 of H"
    return outcome


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("refit", "epoch0"))
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    parser.add_argument("--arms", nargs="+", default=list(hc.ARMS), choices=hc.ARMS)
    args = parser.parse_args()
    for backbone in args.backbones:
        for arm in args.arms:
            (refit if args.stage == "refit" else epoch0)(backbone, arm)


if __name__ == "__main__":
    main()
