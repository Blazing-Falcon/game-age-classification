"""Render reports/lora_summary.md from the saved Experiment L results."""
import pandas as pd

from dl.common import ROOT, atomic_write_text
from holdout.common import read_json
from lora.common import BACKBONES, GRIDS, RESULTS_L
from lora.report import LABELS

METHOD_ORDER = {"classical": 0, "frozen": 1, "lora": 2, "full": 3}
LIMITS = [
    "One split and one seed per training. This is the second opening of the H test set, and the model list was chosen after H was scored, so the intervals are descriptive, not tests.",
    "Noisy dewasa labels: a blind check found that only 6 of 45 dewasa-tagged images fit the codebook. The test part has 110 dewasa images, the validation part 62.",
    "PE-Core squashes 16:9 frames to a square through its own preprocessing.",
    "No random transforms in either arm, for LoRA as for H's T4.",
    "MobileNetV3 depthwise convolutions are not adapted (15 of 62 convs).",
    "On PE-Core the fused qkv projection gets one low-rank update for q, k and v together.",
    "PE-Core B-16 and L-14-336 have no full fine-tune counterpart.",
    "PE-Core L-14-336 was added after the experiment plan was fixed (2026-12-02) and trained one config per arm, transferred from the B-16 validation results, so it had no grid of its own.",
    "The figure palette uses the default validated categorical slots; the palette validator could not be run (no Node.js on this PC).",
]


def f3(value):
    return f"{value:.3f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def params(value):
    return "" if pd.isna(value) else f"{int(value):,}"


def name(backbone):
    return LABELS.get(backbone, "LinearSVC")


def main():
    summary = pd.read_csv(RESULTS_L / "test_summary.csv")
    diffs = pd.read_csv(RESULTS_L / "bootstrap_diffs.csv")
    validation = pd.read_csv(RESULTS_L / "validation_summary.csv")
    selection = read_json(RESULTS_L / "selection.json")["runs"]
    opening = read_json(RESULTS_L / "test_opening.json")
    summary["_b"] = summary.backbone.map({b: i for i, b in enumerate((*BACKBONES, "linear_svc"))})
    summary["_m"] = summary.method.map(METHOD_ORDER)
    summary = summary.sort_values(["arm", "_b", "_m"], ascending=[False, True, True])

    test_rows = [[name(r.backbone), r.method, r.arm, params(r.trainable_params), f3(r.val_macro_f1),
                  f3(r.test_accuracy), f"{f3(r.test_macro_f1)} [{f3(r.test_macro_f1_lo)}, {f3(r.test_macro_f1_hi)}]",
                  f3(r.f1_anak), f3(r.f1_remaja), f3(r.f1_dewasa)] for r in summary.itertuples()]
    diff_rows = [[r.comparison.replace("_", " "), r.run_a, r.run_b, f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]"]
                 for r in diffs.itertuples()]
    val_rows = [[name(r.backbone), r.arm, r.r, f"{r.lr:g}", f3(r.val_macro_f1), r.best_epoch, r.epochs_run,
                 f"{r.minutes:.1f}", f"{r.peak_vram_gb:.2f}", "yes" if r.chosen else ""]
                for r in validation.itertuples()]
    best = max(selection, key=lambda e: e["val_macro_f1"])
    best_test = summary.set_index("run").loc[best["run"]]
    hours = validation.groupby("backbone").minutes.sum().reindex(BACKBONES) / 60
    epoch0 = sum(e["best_epoch"] == 0 for e in selection)
    large = GRIDS["pe_core_l14_336"]

    text = f"""# Experiment L Summary: LoRA Fine-Tuning on the Experiment H Split

## Setup

- Data: the Experiment H split (train 4,768, validation 795, test 1,392 images, 391 test games), arms none and aug (plus 754 saved dewasa copies), no random transforms.
- Model: each backbone frozen, LoRA (alpha 2r, dropout 0.1) on the PE-Core qkv projections or the CNN groups-1 convolutions, and a linear head warm-started from the H frozen head, so epoch 0 equals H's frozen model.
- Grids: PE-Core B-16 r {{8, 16}} x lr {{1e-4, 3e-4}}, 8 epochs, patience 3; PE-Core L-14-336 (addendum) r {large['r'][0]}, lr {large['lr'][0]:g}, 8 epochs, patience 3; CNNs r 16 x lr {{3e-4, 1e-3}}, 25 epochs, patience 5. AdamW, weight decay 1e-4, effective batch 32, fp16.
- Selection: best validation macro F1 per training (epoch 0 included), then per run (ties in config order). The test set was opened once for L ({opening['time'][:10]}), its second opening overall.
- Statistics: paired bootstrap over the 391 test games, 2,000 resamples, seed 20261123, the same resamples as H.

## Best LoRA Run by Validation Macro F1

`{best['run']}` (r {best['chosen']['r']}, lr {best['chosen']['lr']:g}, best epoch {best['best_epoch']}): validation macro F1 {f3(best['val_macro_f1'])}, test macro F1 {f3(best_test.test_macro_f1)} [{f3(best_test.test_macro_f1_lo)}, {f3(best_test.test_macro_f1_hi)}]. {epoch0} of {len(selection)} runs kept epoch 0 (LoRA did not improve on the frozen head on validation).

## Test Results

{table(["Backbone", "Method", "Arm", "Trainable", "Val F1", "Test acc", "Test macro F1 [95%]", "F1 anak", "F1 remaja", "F1 dewasa"], test_rows)}

## Paired Differences (Test Macro F1)

{table(["Comparison", "Run A", "Run B", "A minus B", "95% interval"], diff_rows)}

## Validation (Every Training)

{table(["Backbone", "Arm", "r", "lr", "Val F1", "Best epoch", "Epochs", "Minutes", "Peak GB", "Chosen"], val_rows)}

## GPU Hours

{table(["Backbone", "Hours"], [[name(b), f"{h:.2f}"] for b, h in hours.items()] + [["Total", f"{hours.sum():.2f}"]])}

## Files

- Classification reports (sklearn layout, test set): `results/lora/classification_reports.txt`.
- Figures in `reports/figures_lora/`: `test_macro_f1.png`, `lora_differences.png`, `params_vs_f1.png`, `per_class_f1_heatmap.png`, `confusion_grid_lora.png` and `confusion/`, `val_curves.png`, `val_per_config.png`, `gpu_minutes_vram.png`.

## Limits

""" + "\n".join(f"- {limit}" for limit in LIMITS) + "\n"
    atomic_write_text(ROOT / "reports" / "lora_summary.md", text)
    print(text)


if __name__ == "__main__":
    main()
