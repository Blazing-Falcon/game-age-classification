"""Build the research chart data from the verified snapshot."""

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from app.core.charts import Scale, Span, heat_bin, label_fits, linear_scale, nice_scale, zoom_scale
from app.core.labels import AGE_GROUPS
from app.core.research import (
    BASELINE,
    CLASSICAL,
    CNN,
    FINAL,
    ClassificationReport,
    CvFold,
    CvResult,
)

F1_SCALE = linear_scale(0, 1, (0, 0.2, 0.4, 0.6, 0.8, 1))
BACKBONES = ("mobilenet_v3_large", "resnet50", "vgg16")
METRICS = ("macro", *AGE_GROUPS)
AUGMENTED = ("aug_linear_svc", "aug_svc_rbf")
FROZEN_IMAGENET = (*("t1_" + name for name in BACKBONES), "t1_vgg16_fc7")
FINETUNED = tuple("t4_" + name for name in BACKBONES)
FROZEN_IMAGE_TEXT = ("r_clip_vitb16", "t5_pe_core_b16", FINAL)
STAGES = (
    ("classical", (BASELINE,)),
    ("augmentation", AUGMENTED),
    ("fixed_cnn", ("t2",)),
    ("search_cnn", ("t3",)),
    ("imagenet_frozen", FROZEN_IMAGENET),
    ("imagenet_finetuned", FINETUNED),
    ("image_text", FROZEN_IMAGE_TEXT),
)
RANKING_GROUPS = (
    ("classical", CLASSICAL),
    ("augmentation", AUGMENTED),
    ("cnn", CNN),
    ("frozen", (*FROZEN_IMAGENET, *FROZEN_IMAGE_TEXT)),
    ("finetune", FINETUNED),
)


@dataclass(frozen=True)
class Mark:
    value: float
    position: float


@dataclass(frozen=True)
class Interval:
    low: float
    high: float
    span: Span


@dataclass(frozen=True)
class BarRow:
    key: str
    marks: tuple[Mark, ...]
    emphasized: bool = False
    model: str = ""
    detail: float | int | None = None


@dataclass(frozen=True)
class FoldRow:
    key: str
    mean: Mark
    folds: tuple[Mark, ...]
    emphasized: bool
    config: int | None = None
    chosen: tuple[int, ...] = ()


@dataclass(frozen=True)
class FoldGroup:
    key: str
    rows: tuple[FoldRow, ...]


@dataclass(frozen=True)
class FoldPlot:
    scale: Scale
    groups: tuple[FoldGroup, ...]
    reference: Mark | None


def fold_plot(
    groups: tuple[tuple[str, tuple[tuple[str, tuple[float, ...], bool], ...]], ...],
    reference: float | None = None,
) -> FoldPlot:
    values = [value for _, rows in groups for _, scores, _ in rows for value in scores]
    if reference is not None:
        values.append(reference)
    scale = zoom_scale(values)
    return FoldPlot(
        scale,
        tuple(
            FoldGroup(
                key,
                tuple(
                    FoldRow(
                        label,
                        mark(fmean(scores), scale),
                        tuple(mark(score, scale) for score in scores),
                        emphasize,
                    )
                    for label, scores, emphasize in rows
                ),
            )
            for key, rows in groups
        ),
        mark(reference, scale) if reference is not None else None,
    )


def model_scores(folds: dict[str, dict[int, CvFold]], model: str) -> tuple[float, ...]:
    return tuple(fold.macro.f1 for _, fold in sorted(folds[model].items()))


def mark(value: float, scale: Scale = F1_SCALE) -> Mark:
    return Mark(value, scale.position(value))


@dataclass(frozen=True)
class PairRow:
    key: str
    before: Mark
    after: Mark
    difference: float
    span: Span


@dataclass(frozen=True)
class HeatCell:
    count: int
    share: float
    bin: int


@dataclass(frozen=True)
class Matrix:
    model: str
    strategy: str
    rows: tuple[tuple[HeatCell, ...], ...]
    total: int
    correct: int


@dataclass(frozen=True)
class CurvePoint:
    epoch: int
    value: float
    x: float
    y: float


@dataclass(frozen=True)
class Curve:
    key: int | str
    points: tuple[CurvePoint, ...]
    best: CurvePoint | None


@dataclass(frozen=True)
class CurveEpoch:
    epoch: int
    x: float
    values: tuple[float | None, ...]


@dataclass(frozen=True)
class CurvePanel:
    key: str
    curves: tuple[Curve, ...]
    epochs: tuple[CurveEpoch, ...]
    phase_end: float | None
    label: CurvePoint | None
    label_left: bool


@dataclass(frozen=True)
class Curves:
    x: Scale
    y: Scale
    panels: tuple[CurvePanel, ...]
    phase_epochs: int
    best: float


@dataclass(frozen=True)
class ResearchCharts:
    f1_scale: Scale
    stages: tuple[BarRow, ...]
    ranking: FoldPlot
    test_matrix: Matrix
    test_pairs: tuple[PairRow, ...]
    test_scale: Scale
    finetune_pairs: tuple[tuple[str, tuple[PairRow, ...]], ...]
    finetune_scale: Scale
    best_finetune_backbone: str
    best_finetune_gain: PairRow
    cv_matrices: tuple[Matrix, ...]
    curves: Curves


def pairs(scores: tuple[tuple[str, float, float], ...], scale: Scale) -> tuple[PairRow, ...]:
    rows = []
    for key, before, after in scores:
        span = scale.span(before, after)
        rows.append(
            PairRow(
                key,
                Mark(before, scale.position(before)),
                Mark(after, scale.position(after)),
                after - before,
                span,
            )
        )
    return tuple(rows)


def matrix(model: str, strategy: str, counts: dict[tuple[str, str], int]) -> Matrix:
    rows = []
    for true in AGE_GROUPS:
        values = [counts.get((true, pred), 0) for pred in AGE_GROUPS]
        total = sum(values)
        shares = [value / total if total else 0 for value in values]
        rows.append(
            tuple(
                HeatCell(count, share, heat_bin(share))
                for count, share in zip(values, shares, strict=True)
            )
        )
    return Matrix(
        model,
        strategy,
        tuple(rows),
        sum(counts.values()),
        sum(counts.get((group, group), 0) for group in AGE_GROUPS),
    )


def cv_matrix(result: CvResult, path: Path) -> Matrix:
    with path.open(encoding="utf-8", newline="") as handle:
        counts = {
            (row["true"], pred): int(row[pred])
            for row in csv.DictReader(handle)
            for pred in AGE_GROUPS
        }
    return matrix(result.model, result.approach, counts)


def load_curves(files: dict[str, Path]) -> Curves:
    with files["results/dl/t4_choices.csv"].open(encoding="utf-8", newline="") as handle:
        choices = {
            (row["candidate"], int(row["fold"])): float(row["choice"])
            for row in csv.DictReader(handle)
        }
    runs = {}
    for path, file in files.items():
        if path.startswith("results/dl/runs/t4/") and path.endswith("/done.json"):
            run = json.loads(file.read_text(encoding="utf-8"))
            config = run["cfg"]
            key = (f"t4_{config['backbone']}", run["fold"])
            if config["lr"] == choices[key]:
                with files[path.removesuffix("done.json") + "log.csv"].open(
                    encoding="utf-8", newline=""
                ) as handle:
                    log = tuple(
                        (int(row["epoch"]), float(row["val_macro_f1"]), int(row["phase"]))
                        for row in csv.DictReader(handle)
                    )
                runs[key] = (run["best_epoch"], log)

    phase_epochs = max(epoch for _, log in runs.values() for epoch, _, phase in log if phase == 1)
    return build_curves(
        tuple(
            (
                backbone,
                tuple(
                    (fold, best, tuple((epoch, value) for epoch, value, _ in log))
                    for fold in range(5)
                    for best, log in (runs[(f"t4_{backbone}", fold)],)
                ),
            )
            for backbone in BACKBONES
        ),
        phase_epochs,
    )


def build_curves(
    panels: tuple[
        tuple[str, tuple[tuple[int | str, int | None, tuple[tuple[int, float], ...]], ...]], ...
    ],
    phase_epochs: int = 0,
) -> Curves:
    values = [value for _, runs in panels for _, _, log in runs for _, value in log]
    last = max(log[-1][0] for _, runs in panels for _, _, log in runs)
    x = linear_scale(1, last, (1, *range(5, last, 5), last))
    y = nice_scale(min(values), max(values))
    result = []
    for key, runs in panels:
        curves = []
        for series, best, log in runs:
            points = tuple(
                CurvePoint(epoch, value, x.position(epoch), y.position(value, inverted=True))
                for epoch, value in log
            )
            curves.append(Curve(series, points, next((p for p in points if p.epoch == best), None)))
        by_epoch = [{point.epoch: point.value for point in curve.points} for curve in curves]
        epochs = tuple(
            CurveEpoch(epoch, x.position(epoch), tuple(series.get(epoch) for series in by_epoch))
            for epoch in sorted(set().union(*by_epoch))
        )
        label = max(
            (curve.best for curve in curves if curve.best), key=lambda p: p.value, default=None
        )
        # The shortest plot has about 220 pixels available inside its panel.
        label_left = label is not None and not label_fits((100 - label.x) * 2.2, 34)
        result.append(
            CurvePanel(
                key,
                tuple(curves),
                epochs,
                x.position(phase_epochs + 0.5) if phase_epochs else None,
                label,
                label_left,
            )
        )
    return Curves(x, y, tuple(result), phase_epochs, max(values))


def build_charts(
    files: dict[str, Path],
    cv: dict[str, CvResult],
    folds: dict[str, dict[int, CvFold]],
    transfer: tuple[CvResult, ...],
    e5: ClassificationReport,
    svm: ClassificationReport,
    e5_predictions: tuple[tuple[str, str], ...],
) -> ResearchCharts:
    def macro(model: str) -> float:
        return cv[model].report.macro.f1

    stages = []
    for key, models in STAGES:
        winner = max(models, key=macro)
        stages.append(
            BarRow(
                key,
                (mark(macro(winner)), mark(cv[winner].report.classes["dewasa"].f1)),
                winner == FINAL,
                winner,
            )
        )
    ranking = fold_plot(
        tuple(
            (
                key,
                tuple(
                    (
                        model,
                        model_scores(folds, model),
                        model == FINAL,
                    )
                    for model in sorted(models, key=macro, reverse=True)
                ),
            )
            for key, models in sorted(
                RANKING_GROUPS, key=lambda group: max(map(macro, group[1])), reverse=True
            )
        ),
        macro(BASELINE),
    )

    def score(report: ClassificationReport, metric: str) -> float:
        return (report.macro if metric == "macro" else report.classes[metric]).f1

    test_scores = tuple(
        (metric, score(svm, metric), score(e5, metric)) for metric in (*AGE_GROUPS, "macro")
    )
    test_scale = nice_scale(
        min(min(before, after) for _, before, after in test_scores),
        max(max(before, after) for _, before, after in test_scores),
    )
    tune_scores = {
        name: tuple(
            (metric, score(cv[f"t1_{name}"].report, metric), score(cv[f"t4_{name}"].report, metric))
            for metric in METRICS
        )
        for name in BACKBONES
    }
    tune_values = [
        value
        for rows in tune_scores.values()
        for _, before, after in rows
        for value in (before, after)
    ]
    tune_scale = nice_scale(min(tune_values), max(tune_values))
    tune_panels = tuple((name, pairs(rows, tune_scale)) for name, rows in tune_scores.items())
    best_gain = max(tune_panels, key=lambda panel: panel[1][0].difference)

    return ResearchCharts(
        F1_SCALE,
        tuple(stages),
        ranking,
        matrix(FINAL, "frozen", Counter(e5_predictions)),
        pairs(test_scores, test_scale),
        test_scale,
        tune_panels,
        tune_scale,
        best_gain[0],
        best_gain[1][0],
        tuple(
            cv_matrix(result, files[f"results/dl/confusion_{result.model}.csv"])
            for result in transfer
        ),
        load_curves(files),
    )
