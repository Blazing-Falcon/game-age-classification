"""Build Dataset, Classical, CNN, and Experiment H chart data."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from statistics import fmean
from typing import TYPE_CHECKING, Final

from app.config import ConfigError
from app.core.charts import Scale, Span, heat_bin, nice_scale, zoom_scale
from app.core.labels import AGE_GROUPS
from app.core.research import BASELINE, CLASSICAL, CNN, FINAL, CvFold, CvResult
from app.services.research_charts import (
    BACKBONES,
    F1_SCALE,
    BarRow,
    Curves,
    FoldGroup,
    FoldPlot,
    Interval,
    Mark,
    Matrix,
    build_curves,
    cv_matrix,
    fold_plot,
    mark,
    matrix,
    model_scores,
)
from app.services.research_snapshot import read_json, read_rows

if TYPE_CHECKING:
    from pathlib import Path

    from app.services.research import HoldoutScore, HoldoutSplit, SearchConfig

ASPECTS = (
    "weapons",
    "violence",
    "horror",
    "blood",
    "gore",
    "sexual",
    "alcohol",
    "tobacco",
    "gambling",
    "drugs",
    "discrimination",
)
CNN_INPUT: Final = (224, 400, 3)
CNN_CHANNELS: Final = (32, 64, 128, 256)
CNN_CONVOLUTIONS: Final = 2
CNN_KERNEL: Final = 3
CNN_POOL: Final = 2


@dataclass(frozen=True)
class Segment:
    count: int
    share: float
    span: Span
    label_width: int


@dataclass(frozen=True)
class Stack:
    key: str
    total: int
    segments: tuple[Segment, ...]


@dataclass(frozen=True)
class Stacks:
    scale: Scale
    rows: tuple[Stack, ...]


@dataclass(frozen=True)
class DatasetCounts:
    games: int
    target_games: int
    test_games: int
    classes: dict[str, int]
    splits: dict[str, int]

    @property
    def targets(self) -> int:
        return sum(self.classes.values())


@dataclass(frozen=True)
class DatasetCharts:
    app_ids: int
    rated_games: int
    screenshots: int
    per_game: int
    per_adult_train: int
    removals: tuple[tuple[str, int], ...]
    splits: tuple[tuple[str, int, int], ...]
    ratings: Stacks
    fold_shares: Stacks
    aspects: tuple[BarRow, ...]


@dataclass(frozen=True)
class Point:
    series: str
    mark: Mark
    interval: Interval | None = None
    emphasized: bool = False


@dataclass(frozen=True)
class PointRow:
    key: str
    points: tuple[Point, ...]


@dataclass(frozen=True)
class PointGroup:
    key: str
    rows: tuple[PointRow, ...]


@dataclass(frozen=True)
class PointPlot:
    scale: Scale
    groups: tuple[PointGroup, ...]
    reference: Mark | None


@dataclass(frozen=True)
class ClassicalCharts:
    scores: FoldPlot
    classes: tuple[BarRow, ...]
    matrices: tuple[Matrix, ...]
    counts: tuple[BarRow, ...]
    count_scale: Scale
    shares: Stacks
    arms: FoldPlot
    differences: PointPlot
    arm_matrices: tuple[Matrix, ...]


@dataclass(frozen=True)
class Architecture:
    input: tuple[int, int, int]
    blocks: tuple[tuple[int, int, int], ...]
    convolutions: int
    kernel: int
    pool: int
    dropout: float
    width: float
    classes: int


@dataclass(frozen=True)
class CnnCharts:
    architecture: Architecture
    scores: FoldPlot
    classes: tuple[tuple[str, tuple[BarRow, ...]], ...]
    matrices: tuple[Matrix, ...]
    search: FoldPlot
    loss: Curves
    validation: Curves


@dataclass(frozen=True)
class MetricCell:
    value: float
    bin: int


@dataclass(frozen=True)
class MetricRow:
    key: str
    runs: tuple[tuple[str, tuple[MetricCell, ...]], ...]


@dataclass(frozen=True)
class HoldoutCharts:
    splits: Stacks
    scores: PointPlot
    differences: PointPlot
    metrics: tuple[tuple[str, tuple[MetricRow, ...]], ...]
    matrices: tuple[Matrix, ...]
    cnn: Curves
    transfer: Curves
    search: tuple[BarRow, ...]


def stacks(rows: tuple[tuple[str, tuple[int, ...]], ...], *, shares: bool = False) -> Stacks:
    scale = F1_SCALE if shares else nice_scale(0, max(sum(counts) for _, counts in rows) * 1.04)
    result = []
    for key, counts in rows:
        total = sum(counts)
        segments = []
        left = 0
        for count in counts:
            share = count / total
            width = share * 100 if shares else scale.position(count)
            # Allow 8px per digit or separator and 4px padding on each side.
            label_width = 8 * (len(str(count)) + (count >= 1000) + 1)
            segments.append(
                Segment(
                    count,
                    share,
                    Span(left, width),
                    label_width,
                )
            )
            left += width
        result.append(Stack(key, total, tuple(segments)))
    return Stacks(scale, tuple(result))


def dataset_charts(
    files: dict[str, Path],
    folds: dict[str, dict[int, CvFold]],
    e5_support: dict[str, int],
) -> tuple[DatasetCounts, DatasetCharts]:
    games = tuple(read_rows(files["dataset_v2/games_v2.csv"]))
    images = tuple(read_rows(files["dataset_v3/images_v3.csv"]))
    app_ids = read_json(files["dataset_v3/export_20261029/manifest.json"])["counts"]["games_all"]
    ratings = Counter((row["label_v2"], row["label_source"]) for row in games)
    split_by_group = {row["cv_group"]: row["exp1_split"] for row in games}
    if any(split_by_group[row["cv_group"]] != row["exp1_split"] for row in games):
        raise ConfigError("A research CV group appears in both dataset splits")
    games_by_split = Counter(split_by_group[row["cv_group"]] for row in games)
    targets = [row for row in images if row["in_target_v2"] == "1"]
    images_by_split = Counter(row["exp1_split"] for row in targets)
    classes = Counter(row["visual_age_v2"] for row in targets)
    removed = Counter()
    for row in images:
        age = row["visual_age_v2"]
        if not age:
            removed["no_age"] += 1
        elif age in ("remaja", "dewasa") and row["is_gameplay"] == "0":
            removed["not_gameplay"] += 1
        elif age == "anak" and row["game_label_v2"] != "anak":
            removed["age_mismatch"] += 1
    aspects = [(aspect, sum(row[aspect] != "none" for row in images)) for aspect in ASPECTS]
    counts = DatasetCounts(
        sum(count for (label, _), count in ratings.items() if label),
        len({row["appid"] for row in targets}),
        len({row["appid"] for row in targets if row["exp1_split"] == "test"}),
        dict(classes),
        dict(images_by_split),
    )
    return counts, DatasetCharts(
        app_ids,
        len(games),
        len(images),
        1 + max(int(row["order_idx"]) for row in images if row["extra"] == "0"),
        1 + max(int(row["order_idx"]) for row in images),
        tuple((key, removed[key]) for key in ("no_age", "not_gameplay", "age_mismatch")),
        tuple(
            (split, games_by_split[split], images_by_split[split]) for split in ("train", "test")
        ),
        stacks(
            tuple(
                (group or "unlabeled", tuple(ratings[group, source] for source in ("PEGI", "ESRB")))
                for group in (*AGE_GROUPS, "")
            )
        ),
        stacks(
            (
                *(
                    (str(index), tuple(fold.support[group] for group in AGE_GROUPS))
                    for index, fold in sorted(folds["t2"].items())
                ),
                ("test", tuple(e5_support[group] for group in AGE_GROUPS)),
            ),
            shares=True,
        ),
        tuple(
            BarRow(aspect, (mark(count / len(images)),), detail=count)
            for aspect, count in sorted(aspects, key=lambda item: -item[1])
        ),
    )


def point_plot(
    groups: tuple[
        tuple[
            str,
            tuple[tuple[str, tuple[tuple[str, float, float | None, float | None, bool], ...]], ...],
        ],
        ...,
    ],
    *,
    zero: bool = False,
    intervals: int = 5,
) -> PointPlot:
    values = [
        value
        for _, rows in groups
        for _, points in rows
        for _, score, lo, hi, _ in points
        for value in (score, lo, hi)
        if value is not None
    ]
    if zero:
        values.append(0)
    scale = zoom_scale(values, intervals)
    return PointPlot(
        scale,
        tuple(
            PointGroup(
                key,
                tuple(
                    PointRow(
                        label,
                        tuple(
                            Point(
                                arm,
                                mark(score, scale),
                                Interval(lo, hi, scale.span(lo, hi))
                                if lo is not None and hi is not None
                                else None,
                                emphasized,
                            )
                            for arm, score, lo, hi, emphasized in values
                        ),
                    )
                    for label, values in rows
                ),
            )
            for key, rows in groups
        ),
        mark(0, scale) if zero else None,
    )


def classical_charts(
    files: dict[str, Path],
    cv: dict[str, CvResult],
    folds: dict[str, dict[int, CvFold]],
    test_predictions: dict[str, tuple[tuple[str, str], ...]],
    augmentation: dict[str, int],
) -> ClassicalCharts:
    baseline = cv[BASELINE].report
    before = tuple(baseline.support[group] for group in AGE_GROUPS)
    after = tuple(
        count + augmentation[group] for group, count in zip(AGE_GROUPS, before, strict=True)
    )
    count_scale = nice_scale(0, max(after) * 1.04)

    cv_matrices = tuple(
        matrix(
            model,
            "cv",
            Counter(
                (row["y_true"], row["y_pred"])
                for row in read_rows(files[f"results/cv/main__{model}.preds.csv"])
            ),
        )
        for model in CLASSICAL
    )
    metrics = (
        ("precision", "dewasa"),
        ("recall", "dewasa"),
        ("f1", "dewasa"),
        ("f1", "remaja"),
        ("f1", "anak"),
    )
    differences = []
    dup_report = cv[f"dup_{BASELINE}"].report
    aug_report = cv[f"aug_{BASELINE}"].report
    for metric, group in metrics:
        start = getattr(baseline.classes[group], metric)
        differences.append(
            (
                f"{metric}_{group}",
                (
                    ("dup", getattr(dup_report.classes[group], metric) - start, None, None, False),
                    ("aug", getattr(aug_report.classes[group], metric) - start, None, None, False),
                ),
            )
        )

    return ClassicalCharts(
        fold_plot(
            (
                (
                    "",
                    tuple(
                        (model, model_scores(folds, model), model == BASELINE)
                        for model in CLASSICAL
                    ),
                ),
            )
        ),
        tuple(
            BarRow(group, tuple(mark(cv[model].report.classes[group].f1) for model in CLASSICAL))
            for group in AGE_GROUPS
        ),
        (
            *cv_matrices,
            *(matrix(model, "test", Counter(test_predictions[model])) for model in CLASSICAL),
        ),
        tuple(
            BarRow(group, (mark(a, count_scale), mark(b, count_scale)))
            for group, a, b in zip(AGE_GROUPS, before, after, strict=True)
        ),
        count_scale,
        stacks((("before", before), ("after", after)), shares=True),
        fold_plot(
            tuple(
                (
                    model,
                    tuple(
                        (
                            arm,
                            model_scores(folds, f"{arm}_{model}" if arm != "v3" else model),
                            False,
                        )
                        for arm in ("v3", "dup", "aug")
                    ),
                )
                for model in CLASSICAL
            )
        ),
        point_plot((("", tuple(differences)),), zero=True),
        (
            replace(cv_matrices[0], strategy="v3"),
            *(
                matrix(
                    BASELINE,
                    arm,
                    Counter(
                        (row["y_true"], row["y_pred"])
                        for row in read_rows(
                            files[f"results/augment/cv/{arm}__{BASELINE}.preds.csv"]
                        )
                    ),
                )
                for arm in ("dup", "aug")
            ),
        ),
    )


def cnn_charts(
    files: dict[str, Path],
    cv: dict[str, CvResult],
    folds: dict[str, dict[int, CvFold]],
    configs: tuple[SearchConfig, ...],
) -> CnnCharts:
    runs = sorted(
        (
            (path, read_json(file))
            for path, file in files.items()
            if path.startswith("results/dl/runs/t2/") and path.endswith("/done.json")
        ),
        key=lambda item: item[1]["fold"],
    )
    cfg = runs[0][1]["cfg"]
    width = cfg["width_mult"]
    architecture = Architecture(
        CNN_INPUT,
        tuple(
            (
                CNN_INPUT[0] // CNN_POOL**index,
                CNN_INPUT[1] // CNN_POOL**index,
                int(channels * width),
            )
            for index, channels in enumerate(CNN_CHANNELS, 1)
        ),
        CNN_CONVOLUTIONS,
        CNN_KERNEL,
        CNN_POOL,
        cfg["dropout"],
        width,
        len(AGE_GROUPS),
    )
    logs = {
        run["fold"]: tuple(read_rows(files[path.removesuffix("done.json") + "log.csv"]))
        for path, run in runs
    }
    panels = {}
    for key, column in (("loss", "train_loss"), ("validation", "val_macro_f1")):
        panels[key] = build_curves(
            (
                (
                    key,
                    tuple(
                        (
                            run["fold"],
                            run["best_epoch"] if key == "validation" else None,
                            tuple(
                                (int(row["epoch"]), float(row[column])) for row in logs[run["fold"]]
                            ),
                        )
                        for _, run in runs
                    ),
                ),
            )
        )
    choices = tuple(read_rows(files["results/dl/t3_choices.csv"]))
    chosen = {
        config.index: tuple(
            int(row["fold"]) for row in choices if int(float(row["choice"])) == config.index
        )
        for config in configs
    }
    search = fold_plot(
        (
            (
                "",
                tuple(
                    (str(config.index), config.inner_folds, bool(chosen[config.index]))
                    for config in configs
                ),
            ),
        ),
        fmean(run["best_val_macro_f1"] for _, run in runs),
    )
    search = replace(
        search,
        groups=(
            FoldGroup(
                "",
                tuple(
                    replace(row, config=config.index, chosen=chosen[config.index])
                    for row, config in zip(search.groups[0].rows, configs, strict=True)
                ),
            ),
        ),
    )
    models = (BASELINE, *CNN)
    return CnnCharts(
        architecture,
        fold_plot(
            (("", tuple((model, model_scores(folds, model), model == "t3") for model in models)),)
        ),
        tuple(
            (
                group,
                tuple(
                    BarRow(model, (mark(cv[model].report.classes[group].f1),), model == "t3")
                    for model in models
                ),
            )
            for group in AGE_GROUPS
        ),
        tuple(
            replace(cv_matrix(cv[model], files[f"results/dl/confusion_{model}.csv"]), strategy="cv")
            for model in CNN
        ),
        search,
        panels["loss"],
        panels["validation"],
    )


def holdout_charts(
    files: dict[str, Path],
    scores: dict[str, dict[str, HoldoutScore]],
    splits: tuple[HoldoutSplit, ...],
    augmentation: dict[str, int],
) -> HoldoutCharts:
    train, val, test = (tuple(split.classes[group] for group in AGE_GROUPS) for split in splits[:3])
    augmented = tuple(
        count + augmentation[group] for group, count in zip(AGE_GROUPS, train, strict=True)
    )
    differences = {
        row["run_a"].split("__")[1]: tuple(float(row[key]) for key in ("diff", "lo", "hi"))
        for row in read_rows(files["results/holdout/bootstrap_diffs.csv"])
        if row["comparison"] == "aug_minus_none"
    }
    truth = {
        row["image_id"]: row["target"]
        for row in read_rows(files["splits/holdout_split.csv"])
        if row["role"] == "test"
    }
    groups = tuple(
        (family, tuple(model for model, arms in scores.items() if arms["none"].family in codes))
        for family, codes in (("C", ("C",)), ("D", ("D", "H")), ("TL", ("TL",)))
    )
    metrics = []
    matrices = []
    for family, models in groups:
        metric_rows = []
        for model in models:
            runs = []
            for arm, result in scores[model].items():
                runs.append(
                    (arm, tuple(MetricCell(value, heat_bin(value)) for value in result.classes))
                )
                rows = read_rows(files[f"results/holdout/test_preds/{result.run}.csv"])
                matrices.append(
                    matrix(
                        model, arm, Counter((truth[row["image_id"]], row["pred"]) for row in rows)
                    )
                )
            metric_rows.append(MetricRow(model, tuple(runs)))
        metrics.append((family, tuple(metric_rows)))

    def validation_runs(model: str, path: str):
        runs = []
        for arm in ("none", "aug"):
            run = read_json(files[f"results/holdout/runs/{scores[model][arm].run}.json"])
            chosen = run["chosen"]["config_id"]
            log = tuple(
                (int(row["epoch"]), float(row["val_macro_f1"]))
                for row in read_rows(files[f"results/holdout/dl_units/{path}/{chosen}/log.csv"])
            )
            runs.append((arm, None, log))
        return tuple(runs)

    search = {}
    for arm in ("none", "aug"):
        run = read_json(files[f"results/holdout/runs/{scores['t3_stock'][arm].run}.json"])
        search[arm] = {
            unit["config"]["config_index"]: unit["val_macro_f1"] for unit in run["configs"]
        }
    return HoldoutCharts(
        stacks((("train", train), ("train_aug", augmented), ("val", val), ("test", test))),
        point_plot(
            tuple(
                (
                    family,
                    tuple(
                        (
                            model,
                            tuple(
                                (
                                    arm,
                                    score.test,
                                    score.lo,
                                    score.hi,
                                    model == FINAL and arm == "none",
                                )
                                for arm, score in scores[model].items()
                            ),
                        )
                        for model in models
                    ),
                )
                for family, models in groups
            ),
            intervals=7,
        ),
        point_plot(
            tuple(
                (
                    family,
                    tuple(
                        (model, (("aug", *differences[model], False),))
                        for model in models
                        if model in differences
                    ),
                )
                for family, models in groups
            ),
            zero=True,
        ),
        tuple(metrics),
        tuple(matrices),
        build_curves((("t2_stock", validation_runs("t2_stock", "t2/stock")),)),
        build_curves(
            tuple((model, validation_runs(f"t4_{model}", f"t4/{model}")) for model in BACKBONES)
        ),
        tuple(
            BarRow(str(index), tuple(mark(search[arm][index]) for arm in ("none", "aug")))
            for index in sorted(search["none"])
        ),
    )
