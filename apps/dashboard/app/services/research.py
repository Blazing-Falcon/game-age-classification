"""Read the pinned research snapshot and assemble the page data at startup."""

import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any

from pydantic import BaseModel, Field, model_validator

from app.config import PROJECT_ROOT, AgeGroup, ConfigError
from app.core.labels import AGE_GROUPS
from app.core.research import (
    BASELINE,
    CLASSICAL,
    FINAL,
    HOLDOUT_FINAL,
    ClassificationReport,
    Comparison,
    CvFold,
    CvResult,
    Scores,
    corrected_five_fold_t,
    cv_result,
    prediction_report,
)
from app.services.research_chart_data import (
    ClassicalCharts,
    CnnCharts,
    DatasetCharts,
    DatasetCounts,
    HoldoutCharts,
    classical_charts,
    cnn_charts,
    dataset_charts,
    holdout_charts,
)
from app.services.research_charts import ResearchCharts, build_charts
from app.services.research_explainability import ExplainabilityPage, load_explainability
from app.services.research_snapshot import read_json, read_rows, snapshot_files

RESEARCH_ROOT = PROJECT_ROOT / "research"
LOCAL_FIGURE_DIR = PROJECT_ROOT / "data/research/figures"
LOCAL_FIGURES = ("augmentasi_contoh.png", "keluaran_filter.png")


@dataclass(frozen=True)
class Figure:
    file: Path
    url: str
    width: int
    height: int


@dataclass(frozen=True)
class AugmentationArm:
    model: str
    mean: float
    comparison: Comparison


@dataclass(frozen=True)
class Augmentation:
    baseline: str
    baseline_mean: float
    arms: dict[str, AugmentationArm]
    minimum_difference: float
    maximum_p: float
    passed: bool


@dataclass(frozen=True)
class SearchConfig:
    index: int
    lr: float
    width_mult: float
    dropout: float
    weight_decay: float
    batch_size: int
    inner_f1: float
    outer_f1: float
    inner_folds: tuple[float, ...]


@dataclass(frozen=True)
class HoldoutSplit:
    role: str
    games: int
    images: int
    classes: dict[str, int]


@dataclass(frozen=True)
class HoldoutScore:
    run: str
    family: str
    validation: float
    test: float
    lo: float
    hi: float
    classes: tuple[float, ...]


Probability = Annotated[float, Field(ge=0, le=1)]


class AgeProbabilities(BaseModel):
    anak: Probability
    remaja: Probability
    dewasa: Probability

    @model_validator(mode="after")
    def check_sum(self) -> "AgeProbabilities":
        if not isclose(sum(self.model_dump().values()), 1.0, abs_tol=1e-6):
            raise ValueError("age probabilities must sum to 1")
        return self


class PredictionExample(BaseModel):
    """per_image is ordered like image_ids, and both use the bundle's original outputs."""

    appid: int
    image_ids: list[int] = Field(min_length=1)
    model: str = Field(min_length=1)
    bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    per_image: list[AgeProbabilities]
    mean: AgeProbabilities
    group: AgeGroup

    @model_validator(mode="after")
    def check_image_count(self) -> "PredictionExample":
        if len(self.image_ids) != len(self.per_image):
            raise ValueError("image_ids and per_image must have the same length")
        return self


@dataclass(frozen=True)
class Research:
    branch: str
    commit: str
    dataset: DatasetCounts
    cv: dict[str, CvResult]
    best_by_approach: tuple[CvResult, ...]
    transfer: tuple[CvResult, ...]
    folds: int
    candidate_count: int
    e5_test: ClassificationReport
    gate: Comparison
    augmentation: Augmentation
    t3_search: tuple[SearchConfig, ...]
    holdout_splits: tuple[HoldoutSplit, ...]
    holdout: dict[str, dict[str, HoldoutScore]]
    holdout_report: ClassificationReport
    prediction_example: PredictionExample | None
    charts: ResearchCharts
    dataset_charts: DatasetCharts
    classical_charts: ClassicalCharts
    cnn_charts: CnnCharts
    holdout_charts: HoldoutCharts
    explainability: ExplainabilityPage


def figure_header(file: Path, url: str) -> Figure:
    with file.open("rb") as handle:
        header = handle.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ConfigError(f"Invalid research figure: {file}")
    width, height = struct.unpack(">II", header[16:24])
    return Figure(file, url, width, height)


def local_figure(name: str) -> Figure | None:
    if name not in LOCAL_FIGURES:
        return None
    directory = LOCAL_FIGURE_DIR.resolve()
    file = (directory / name).resolve()
    if file.is_relative_to(directory) and file.is_file():
        return figure_header(file, f"/research/local-figures/{name}")
    return None


def parse_cv_fold(row: dict[str, str], prefix: str = "") -> CvFold:
    return CvFold(
        float(row[f"{prefix}accuracy"]),
        Scores(
            float(row[f"{prefix}macro_precision"]),
            float(row[f"{prefix}macro_recall"]),
            float(row[f"{prefix}macro_f1"]),
        ),
        {
            group: Scores(
                float(row[f"{prefix}precision_{group}"]),
                float(row[f"{prefix}recall_{group}"]),
                float(row[f"{prefix}f1_{group}"]),
            )
            for group in AGE_GROUPS
        },
        {group: int(row[f"{prefix}support_{group}"]) for group in AGE_GROUPS},
    )


def load_cv(
    deep_path: Path, baseline_path: Path, rbf_path: Path, gate: dict[str, Any]
) -> tuple[dict[str, CvResult], dict[str, dict[int, CvFold]], int]:
    folds: dict[str, dict[int, CvFold]] = defaultdict(dict)
    for row in read_rows(deep_path):
        folds[row["candidate"]][int(row["fold"])] = parse_cv_fold(row, "outer_")
    candidate_count = len(folds)
    baseline_rows = {int(row["fold"]): row for row in read_rows(baseline_path)}
    folds[BASELINE] = {index: parse_cv_fold(row) for index, row in baseline_rows.items()}
    folds["svc_rbf"] = {int(row["fold"]): parse_cv_fold(row) for row in read_rows(rbf_path)}

    if any(set(entries) != set(range(5)) for entries in folds.values()):
        raise ConfigError(
            "Research CV results must have one score per model for each of five folds"
        )
    final, baseline = (
        [entries[index].macro.f1 for index in sorted(entries)]
        for entries in (folds[FINAL], folds[BASELINE])
    )
    ratio = int(baseline_rows[0]["n_test"]) / int(baseline_rows[0]["n_train"])
    comparison = corrected_five_fold_t(final, baseline, ratio)
    if not all(
        isclose(calculated, gate[key])
        for calculated, key in (
            (comparison.difference, "mean_diff"),
            (comparison.t, "t"),
            (comparison.p, "p"),
        )
    ):
        raise ConfigError("Research E5 gate does not match the paired CV scores")

    return (
        {model: cv_result(model, list(entries.values())) for model, entries in folds.items()},
        folds,
        candidate_count,
    )


def load_augmentation(path: Path) -> Augmentation:
    gate = read_json(path)
    rule = re.fullmatch(
        r"aug final model minus v3 final model >= ([\d.]+) and corrected t-test p < ([\d.]+)",
        gate["rule"],
    )
    if rule is None:
        raise ConfigError(f"Invalid research augmentation gate rule: {path}")
    return Augmentation(
        gate["final_models"]["v3"],
        gate["aug"]["v3_mean"],
        {
            arm: AugmentationArm(
                gate["final_models"][arm],
                gate[arm]["mean"],
                Comparison(gate[arm]["mean_diff"], gate[arm]["t"], gate[arm]["p"]),
            )
            for arm in ("aug", "dup")
        },
        float(rule[1]),
        float(rule[2]),
        gate["open_test"],
    )


def load_search(files: dict[str, Path]) -> tuple[SearchConfig, ...]:
    configs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for name, file in files.items():
        if name.startswith("results/dl/runs/t3/stock/") and name.endswith("/done.json"):
            run = read_json(file)
            configs[run["cfg"]["config_index"]].append(run)
    if configs.keys() != set(range(12)) or any(
        {run["fold"] for run in runs} != set(range(5)) for runs in configs.values()
    ):
        raise ConfigError("Research T3 search must have twelve configurations with five folds each")
    results = []
    for index, runs in sorted(configs.items()):
        runs.sort(key=lambda run: run["fold"])
        config = runs[0]["cfg"]
        results.append(
            SearchConfig(
                index,
                config["lr"],
                config["width_mult"],
                config["dropout"],
                config["weight_decay"],
                config["batch_size"],
                fmean(run["best_val_macro_f1"] for run in runs),
                fmean(run["outer"]["macro_f1"] for run in runs),
                tuple(run["best_val_macro_f1"] for run in runs),
            )
        )
    return tuple(results)


def load_holdout(
    summary: Path,
    splits: Path,
    targets: Path,
    predictions: Path,
) -> tuple[dict[str, dict[str, HoldoutScore]], tuple[HoldoutSplit, ...], ClassificationReport]:
    results: dict[str, dict[str, HoldoutScore]] = defaultdict(dict)
    for row in read_rows(summary):
        results[row["model"]][row["arm"]] = HoldoutScore(
            row["run"],
            row["family"],
            float(row["val_macro_f1"]),
            float(row["test_macro_f1"]),
            float(row["test_macro_f1_lo"]),
            float(row["test_macro_f1_hi"]),
            tuple(float(row[f"f1_{group}"]) for group in AGE_GROUPS),
        )
    counts = tuple(
        HoldoutSplit(
            row["role"],
            int(row["games"]),
            int(row["images"]),
            {group: int(row[group]) for group in AGE_GROUPS},
        )
        for row in read_rows(splits)
    )
    truth = {row["image_id"]: row["target"] for row in read_rows(targets) if row["role"] == "test"}
    report = prediction_report(
        (truth[row["image_id"]], row["pred"]) for row in read_rows(predictions)
    )
    return dict(results), counts, report


def load_research() -> Research:
    root = RESEARCH_ROOT.resolve()
    manifest_file = root / "MANIFEST.json"
    if not manifest_file.is_file():
        raise ConfigError(f"Research snapshot manifest missing: {manifest_file}")
    try:
        manifest = read_json(manifest_file)
        files = snapshot_files(root, manifest)

        gate = read_json(files["results/dl/gate.json"])
        cv, folds, candidate_count = load_cv(
            files["results/dl/fold_scores.csv"],
            *(files[f"results/cv/main__{model}.folds.csv"] for model in CLASSICAL),
            gate,
        )
        best = tuple(
            max(
                (result for result in cv.values() if result.approach == approach),
                key=lambda result: result.report.macro.f1,
            )
            for approach in ("classical", "cnn", "finetune", "frozen")
        )
        transfer = sorted(
            (result for result in cv.values() if result.approach in ("finetune", "frozen")),
            key=lambda result: result.report.macro.f1,
            reverse=True,
        )
        transfer.append(cv[BASELINE])
        e5_predictions = tuple(
            (row["true"], row["pred"]) for row in read_rows(files["results/dl/test/preds.csv"])
        )
        e5_test = prediction_report(e5_predictions)
        if not isclose(
            e5_test.macro.f1, read_json(files["results/dl/test/metrics.json"])["macro_f1"]
        ):
            raise ConfigError("Research E5 predictions do not match the recorded test macro F1")

        for arm in ("aug", "dup"):
            for model in CLASSICAL:
                folds[f"{arm}_{model}"] = {
                    int(row["fold"]): parse_cv_fold(row)
                    for row in read_rows(files[f"results/augment/cv/{arm}__{model}.folds.csv"])
                }
        chart_cv = {
            **cv,
            **{
                model: cv_result(model, list(entries.values()))
                for model, entries in folds.items()
                if model not in cv
            },
        }
        test_predictions = {
            model: tuple(
                (row["target"], row["pred"])
                for row in read_rows(files[f"results/test_all_images_predictions{suffix}.csv"])
                if row["status"] == "targeted"
            )
            for model, suffix in ((BASELINE, ""), ("svc_rbf", "_svm_rbf"))
        }
        svm_test = prediction_report(test_predictions[BASELINE])

        holdout, splits, holdout_report = load_holdout(
            files["results/holdout/test_summary.csv"],
            files["results/holdout/split_counts.csv"],
            files["splits/holdout_split.csv"],
            files[f"results/holdout/test_preds/{HOLDOUT_FINAL}.csv"],
        )
        example_file = root / "predict_example.json"
        example = (
            PredictionExample.model_validate(read_json(example_file))
            if example_file.is_file()
            else None
        )

        search = load_search(files)
        dataset, dataset_plots = dataset_charts(files, folds, e5_test.support)

        return Research(
            branch=manifest["branch"],
            commit=manifest["commit"],
            dataset=dataset,
            cv=cv,
            best_by_approach=best,
            transfer=tuple(transfer),
            folds=5,
            candidate_count=candidate_count,
            e5_test=e5_test,
            gate=Comparison(gate["mean_diff"], gate["t"], gate["p"]),
            augmentation=load_augmentation(files["results/augment/gate.json"]),
            t3_search=search,
            holdout_splits=splits,
            holdout=holdout,
            holdout_report=holdout_report,
            prediction_example=example,
            charts=build_charts(
                files, chart_cv, folds, tuple(transfer), e5_test, svm_test, e5_predictions
            ),
            dataset_charts=dataset_plots,
            classical_charts=classical_charts(
                files,
                chart_cv,
                folds,
                test_predictions,
                Counter(row["target"] for row in read_rows(files["results/augment/params.csv"])),
            ),
            cnn_charts=cnn_charts(files, cv, folds, search),
            holdout_charts=holdout_charts(
                files,
                holdout,
                splits,
                Counter(
                    row["target"] for row in read_rows(files["results/holdout/aug_params.csv"])
                ),
            ),
            explainability=load_explainability(files["xai/results.json"]),
        )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ConfigError(f"Cannot load research snapshot at {root}: {exc}") from exc
