"""Calculations for the frozen research results."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import sqrt
from statistics import fmean, stdev, variance

from app.config import Language
from app.core.labels import AGE_GROUPS
from app.core.numbers import format_number

BASELINE = "linear_svc"
CLASSICAL = (BASELINE, "svc_rbf")
CNN = ("t2", "t3")
FINAL = "t5_pe_core_l14_336"
HOLDOUT_FINAL = f"TL__{FINAL}__none"


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class ClassificationReport:
    classes: dict[str, Scores]
    support: dict[str, int]
    accuracy: float
    macro: Scores
    weighted: Scores

    def format(self, language: Language, digits: int) -> str:
        def metric(value: float) -> str:
            return f"{format_number(value, language, digits):>10}"

        def count(value: int) -> str:
            return f"{format_number(value, language, grouped=False):>10}"

        def row(label: str, scores: Scores, support: int) -> str:
            values = (scores.precision, scores.recall, scores.f1)
            return f"{label:>12}" + "".join(map(metric, values)) + count(support)

        total = sum(self.support.values())
        headers = ("precision", "recall", "f1-score", "support")
        return "\n".join(
            [
                " " * 12 + "".join(f"{header:>10}" for header in headers),
                "",
                *(row(group, self.classes[group], self.support[group]) for group in AGE_GROUPS),
                "",
                f"{'accuracy':>12}" + " " * 20 + metric(self.accuracy) + count(total),
                row("macro avg", self.macro, total),
                row("weighted avg", self.weighted, total),
            ]
        )


@dataclass(frozen=True)
class CvFold:
    accuracy: float
    macro: Scores
    classes: dict[str, Scores]
    support: dict[str, int]


@dataclass(frozen=True)
class CvResult:
    model: str
    approach: str
    report: ClassificationReport
    sd: float


@dataclass(frozen=True)
class Comparison:
    difference: float
    t: float
    p: float


def mean_scores(values: Iterable[Scores]) -> Scores:
    scores = list(values)
    return Scores(
        fmean(score.precision for score in scores),
        fmean(score.recall for score in scores),
        fmean(score.f1 for score in scores),
    )


def weighted_scores(classes: dict[str, Scores], support: dict[str, int]) -> Scores:
    weights = [support[group] for group in AGE_GROUPS]
    return Scores(
        fmean((classes[group].precision for group in AGE_GROUPS), weights),
        fmean((classes[group].recall for group in AGE_GROUPS), weights),
        fmean((classes[group].f1 for group in AGE_GROUPS), weights),
    )


def cv_result(model: str, folds: Sequence[CvFold]) -> CvResult:
    if model.removeprefix("aug_").removeprefix("dup_") in CLASSICAL:
        approach = "classical"
    elif model in CNN:
        approach = "cnn"
    elif model.startswith("t4_"):
        approach = "finetune"
    else:
        approach = "frozen"

    report = ClassificationReport(
        classes={group: mean_scores(fold.classes[group] for fold in folds) for group in AGE_GROUPS},
        support={group: sum(fold.support[group] for fold in folds) for group in AGE_GROUPS},
        accuracy=fmean(fold.accuracy for fold in folds),
        macro=mean_scores(fold.macro for fold in folds),
        weighted=mean_scores(weighted_scores(fold.classes, fold.support) for fold in folds),
    )
    return CvResult(model, approach, report, stdev(fold.macro.f1 for fold in folds))


def prediction_report(predictions: Iterable[tuple[str, str]]) -> ClassificationReport:
    counts = Counter(predictions)
    support = {group: sum(counts[group, pred] for pred in AGE_GROUPS) for group in AGE_GROUPS}
    classes = {}
    correct = 0
    for group in AGE_GROUPS:
        tp = counts[group, group]
        predicted = sum(counts[actual, group] for actual in AGE_GROUPS)
        actual = support[group]
        classes[group] = Scores(
            tp / predicted if predicted else 0.0,
            tp / actual if actual else 0.0,
            2 * tp / (predicted + actual) if predicted + actual else 0.0,
        )
        correct += tp
    return ClassificationReport(
        classes,
        support,
        correct / sum(support.values()),
        mean_scores(classes.values()),
        weighted_scores(classes, support),
    )


def corrected_five_fold_t(
    scores: Sequence[float], baseline: Sequence[float], test_train_ratio: float
) -> Comparison:
    differences = [a - b for a, b in zip(scores, baseline, strict=True)]
    difference = fmean(differences)
    t = difference / sqrt((1 / len(differences) + test_train_ratio) * variance(differences))
    # For four degrees of freedom the Student t tail has a closed form.
    x = 4 / (4 + t * t)
    y = sqrt(1 - x)
    p = (x / (1 + y)) ** 2 * (2 + y) / 2
    return Comparison(difference, t, p)
