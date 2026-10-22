"""Annotation rules: tag checks, visual age, agreement statistics, and the re-label pick.
Pure: no I/O."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from app.config import Aspect, VisualAgeRule
from app.core.labels import AGE_GROUPS
from app.core.shuffle import seeded_key

Tags = Mapping[str, str]


class TagError(ValueError):
    """A submitted annotation names an unknown aspect or level."""


def clean_tags(raw: Mapping[str, object], aspects: Mapping[str, Aspect]) -> dict[str, str]:
    """Every aspect with its submitted level, or its default when none was submitted."""
    unknown = sorted(set(raw) - set(aspects))
    if unknown:
        raise TagError(f"unknown aspects: {', '.join(unknown)}")
    tags = {}
    for aspect_id, aspect in aspects.items():
        level = raw.get(aspect_id, aspect.default)
        if level not in aspect.levels:
            raise TagError(f"{aspect_id} has no level {level!r}")
        tags[aspect_id] = str(level)
    return tags


def _matches(tags: Tags, conditions: Mapping[str, Sequence[str]]) -> bool:
    return any(tags.get(aspect) in levels for aspect, levels in conditions.items())


def _matches_all(tags: Tags, conditions: Mapping[str, Sequence[str]]) -> bool:
    return all(tags.get(aspect) in levels for aspect, levels in conditions.items())


def visual_age(tags: Tags, rule: VisualAgeRule) -> str | None:
    """The age group an image's tags point to, or None when the image carries no evidence."""
    if _matches(tags, rule.dewasa) or any(_matches_all(tags, g) for g in rule.dewasa_all_of):
        return "dewasa"
    if _matches(tags, rule.remaja):
        return "remaja"
    if _matches(tags, rule.no_evidence):
        return None
    return "anak"


def oldest(ages: Iterable[str | None]) -> str | None:
    known = [age for age in ages if age]
    return max(known, key=AGE_GROUPS.index) if known else None


def is_younger(age: str, than: str) -> bool:
    return AGE_GROUPS.index(age) < AGE_GROUPS.index(than)


@dataclass(frozen=True)
class Shown:
    aspect: str
    level: str  # the highest level any image shows, in the aspect's level order
    images: int  # images that show the aspect at any level above the default


def shown_aspects(images: Iterable[Tags], aspects: Mapping[str, Aspect]) -> list[Shown]:
    """What a game's images show, one entry per aspect that any image shows, in form order."""
    images = list(images)
    shown = []
    for aspect_id, aspect in aspects.items():
        levels = list(aspect.levels)
        present = [
            level
            for tags in images
            if (level := tags.get(aspect_id, aspect.default)) != aspect.default
            and level in aspect.levels
        ]
        if present:
            shown.append(Shown(aspect_id, max(present, key=levels.index), len(present)))
    return shown


def cohen_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Cohen's kappa for two ratings of the same items; None when it is undefined (no items, or
    both ratings put every item in the same single category)."""
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(first == second for first, second in pairs) / n
    first_counts = Counter(first for first, _ in pairs)
    second_counts = Counter(second for _, second in pairs)
    expected = sum(first_counts[c] * second_counts[c] for c in first_counts) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def mcnemar_p(toward: int, away: int) -> float | None:
    """Exact two-sided McNemar p-value from the two kinds of discordant pairs."""
    n = toward + away
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(toward, away) + 1)) / 2**n
    return min(1.0, 2 * tail)


@dataclass(frozen=True)
class RelabelCandidate:
    appid: int
    after_results_seen: bool


def relabel_picks(
    candidates: Sequence[RelabelCandidate], relabeled: set[int], fraction: float, seed: int
) -> list[int]:
    """Games for the re-label round, in the order they are offered.

    The target is `fraction` of the annotated games, rounded up, and games already re-labeled
    count toward it. The rest follow a seeded random order that puts games annotated before the
    results were first opened ahead of the others, so the round compares the same games before
    and after that moment."""

    def key(candidate: RelabelCandidate) -> tuple[bool, bytes]:
        return candidate.after_results_seen, seeded_key(f"relabel:{seed}", candidate.appid)

    target = math.ceil(fraction * len(candidates))
    done = [c for c in candidates if c.appid in relabeled]
    rest = sorted((c for c in candidates if c.appid not in relabeled), key=key)
    chosen = done + rest[: max(0, target - len(done))]
    return [c.appid for c in sorted(chosen, key=key)]
