"""Developer groups, union-find, duplicate-edition groups, and CV groups. Pure: no I/O."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


@lru_cache(maxsize=8)
def _stopword_pattern(stopwords: tuple[str, ...]) -> re.Pattern[str]:
    words = "|".join(re.escape(word.lower()) for word in stopwords)
    return re.compile(rf"\b({words})\b\.?")


def normalize_developer(developers: Sequence[str], appid: int, stopwords: Sequence[str]) -> str:
    """PoC rule: lowercase the first developer, drop company words, collapse punctuation."""
    if not developers or not developers[0]:
        return f"app_{appid}"
    name = _stopword_pattern(tuple(stopwords)).sub("", developers[0].lower())
    name = _NON_ALNUM.sub(" ", name).strip()
    return name or f"app_{appid}"


class UnionFind[T: (int, str)]:
    """Disjoint sets whose root is always the smallest member, so group names are stable."""

    def __init__(self, items: Iterable[T] = ()) -> None:
        self._parent: dict[T, T] = {}
        for item in items:
            self.add(item)

    def add(self, item: T) -> None:
        self._parent.setdefault(item, item)

    def find(self, item: T) -> T:
        self.add(item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: T, b: T) -> T:
        root_a, root_b = self.find(a), self.find(b)
        root, child = (root_a, root_b) if root_a <= root_b else (root_b, root_a)
        self._parent[child] = root
        return root

    def groups(self) -> dict[T, list[T]]:
        members: dict[T, list[T]] = {}
        for item in self._parent:
            members.setdefault(self.find(item), []).append(item)
        return {root: sorted(group) for root, group in members.items()}


@dataclass(frozen=True)
class EditionAssignment:
    edition_group: int  # the representative's app ID
    duplicate_of: int | None  # None for the representative


def edition_groups(
    pairs: Iterable[tuple[int, int]], n_ok: Mapping[int, int]
) -> dict[int, EditionAssignment]:
    """Group games that share near-identical screenshots; keep the one with the most `ok`
    screenshots (then the lowest app ID) as the representative."""
    uf: UnionFind[int] = UnionFind()
    for a, b in pairs:
        uf.union(a, b)
    assignments = {}
    for members in uf.groups().values():
        representative = min(members, key=lambda appid: (-n_ok.get(appid, 0), appid))
        for appid in members:
            assignments[appid] = EditionAssignment(
                edition_group=representative,
                duplicate_of=None if appid == representative else representative,
            )
    return assignments


def cv_groups(
    dev_group: Mapping[int, str], editions: Mapping[int, EditionAssignment]
) -> dict[int, str]:
    """Developer groups merged across duplicate editions; a merged group takes the
    alphabetically first developer group's name."""
    uf: UnionFind[str] = UnionFind(dev_group.values())
    by_edition: dict[int, list[int]] = {}
    for appid, assignment in editions.items():
        by_edition.setdefault(assignment.edition_group, []).append(appid)
    for members in by_edition.values():
        groups = [dev_group[appid] for appid in members if appid in dev_group]
        for group in groups[1:]:
            uf.union(groups[0], group)
    return {appid: uf.find(group) for appid, group in dev_group.items()}
