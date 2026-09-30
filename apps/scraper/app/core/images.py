"""Image QA, within-game duplicates, and duplicate-edition candidates. Pure: no I/O."""

from __future__ import annotations

import io
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations

import imagehash
import numpy as np
from PIL import Image

HASH_BITS = 64  # imagehash.phash with the default 8x8 hash


@dataclass(frozen=True)
class ImageQA:
    qa_status: str  # ok | blank | broken
    width: int | None = None
    height: int | None = None
    gray_std: float | None = None
    phash: str | None = None  # 16 hex characters
    error: str | None = None


def analyze_image(data: bytes, blank_gray_std_below: float) -> ImageQA:
    try:
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")  # forces a full decode, so truncated files fail here
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        return ImageQA(qa_status="broken", error=f"{type(exc).__name__}: {exc}")
    gray_std = float(np.asarray(rgb.convert("L"), dtype=np.float32).std())
    return ImageQA(
        qa_status="blank" if gray_std < blank_gray_std_below else "ok",
        width=rgb.width,
        height=rgb.height,
        gray_std=gray_std,
        phash=str(imagehash.phash(rgb)),
    )


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def mark_within_game_duplicates(
    shots: Iterable[tuple[int, str | None, str]], max_distance: int
) -> dict[int, str]:
    """Given (order_idx, phash, qa_status) for one game's downloaded screenshots, return the
    final qa_status per order_idx. In store order, a screenshot within `max_distance` of an
    earlier kept one becomes `duplicate_in_game`; blank and broken stay as they are."""
    kept: list[int] = []
    result = {}
    for order_idx, phash, status in sorted(shots):
        if status not in ("ok", "duplicate_in_game") or phash is None:
            result[order_idx] = status
            continue
        value = int(phash, 16)
        if any(hamming(value, other) <= max_distance for other in kept):
            result[order_idx] = "duplicate_in_game"
        else:
            kept.append(value)
            result[order_idx] = "ok"
    return result


def chunk_layout(max_distance: int) -> list[tuple[int, int]]:
    """(shift, mask) for max_distance + 1 chunks covering 64 bits, larger chunks first.
    Two hashes within max_distance differ in at most max_distance chunks, so by the
    pigeonhole principle they share at least one identical chunk."""
    n_chunks = max_distance + 1
    base, extra = divmod(HASH_BITS, n_chunks)
    layout = []
    shift = HASH_BITS
    for index in range(n_chunks):
        size = base + (1 if index < extra else 0)
        shift -= size
        layout.append((shift, (1 << size) - 1))
    return layout


def edition_candidate_pairs(
    hashes: Sequence[tuple[int, str]], max_distance: int
) -> set[tuple[int, int]]:
    """Pairs (low appid, high appid) of different games with any two screenshots within
    max_distance, found by comparing only hashes that share a chunk."""
    values = [(appid, int(phash, 16)) for appid, phash in hashes]
    layout = chunk_layout(max_distance)
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (_, value) in enumerate(values):
        for chunk, (shift, mask) in enumerate(layout):
            buckets[(chunk, (value >> shift) & mask)].append(index)

    pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        for i, j in combinations(members, 2):
            appid_a, value_a = values[i]
            appid_b, value_b = values[j]
            if appid_a != appid_b and hamming(value_a, value_b) <= max_distance:
                pairs.add((min(appid_a, appid_b), max(appid_a, appid_b)))
    return pairs
