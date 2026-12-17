"""Deletion masks and summary statistics for checking explanation maps."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]


def deletion_order(scores: FloatArray, tie_break: FloatArray) -> NDArray[np.int64]:
    """Flat pixel indices from the highest score down; `tie_break` orders equal scores."""
    return np.lexsort((-tie_break.ravel(), -scores.ravel()))


def block_noise(
    shape: tuple[int, int], block: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Random scores that are constant inside `block` x `block` squares."""
    rows, columns = (-(-side // block) for side in shape)
    noise = rng.random((rows, columns))
    return np.kron(noise, np.ones((block, block)))[: shape[0], : shape[1]]


def delete_pixels(
    frame: NDArray[np.uint8], order: NDArray[np.int64], fraction: float, color: FloatArray
) -> NDArray[np.uint8]:
    """Paint the first `fraction` of the pixels in `order` with one color."""
    result = frame.reshape(-1, 3).copy()
    result[order[: round(len(order) * fraction)]] = np.rint(color)
    return result.reshape(frame.shape)


def curve_area(fractions: Sequence[float], probabilities: FloatArray) -> FloatArray:
    """Area under the deletion curve divided by its width, so it reads as a mean probability."""
    x = np.asarray(fractions)
    return np.trapezoid(probabilities, x, axis=-1) / (x[-1] - x[0])


def spearman(a: FloatArray, b: FloatArray) -> float | None:
    """Rank correlation, or None when one map is constant."""
    from scipy.stats import spearmanr

    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a.ravel(), b.ravel()).statistic)
