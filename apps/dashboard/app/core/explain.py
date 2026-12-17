"""Model-input geometry and mapping of explanation maps back to the screenshot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image

# A wider screenshot would be resized to a huge strip before the crop.
MAX_LETTERBOX_ASPECT = 50


@dataclass(frozen=True)
class Window:
    """Where the resized screenshot lies inside the model input; it may extend past the sides."""

    left: int
    width: int


def letterbox_window(size: tuple[int, int], height: int, width: int) -> Window:
    resized = round(size[0] * height / size[1])
    left = (width - resized) // 2 if resized <= width else -((resized - width) // 2)
    return Window(left, resized)


def letterbox(image: Image.Image, height: int, width: int) -> NDArray[np.uint8]:
    """Resize to `height`, then crop the center or pad with black to `width`."""
    if image.width > MAX_LETTERBOX_ASPECT * image.height:
        raise ValueError("Screenshot is too wide")
    window = letterbox_window(image.size, height, width)
    resized = np.asarray(image.resize((window.width, height), Image.Resampling.BILINEAR))
    if window.left < 0:
        return resized[:, -window.left : width - window.left].copy()
    result = np.zeros((height, width, 3), dtype=np.uint8)
    result[:, window.left : window.left + window.width] = resized
    return result


def to_screenshot(
    array: NDArray[np.float32],
    window: Window,
    size: tuple[int, int],
    resample: Image.Resampling = Image.Resampling.BILINEAR,
) -> NDArray[np.float32]:
    """Undo the model-input geometry; parts of the screenshot the model never saw become NaN."""
    height, width = array.shape
    frame = np.full((height, window.width), np.nan, dtype=np.float32)
    first, last = max(window.left, 0), min(window.left + window.width, width)
    frame[:, first - window.left : last - window.left] = array[:, first:last]
    seen = np.isfinite(frame)
    values = Image.fromarray(np.where(seen, frame, 0).astype(np.float32)).resize(size, resample)
    mask = Image.fromarray(seen).convert("L").resize(size, Image.Resampling.NEAREST)
    return np.where(np.asarray(mask) > 0, np.asarray(values), np.nan)
