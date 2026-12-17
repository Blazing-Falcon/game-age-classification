"""Grad-CAM and LIME maps for one screenshot, computed inside the model process."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from app.config import LimeConfig
from app.core.explain import to_screenshot
from app.core.labels import AGE_GROUPS
from app.services.predict import ExplainMethod, Explanation

if TYPE_CHECKING:
    from app.services.predict_worker import TorchModel

FloatMap = NDArray[np.float32]
OVERLAY_SIDE = 800
SUPPORTS = (26, 152, 80)
OPPOSES = (215, 48, 39)


@dataclass(frozen=True)
class LimeResult:
    segments: NDArray[np.int64]
    weights: FloatMap  # one row per age group, one column per superpixel
    probabilities: NDArray[np.floating]

    def map(self, group: int, top_k: int | None = None) -> FloatMap:
        weights = self.weights[group]
        if top_k is not None and top_k < len(weights):
            weakest = np.argsort(np.abs(weights), kind="stable")[:-top_k]
            weights = weights.copy()
            weights[weakest] = 0
        return weights[self.segments]


def gradcam_maps(model: TorchModel, frame: NDArray[np.uint8]) -> FloatMap:
    """One map per age group at model-input size, each scaled to 0 to 1."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    targets = [ClassifierOutputTarget(index) for index in range(len(AGE_GROUPS))]
    batch = model.tensor(np.repeat(frame[None], len(targets), axis=0))
    with GradCAM(model.net, [model.target_layer], reshape_transform=model.reshape) as cam:
        maps = cam(input_tensor=batch, targets=targets)
    model.net.zero_grad(set_to_none=True)
    return maps


def lime_result(model: TorchModel, frame: NDArray[np.uint8], config: LimeConfig) -> LimeResult:
    from lime import lime_image
    from skimage.segmentation import slic

    # LIME always draws a progress bar on stderr.
    lime_image.tqdm = iter
    explanation = lime_image.LimeImageExplainer(random_state=config.random_state).explain_instance(
        frame,
        model.probabilities,
        labels=tuple(range(len(AGE_GROUPS))),
        top_labels=None,
        num_samples=config.num_samples,
        batch_size=config.batch_size,
        segmentation_fn=lambda image: slic(image, n_segments=config.n_segments, start_label=0),
    )
    segments = explanation.segments
    weights = np.zeros((len(AGE_GROUPS), int(segments.max()) + 1), dtype=np.float32)
    for group in range(len(AGE_GROUPS)):
        for segment, weight in explanation.local_exp[group]:
            weights[group, segment] = weight
    return LimeResult(segments, weights, model.probabilities(frame[None])[0])


def _png(rgb: NDArray[np.uint8], alpha: NDArray[np.floating]) -> bytes:
    output = io.BytesIO()
    channel = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack((rgb, channel))).save(output, format="PNG")
    return output.getvalue()


def gradcam_overlay(values: FloatMap) -> bytes:
    import cv2

    seen = np.isfinite(values)
    levels = np.where(seen, np.clip(values, 0, 1) * 255, 0).astype(np.uint8)
    colors = cv2.cvtColor(cv2.applyColorMap(levels, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return _png(colors, seen.astype(np.float32))


def lime_overlay(values: FloatMap) -> bytes:
    values = np.nan_to_num(values)
    peak = np.abs(values).max()
    colors = np.where(values[..., None] > 0, SUPPORTS, OPPOSES).astype(np.uint8)
    # The weakest superpixel shown stays visible next to the strongest one.
    strength = 0.35 + 0.65 * np.abs(values) / peak if peak > 0 else np.zeros_like(values)
    return _png(colors, np.where(values != 0, strength, 0))


def explain(model: TorchModel, image: Image.Image, method: ExplainMethod) -> Explanation:
    frame = model.read(image)
    window = model.window(image.size)
    scale = min(1, OVERLAY_SIDE / max(image.size))
    size = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    if method == "gradcam":
        maps = gradcam_maps(model, frame)
        overlays = [gradcam_overlay(to_screenshot(values, window, size)) for values in maps]
        probabilities = model.probabilities(frame[None])[0]
    else:
        config = model.config.lime
        result = lime_result(model, frame, config)
        probabilities = result.probabilities
        overlays = [
            lime_overlay(
                to_screenshot(
                    result.map(group, config.top_k), window, size, Image.Resampling.NEAREST
                )
            )
            for group in range(len(AGE_GROUPS))
        ]
    return Explanation(probabilities, tuple(overlays))
