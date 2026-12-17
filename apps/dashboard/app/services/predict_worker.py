"""Build and run the image models outside the web process."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from app.config import PredictConfig
from app.core.explain import Window, letterbox, letterbox_window
from app.core.predict import FloatArray
from app.services.predict import (
    Bundle,
    BundleError,
    ClassifierManifest,
    EmbeddingHeadManifest,
    ExplainMethod,
    Explanation,
    ImageError,
    InvalidImage,
    decode_image,
)

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


@dataclass(frozen=True)
class TorchModel:
    """A network from normalized pixels to class logits, with its input geometry."""

    config: PredictConfig
    net: Module
    # What `infer` returns for a batch: embeddings or class probabilities.
    output: Callable[[Tensor], Tensor]
    # The screenshot as the uint8 model input, and where it lies inside that input.
    frame: Callable[[Image.Image], NDArray[np.uint8]]
    window: Callable[[tuple[int, int]], Window]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    target_layer: Module
    # Turns the target layer's token sequence into a feature map; None for a convolution.
    reshape: Callable[[Tensor], Tensor] | None = None

    def tensor(self, frames: NDArray[np.uint8]) -> Tensor:
        import torch

        pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().float().div(255)
        mean, std = (torch.tensor(value).view(3, 1, 1) for value in (self.mean, self.std))
        return pixels.sub(mean).div(std)

    def read(self, image: Image.Image) -> NDArray[np.uint8]:
        try:
            return self.frame(image)
        except (OSError, RuntimeError, ValueError):
            raise InvalidImage("invalid_image") from None

    def probabilities(self, frames: NDArray[np.uint8]) -> FloatArray:
        import torch

        with torch.inference_mode():
            return self.net(self.tensor(frames)).softmax(dim=1).numpy()

    def infer(self, images: Iterable[Image.Image]) -> FloatArray:
        import torch

        frames = np.stack([self.read(image) for image in images])
        with torch.inference_mode():
            return self.output(self.tensor(frames)).numpy()

    def explain(self, image: Image.Image, method: ExplainMethod) -> Explanation:
        from app.services.explain import explain

        return explain(self, image, method)


def _freeze(net: Module, target_layer: Module) -> None:
    """Keep gradients only from the target layer's output on, which is all Grad-CAM reads."""
    net.requires_grad_(False)
    list(target_layer.parameters())[-1].requires_grad_(True)


def build_embedding_head(
    config: PredictConfig, bundle: Bundle, manifest: EmbeddingHeadManifest
) -> TorchModel:
    import timm
    import torch
    from open_clip import image_transform
    from safetensors.torch import load_file
    from torch.nn.functional import normalize

    trunk = timm.create_model(
        manifest.timm_model, pretrained=False, device="meta", **manifest.create_kwargs.model_dump()
    )
    trunk.load_state_dict(load_file(bundle.directory / manifest.weights), strict=True, assign=True)
    # The rotary position buffers are computed from the patch grid and omitted from the checkpoint.
    trunk.rope.to_empty(device="cpu")
    trunk.rope.init_non_persistent_buffers()
    head = bundle.head
    if head is None:
        raise BundleError("An embedding_head bundle needs head.npz")

    class LinearHeadNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = trunk
            for name in ("scaler_mean", "scaler_scale", "coef", "intercept"):
                values = torch.tensor(getattr(head, name), dtype=torch.float32)
                self.register_buffer(name, values)

        def embed(self, x: Tensor) -> Tensor:
            return normalize(self.trunk(x), dim=1)

        def forward(self, x: Tensor) -> Tensor:
            z = (self.embed(x) - self.scaler_mean) / self.scaler_scale
            return z @ self.coef.T + self.intercept

    net = LinearHeadNet()
    # Resize and color conversion only; `TorchModel.tensor` scales and normalizes.
    resize = image_transform(is_train=False, **manifest.preprocess.model_dump()).transforms[:-2]
    size = manifest.preprocess.image_size

    def frame(image: Image.Image) -> NDArray[np.uint8]:
        for step in resize:
            image = step(image)
        return np.array(image)

    def reshape(tokens: Tensor) -> Tensor:
        rows, columns = trunk.patch_embed.grid_size
        patches = tokens[:, trunk.num_prefix_tokens :]
        return patches.reshape(len(tokens), rows, columns, -1).permute(0, 3, 1, 2)

    return TorchModel(
        config=config,
        net=net,
        output=net.embed,
        frame=frame,
        window=lambda _size: Window(0, size),
        mean=manifest.preprocess.mean,
        std=manifest.preprocess.std,
        target_layer=trunk.blocks[-1],
        reshape=reshape,
    )


def build_classifier(
    config: PredictConfig, bundle: Bundle, manifest: ClassifierManifest
) -> TorchModel:
    import torch
    from safetensors.torch import load_file
    from torch import nn
    from torchvision.models import resnet50

    class FineTuneNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Sequential(*list(resnet50(weights=None).children())[:-2])
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(2048, 3)
            )

        def forward(self, x: Tensor) -> Tensor:
            return self.head(self.base(x))

    with torch.device("meta"):
        net = FineTuneNet()
    net.load_state_dict(load_file(bundle.directory / manifest.weights), strict=True, assign=True)
    shape = manifest.preprocess.height, manifest.preprocess.width
    return TorchModel(
        config=config,
        net=net,
        output=lambda x: net(x).softmax(dim=1),
        frame=lambda image: letterbox(image, *shape),
        window=lambda size: letterbox_window(size, *shape),
        mean=manifest.preprocess.mean,
        std=manifest.preprocess.std,
        target_layer=net.base[-1],
    )


def build_model(config: PredictConfig, bundle: Bundle) -> TorchModel:
    import torch

    torch.set_num_threads(config.threads)
    manifest = bundle.manifest
    if isinstance(manifest, ClassifierManifest):
        model = build_classifier(config, bundle, manifest)
    else:
        model = build_embedding_head(config, bundle, manifest)
    if any(t.is_meta for t in (*model.net.parameters(), *model.net.buffers())):
        raise BundleError("Model has tensors that the checkpoint did not fill")
    model.net.float().eval()
    _freeze(model.net, model.target_layer)
    return model


def worker_main(pipe: Connection, config: PredictConfig, bundle: Bundle) -> None:
    with pipe:
        Image.MAX_IMAGE_PIXELS = config.max_image_pixels
        model = build_model(config, bundle)

        def decode(data: bytes) -> Image.Image:
            return decode_image(data, config.max_image_pixels)

        try:
            pipe.send("ready")
            while (task := pipe.recv()) is not None:
                result: FloatArray | Explanation | ImageError
                try:
                    if task[0] == "infer":
                        result = model.infer(decode(data) for data in task[1])
                    else:
                        result = model.explain(decode(task[1]), task[2])
                except InvalidImage as exc:
                    result = exc.reason
                pipe.send(result)
        except (EOFError, OSError):
            return
