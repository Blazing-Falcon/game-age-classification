"""Build and run the image model outside the web process."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING

from PIL import Image

from app.config import PredictConfig
from app.core.predict import FloatArray
from app.services.predict import BundleError, BundleManifest, ImageError, InvalidImage, decode_image

if TYPE_CHECKING:
    from torch.nn import Module
    from torchvision.transforms import Compose


@dataclass(frozen=True)
class TorchEmbedder:
    model: Module
    transform: Compose

    def embed(self, images: Iterable[Image.Image]) -> FloatArray:
        import torch
        from torch.nn.functional import normalize

        with torch.inference_mode():
            tensors = []
            for image in images:
                try:
                    tensors.append(self.transform(image))
                except (OSError, RuntimeError, ValueError):
                    raise InvalidImage("invalid_image") from None
            return normalize(self.model(torch.stack(tensors)), dim=1).numpy()


def build_embedder(config: PredictConfig, manifest: BundleManifest) -> TorchEmbedder:
    import timm
    import torch
    from open_clip import image_transform
    from safetensors.torch import load_file

    torch.set_num_threads(config.threads)
    model = timm.create_model(
        manifest.timm_model, pretrained=False, device="meta", **manifest.create_kwargs.model_dump()
    )
    model.load_state_dict(
        load_file(config.bundle_dir / "visual.safetensors"), strict=True, assign=True
    )
    # The rotary position buffers are computed from the patch grid and omitted from the checkpoint.
    model.rope.to_empty(device="cpu")
    model.rope.init_non_persistent_buffers()
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise BundleError("Model has tensors that the checkpoint did not fill")
    model.float().eval()
    transform = image_transform(is_train=False, **manifest.preprocess.model_dump())
    return TorchEmbedder(model, transform)


def worker_main(pipe: Connection, config: PredictConfig, manifest: BundleManifest) -> None:
    with pipe:
        Image.MAX_IMAGE_PIXELS = config.max_image_pixels
        embedder = build_embedder(config, manifest)
        try:
            pipe.send("ready")
            while (images := pipe.recv()) is not None:
                result: FloatArray | ImageError
                try:
                    result = embedder.embed(
                        decode_image(image, config.max_image_pixels) for image in images
                    )
                except InvalidImage as exc:
                    result = exc.reason
                pipe.send(result)
        except (EOFError, OSError):
            return
