"""Load the local vision bundle and serialize CPU inference."""

from __future__ import annotations

import io
import warnings
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path
from threading import Lock, Timer, current_thread
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Annotated, Literal, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.config import AgeGroup, PredictConfig
from app.core.labels import AGE_GROUPS
from app.core.predict import (
    DEFAULT_RULE,
    RULE_SCHEMA,
    FloatArray,
    Head,
    Probability,
    Rule,
    game_group,
)

if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from multiprocessing.process import BaseProcess

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
FileName = Literal[
    "visual.safetensors", "head.npz", "rule.json", "parity.csv", "parity_embeddings.npy"
]
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
ImageError = Literal["unsupported", "invalid_image", "image_pixels"]


class _BundleModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class CreateKwargs(_BundleModel):
    num_classes: int = Field(ge=1024, le=1024)
    global_pool: Literal["map"]


class Preprocess(_BundleModel):
    image_size: int = Field(ge=224, le=224)
    resize_mode: Literal["squash", "shortest", "longest"]
    interpolation: Literal["bilinear", "bicubic"]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @model_validator(mode="after")
    def _finite_normalization(self) -> Preprocess:
        if not np.isfinite((*self.mean, *self.std)).all() or min(self.std) <= 0:
            raise ValueError("mean and std must be finite, and std must be positive")
        return self


class Display(_BundleModel):
    cv_macro_f1: Probability | None = None
    test_macro_f1: Probability | None = None


class BundleManifest(_BundleModel):
    name: Literal["PE-Core B-16"]
    timm_model: Literal["vit_pe_core_base_patch16_224"]
    create_kwargs: CreateKwargs
    preprocess: Preprocess
    files: dict[FileName, Digest]
    source_commit: str = Field(pattern=r"^(?:[0-9a-f]{7,40}|[0-9a-f]{64})$")
    display: Display

    @model_validator(mode="after")
    def _required_files(self) -> BundleManifest:
        required = {"visual.safetensors", "head.npz"}
        if required - self.files.keys():
            raise ValueError("files must include visual.safetensors and head.npz")
        if ("parity.csv" in self.files) != ("parity_embeddings.npy" in self.files):
            raise ValueError("the two parity files must be listed together")
        return self


class BundleError(RuntimeError):
    pass


class InferenceBusy(Exception):
    def __init__(self, reason: Literal["busy", "worker_unavailable"] = "busy") -> None:
        super().__init__(reason)
        self.reason = reason


class InvalidImage(Exception):
    def __init__(self, reason: ImageError) -> None:
        super().__init__(reason)
        self.reason = reason


class Embedder(Protocol):
    def embed(self, images: Iterable[Image.Image]) -> FloatArray: ...


class WorkerEmbedder:
    """Own the process and pipe under the predictor's lock."""

    def __init__(
        self,
        config: PredictConfig,
        manifest: BundleManifest,
        lock: Lock,
        target: Callable[[Connection, PredictConfig, BundleManifest], None],
    ) -> None:
        self._config = config
        self._manifest = manifest
        self._lock = lock
        self._target = target
        self._worker: tuple[BaseProcess, Connection] | None = None
        self._timer: Timer | None = None
        self._last_prediction = 0.0

    def embed(self, images: Iterable[bytes | bytearray]) -> FloatArray:
        try:
            if self._worker is None or not self._worker[0].is_alive():
                self._stop()
                pipe = self._start()
            else:
                _, pipe = self._worker
            pipe.send([bytes(image) for image in images])
            response: FloatArray | ImageError = pipe.recv()
        except (EOFError, OSError):
            self._stop()
            raise InferenceBusy("worker_unavailable") from None

        self._last_prediction = monotonic()
        if self._timer is None:
            self._start_timer(self._config.idle_unload_s)
        if isinstance(response, str):
            raise InvalidImage(response)
        return response

    def close(self) -> None:
        with self._lock:
            self._stop()

    def _start(self) -> Connection:
        context = get_context("spawn")
        parent, child = context.Pipe()
        with child:
            process = context.Process(
                target=self._target, args=(child, self._config, self._manifest)
            )
            try:
                process.start()
            except OSError:
                parent.close()
                raise
        self._worker = process, parent
        parent.recv()
        return parent

    def _start_timer(self, delay: float) -> None:
        self._timer = Timer(delay, self._unload_if_idle)
        self._timer.daemon = True
        self._timer.start()

    def _unload_if_idle(self) -> None:
        with self._lock:
            if self._timer is current_thread():
                remaining = self._config.idle_unload_s - (monotonic() - self._last_prediction)
                if remaining > 0:
                    self._start_timer(remaining)
                else:
                    self._stop()

    def _stop(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._worker is not None:
            process, pipe = self._worker
            with pipe, suppress(OSError):
                pipe.send(None)
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()
            self._worker = None


@dataclass(frozen=True)
class Prediction:
    embeddings: FloatArray
    probabilities: FloatArray
    mean: FloatArray
    group: AgeGroup
    seconds: float


@dataclass(frozen=True)
class Predictor:
    config: PredictConfig
    manifest: BundleManifest
    embedder: Embedder | WorkerEmbedder
    head: Head
    rule: Rule
    lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    def predict(self, screenshots: Iterable[bytes | bytearray]) -> Prediction:
        if not self.lock.acquire(timeout=self.config.lock_wait_s):
            raise InferenceBusy
        try:
            started = perf_counter()
            if isinstance(self.embedder, WorkerEmbedder):
                embeddings = self.embedder.embed(screenshots)
            else:
                embeddings = self.embedder.embed(
                    decode_image(data, self.config.max_image_pixels) for data in screenshots
                )
            probabilities = self.head.probabilities(embeddings)
            mean = probabilities.mean(axis=0)
            group = game_group(probabilities, self.rule)
            return Prediction(embeddings, probabilities, mean, group, perf_counter() - started)
        finally:
            self.lock.release()

    def close(self) -> None:
        if isinstance(self.embedder, WorkerEmbedder):
            self.embedder.close()


def decode_image(data: bytes | bytearray, max_pixels: int) -> Image.Image:
    try:
        with (
            warnings.catch_warnings(action="error", category=Image.DecompressionBombWarning),
            Image.open(io.BytesIO(data), formats=IMAGE_FORMATS) as image,
        ):
            if image.width * image.height > max_pixels:
                raise InvalidImage("image_pixels")
            return image.convert("RGB")
    except UnidentifiedImageError:
        raise InvalidImage("unsupported") from None
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise InvalidImage("image_pixels") from None
    except (OSError, SyntaxError, ValueError):
        raise InvalidImage("invalid_image") from None


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _load_head(path: Path, dimensions: int) -> Head:
    shapes = {
        "scaler_mean": (dimensions,),
        "scaler_scale": (dimensions,),
        "coef": (3, dimensions),
        "intercept": (3,),
    }
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"classes", *shapes}:
            raise BundleError("head.npz must contain classes and the four logistic head arrays")
        if archive["classes"].tolist() != list(AGE_GROUPS):
            raise BundleError("head.npz must list classes in the order anak, remaja, dewasa")
        arrays = {name: archive[name] for name in shapes}
    for name, array in arrays.items():
        if array.shape != shapes[name] or array.dtype.kind != "f" or not np.isfinite(array).all():
            raise BundleError(
                f"head.npz {name} must be finite floating-point values of shape {shapes[name]}"
            )
    if (arrays["scaler_scale"] <= 0).any():
        raise BundleError("head.npz scaler_scale must be positive")
    return Head(**arrays)


def load_predictor(config: PredictConfig, *, in_process: bool = False) -> Predictor | None:
    Image.MAX_IMAGE_PIXELS = config.max_image_pixels
    bundle = config.bundle_dir
    if not bundle.exists():
        return None

    manifest = BundleManifest.model_validate_json((bundle / "manifest.json").read_bytes())
    for name, expected in manifest.files.items():
        if not (bundle / name).is_file():
            raise BundleError(f"Missing bundle file: {name}")
        if sha256(bundle / name) != expected:
            raise BundleError(f"SHA-256 mismatch for {name}")
    head = _load_head(bundle / "head.npz", manifest.create_kwargs.num_classes)
    rule = (
        RULE_SCHEMA.validate_json((bundle / "rule.json").read_bytes())
        if "rule.json" in manifest.files
        else DEFAULT_RULE
    )

    from app.services.predict_worker import build_embedder, worker_main

    lock = Lock()
    embedder = (
        build_embedder(config, manifest)
        if in_process
        else WorkerEmbedder(config, manifest, lock, worker_main)
    )
    return Predictor(config, manifest, embedder, head, rule, lock)
