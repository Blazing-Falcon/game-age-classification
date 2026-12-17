"""Load the local model bundles and serialize CPU inference."""

from __future__ import annotations

import io
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path
from threading import Lock, Timer, current_thread
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StringConstraints,
    Tag,
    TypeAdapter,
    model_validator,
)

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
Commit = Annotated[str, StringConstraints(pattern=r"^(?:[0-9a-f]{7,40}|[0-9a-f]{64})$")]
TrainSplit = Literal["e5", "holdout"]
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
ImageError = Literal["unsupported", "invalid_image", "image_pixels"]
ExplainMethod = Literal["gradcam", "lime"]


class _BundleModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class CreateKwargs(_BundleModel):
    num_classes: int = Field(ge=1024, le=1024)
    global_pool: Literal["map"]


class _Normalization(_BundleModel):
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @model_validator(mode="after")
    def _finite_normalization(self) -> _Normalization:
        if not np.isfinite((*self.mean, *self.std)).all() or min(self.std) <= 0:
            raise ValueError("mean and std must be finite, and std must be positive")
        return self


class Preprocess(_Normalization):
    image_size: int = Field(ge=224, le=224)
    resize_mode: Literal["squash"]
    interpolation: Literal["bilinear", "bicubic"]


class LetterboxPreprocess(_Normalization):
    height: int = Field(ge=224, le=224)
    width: int = Field(ge=400, le=400)
    resize_mode: Literal["letterbox_v1"]
    interpolation: Literal["bilinear"]


class Display(_BundleModel):
    cv_macro_f1: Probability | None = None
    test_macro_f1: Probability | None = None


class ClassifierDisplay(_BundleModel):
    val_macro_f1: Probability | None = None
    test_macro_f1: Probability | None = None


class EmbeddingHeadManifest(_BundleModel):
    kind: Literal["embedding_head"] = "embedding_head"
    train_split: TrainSplit = "e5"
    name: Literal["PE-Core B-16"]
    timm_model: Literal["vit_pe_core_base_patch16_224"]
    create_kwargs: CreateKwargs
    preprocess: Preprocess
    files: dict[
        Literal[
            "visual.safetensors", "head.npz", "rule.json", "parity.csv", "parity_embeddings.npy"
        ],
        Digest,
    ]
    source_commit: Commit
    display: Display

    @property
    def weights(self) -> str:
        return "visual.safetensors"

    @property
    def scores(self) -> dict[str, float]:
        return self.display.model_dump(exclude_none=True)

    @model_validator(mode="after")
    def _required_files(self) -> EmbeddingHeadManifest:
        if {"visual.safetensors", "head.npz"} - self.files.keys():
            raise ValueError("files must include visual.safetensors and head.npz")
        if ("parity.csv" in self.files) != ("parity_embeddings.npy" in self.files):
            raise ValueError("the two parity files must be listed together")
        return self


class ClassifierManifest(_BundleModel):
    kind: Literal["classifier"]
    train_split: TrainSplit
    name: Literal["ResNet-50 fine-tuned"]
    architecture: Literal["torchvision_resnet50_finetune"]
    preprocess: LetterboxPreprocess
    files: dict[Literal["weights.safetensors", "rule.json", "parity.csv"], Digest]
    source_commit: Commit
    display: ClassifierDisplay

    @property
    def weights(self) -> str:
        return "weights.safetensors"

    @property
    def scores(self) -> dict[str, float]:
        # The validation games chose the training epoch, so only the test score is shown.
        return self.display.model_dump(exclude={"val_macro_f1"}, exclude_none=True)

    @model_validator(mode="after")
    def _required_files(self) -> ClassifierManifest:
        if {"weights.safetensors", "rule.json"} - self.files.keys():
            raise ValueError("files must include weights.safetensors and rule.json")
        return self


def _manifest_kind(value: Any) -> str | None:
    # Bundles written before the classifier kind existed have no `kind` key.
    if isinstance(value, dict):
        return value.get("kind", "embedding_head")
    return getattr(value, "kind", None)


BundleManifest = Annotated[
    Annotated[EmbeddingHeadManifest, Tag("embedding_head")]
    | Annotated[ClassifierManifest, Tag("classifier")],
    Discriminator(_manifest_kind),
]
MANIFEST_SCHEMA: TypeAdapter[BundleManifest] = TypeAdapter(BundleManifest)


@dataclass(frozen=True)
class Bundle:
    key: str
    directory: Path
    manifest: BundleManifest
    rule: Rule
    head: Head | None = None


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


@dataclass(frozen=True)
class Explanation:
    """One transparent PNG overlay per age group, in the screenshot's aspect ratio."""

    probabilities: FloatArray
    overlays: tuple[bytes, ...]


class VisionModel(Protocol):
    def infer(self, images: Iterable[Image.Image]) -> FloatArray:
        """Return embeddings for a bundle with a head, otherwise class probabilities."""
        ...

    def explain(self, image: Image.Image, method: ExplainMethod) -> Explanation: ...


InferTask = tuple[Literal["infer"], list[bytes]]
ExplainTask = tuple[Literal["explain"], bytes, ExplainMethod]


class ModelWorker:
    """Own the single model process; every bundle shares it under one lock."""

    def __init__(
        self, config: PredictConfig, target: Callable[[Connection, PredictConfig, Bundle], None]
    ) -> None:
        self.lock = Lock()
        self._config = config
        self._target = target
        self._key: str | None = None
        self._worker: tuple[BaseProcess, Connection] | None = None
        self._timer: Timer | None = None
        self._last_prediction = 0.0

    @property
    def pid(self) -> int | None:
        return self._worker[0].pid if self._worker else None

    def run(self, bundle: Bundle, task: InferTask | ExplainTask) -> Any:
        """Switch to the bundle's model if needed and run one task. The caller holds the lock."""
        try:
            if self._worker is None or self._key != bundle.key or not self._worker[0].is_alive():
                self._stop()
                pipe = self._start(bundle)
            else:
                _, pipe = self._worker
            pipe.send(task)
            response: FloatArray | Explanation | ImageError = pipe.recv()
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
        with self.lock:
            self._stop()

    def _start(self, bundle: Bundle) -> Connection:
        context = get_context("spawn")
        parent, child = context.Pipe()
        with child:
            process = context.Process(target=self._target, args=(child, self._config, bundle))
            try:
                process.start()
            except OSError:
                parent.close()
                raise
        self._worker = process, parent
        self._key = bundle.key
        parent.recv()
        return parent

    def _start_timer(self, delay: float) -> None:
        self._timer = Timer(delay, self._unload_if_idle)
        self._timer.daemon = True
        self._timer.start()

    def _unload_if_idle(self) -> None:
        with self.lock:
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
    probabilities: FloatArray
    mean: FloatArray
    group: AgeGroup
    seconds: float
    embeddings: FloatArray | None = None


@dataclass(frozen=True)
class Predictor:
    """One selectable model. `model` is in-process for scripts and the shared worker for the web."""

    config: PredictConfig
    bundle: Bundle
    model: VisionModel | ModelWorker
    lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    @property
    def manifest(self) -> BundleManifest:
        return self.bundle.manifest

    @property
    def rule(self) -> Rule:
        return self.bundle.rule

    @contextmanager
    def _locked(self) -> Iterator[None]:
        if not self.lock.acquire(timeout=self.config.lock_wait_s):
            raise InferenceBusy
        try:
            yield
        finally:
            self.lock.release()

    def predict(self, screenshots: Iterable[bytes | bytearray]) -> Prediction:
        with self._locked():
            started = perf_counter()
            if isinstance(self.model, ModelWorker):
                output = self.model.run(
                    self.bundle, ("infer", [bytes(data) for data in screenshots])
                )
            else:
                output = self.model.infer(
                    decode_image(data, self.config.max_image_pixels) for data in screenshots
                )
            head = self.bundle.head
            probabilities = head.probabilities(output) if head else output
            return Prediction(
                probabilities=probabilities,
                mean=probabilities.mean(axis=0),
                group=game_group(probabilities, self.rule),
                seconds=perf_counter() - started,
                embeddings=output if head else None,
            )

    def explain(self, screenshot: bytes | bytearray, method: ExplainMethod) -> Explanation:
        with self._locked():
            if isinstance(self.model, ModelWorker):
                return self.model.run(self.bundle, ("explain", bytes(screenshot), method))
            return self.model.explain(
                decode_image(screenshot, self.config.max_image_pixels), method
            )

    def close(self) -> None:
        if isinstance(self.model, ModelWorker):
            self.model.close()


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


def load_bundle(directory: Path) -> Bundle:
    manifest = MANIFEST_SCHEMA.validate_json((directory / "manifest.json").read_bytes())
    for name, expected in manifest.files.items():
        if not (directory / name).is_file():
            raise BundleError(f"Missing bundle file: {name}")
        if sha256(directory / name) != expected:
            raise BundleError(f"SHA-256 mismatch for {name}")
    return Bundle(
        key=directory.name,
        directory=directory,
        manifest=manifest,
        rule=(
            RULE_SCHEMA.validate_json((directory / "rule.json").read_bytes())
            if "rule.json" in manifest.files
            else DEFAULT_RULE
        ),
        head=(
            _load_head(directory / "head.npz", manifest.create_kwargs.num_classes)
            if isinstance(manifest, EmbeddingHeadManifest)
            else None
        ),
    )


def load_predictors(config: PredictConfig) -> dict[str, Predictor]:
    """Return the available models by key, the default first. They share one model process."""
    Image.MAX_IMAGE_PIXELS = config.max_image_pixels
    bundles = [load_bundle(path) for path in config.bundles if path.exists()]
    if not bundles:
        return {}

    from app.services.predict_worker import worker_main

    worker = ModelWorker(config, worker_main)
    return {bundle.key: Predictor(config, bundle, worker, worker.lock) for bundle in bundles}


def load_in_process(config: PredictConfig, directory: Path) -> Predictor:
    """Load one model into this process, for scripts and checks."""
    from app.services.predict_worker import build_model

    Image.MAX_IMAGE_PIXELS = config.max_image_pixels
    bundle = load_bundle(directory)
    return Predictor(config, bundle, build_model(config, bundle))
