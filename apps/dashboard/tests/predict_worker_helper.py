"""Spawn-compatible worker for prediction lifecycle tests."""

import os
from multiprocessing.connection import Connection

import numpy as np

from app.config import PredictConfig
from app.services.predict import BundleManifest, InvalidImage, decode_image


def fake_worker(pipe: Connection, config: PredictConfig, _manifest: BundleManifest) -> None:
    with pipe:
        pipe.send("ready")
        while (images := pipe.recv()) is not None:
            assert all(isinstance(image, bytes) for image in images)
            if b"exit" in images:
                os._exit(1)
            try:
                for image in images:
                    decode_image(image, config.max_image_pixels)
            except InvalidImage as exc:
                pipe.send(exc.reason)
                continue
            embeddings = np.zeros((len(images), 1024), dtype=np.float32)
            embeddings[:, 0] = 1
            pipe.send(embeddings)
