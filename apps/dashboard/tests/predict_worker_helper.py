"""Spawn-compatible worker for prediction lifecycle tests."""

import os
from multiprocessing.connection import Connection

import numpy as np

from app.config import PredictConfig
from app.services.predict import Bundle, Explanation, InvalidImage, decode_image


def fake_worker(pipe: Connection, config: PredictConfig, bundle: Bundle) -> None:
    with pipe:
        pipe.send("ready")
        while (task := pipe.recv()) is not None:
            images = task[1] if task[0] == "infer" else [task[1]]
            assert all(isinstance(image, bytes) for image in images)
            if b"exit" in images:
                os._exit(1)
            try:
                for image in images:
                    decode_image(image, config.max_image_pixels)
            except InvalidImage as exc:
                pipe.send(exc.reason)
                continue
            if task[0] == "explain":
                pipe.send(Explanation(np.array([0.2, 0.7, 0.1]), (b"a", b"b", b"c")))
            elif bundle.head:
                embeddings = np.zeros((len(images), 1024), dtype=np.float32)
                embeddings[:, 0] = 1
                pipe.send(embeddings)
            else:
                pipe.send(np.tile(np.float32([0.25, 0.5, 0.25]), (len(images), 1)))
