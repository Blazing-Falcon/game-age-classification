"""Read and verify files from the local research snapshot."""

import csv
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from app.config import ConfigError


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8", newline="") as handle:
        return json.load(handle)


def read_rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def snapshot_files(root: Path, manifest: dict[str, Any]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for entry in manifest["files"]:
        name = entry["path"]
        file = (root / name).resolve()
        if name in files or not file.is_relative_to(root):
            raise ConfigError(f"Invalid research manifest path: {name}")
        if not file.is_file():
            raise ConfigError(f"Research snapshot file missing: {name}")
        with file.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise ConfigError(f"Research snapshot SHA-256 mismatch: {name}")
        files[name] = file
    return files
