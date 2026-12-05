"""Download the dataset screenshots again from the Steam CDN and check them against the stored pHash.

The repository ships metadata only. Each row of an export `images.csv` holds the screenshot URL that
the scraper downloaded (`url_thumb`, 600 px wide) and the pHash of that file. This script fetches the
URLs, writes the files to the path in the `file` column, and reports per image whether the pHash still
matches (Hamming distance at most --max-distance), differs, or the URL no longer answers.

Requires Pillow and ImageHash (`pip install pillow imagehash`).

Examples, run from the repository root:
    python scripts/download_screenshots.py --sample 50
    python scripts/download_screenshots.py --csv experiments/dataset_v3/export_20261029/images.csv \
        --out experiments/dataset_v3
"""

import argparse
import csv
import io
import random
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "game-age-classification screenshot downloader"


def fetch(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def check(row: dict, out: Path, max_distance: int, timeout: float, overwrite: bool) -> tuple[str, int | None]:
    target = out / row["file"]
    try:
        if target.exists() and not overwrite:
            data = target.read_bytes()
        else:
            data = fetch(row["url_thumb"], timeout)
        with Image.open(io.BytesIO(data)) as image:
            distance = imagehash.phash(image.convert("RGB")) - imagehash.hex_to_hash(row["phash"])
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return f"unavailable ({type(exc).__name__})", None
    if distance > max_distance:
        return "phash_differs", distance
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or overwrite:
        target.write_bytes(data)
    return "ok", distance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", type=Path, default=ROOT / "experiments/dataset/images.csv")
    parser.add_argument("--out", type=Path, default=None,
                        help="folder the `file` column is relative to (default: the CSV's folder)")
    parser.add_argument("--sample", type=int, default=0, help="check only N random rows (0: all)")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--max-distance", type=int, default=2, help="largest pHash distance counted as a match")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--overwrite", action="store_true", help="download again even if the file exists")
    parser.add_argument("--report", type=Path, default=None, help="optional CSV with one line per image")
    args = parser.parse_args()

    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.sample:
        rows = random.Random(args.seed).sample(rows, min(args.sample, len(rows)))
    out = args.out or args.csv.parent

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(
            lambda row: check(row, out, args.max_distance, args.timeout, args.overwrite), rows))

    counts: dict[str, int] = {}
    for status, _ in results:
        key = status.split(" ")[0]
        counts[key] = counts.get(key, 0) + 1
    if args.report:
        with args.report.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_id", "appid", "file", "status", "phash_distance"])
            for row, (status, distance) in zip(rows, results, strict=True):
                writer.writerow([row["image_id"], row["appid"], row["file"], status, distance])
    print(f"{len(rows)} images: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0 if counts.get("ok", 0) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
