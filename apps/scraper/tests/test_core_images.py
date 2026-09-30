import io
import random
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw

from app.core.images import (
    analyze_image,
    chunk_layout,
    edition_candidate_pairs,
    hamming,
    mark_within_game_duplicates,
)

BLANK_BELOW = 8.0


def jpeg(image: Image.Image, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def noise(seed: int, size=(600, 338)) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


def scene(seed: int) -> Image.Image:
    """A structured image (shapes on a gradient), closer to a screenshot than pure noise."""
    rng = random.Random(seed)
    image = Image.linear_gradient("L").resize((600, 338)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for _ in range(12):
        x, y = rng.randrange(560), rng.randrange(300)
        color = tuple(rng.randrange(256) for _ in range(3))
        draw.rectangle([x, y, x + rng.randrange(20, 160), y + rng.randrange(20, 120)], fill=color)
    return image


def test_solid_color_is_blank():
    result = analyze_image(jpeg(Image.new("RGB", (600, 338), (30, 30, 30))), BLANK_BELOW)
    assert result.qa_status == "blank"
    assert result.gray_std < BLANK_BELOW
    assert (result.width, result.height) == (600, 338)


def test_noise_is_ok_with_a_16_hex_phash():
    result = analyze_image(jpeg(noise(1)), BLANK_BELOW)
    assert result.qa_status == "ok"
    assert len(result.phash) == 16
    int(result.phash, 16)


def test_truncated_file_is_broken():
    data = jpeg(scene(1))
    result = analyze_image(data[: len(data) // 2], BLANK_BELOW)
    assert result.qa_status == "broken"
    assert result.phash is None
    assert "truncated" in result.error


def test_garbage_bytes_are_broken():
    assert analyze_image(b"not an image", BLANK_BELOW).qa_status == "broken"


def test_slightly_altered_copy_is_a_duplicate_in_game():
    original = scene(7)
    altered = original.copy()
    ImageDraw.Draw(altered).rectangle([0, 0, 12, 12], fill=(255, 0, 0))
    shots = [
        (0, analyze_image(jpeg(original), BLANK_BELOW)),
        (1, analyze_image(jpeg(altered, quality=70), BLANK_BELOW)),
        (2, analyze_image(jpeg(scene(8)), BLANK_BELOW)),
        (3, analyze_image(jpeg(Image.new("RGB", (600, 338))), BLANK_BELOW)),
    ]
    assert hamming(int(shots[0][1].phash, 16), int(shots[1][1].phash, 16)) <= 2

    statuses = mark_within_game_duplicates(
        [(idx, qa.phash, qa.qa_status) for idx, qa in shots], max_distance=2
    )

    assert statuses == {0: "ok", 1: "duplicate_in_game", 2: "ok", 3: "blank"}


def test_the_earlier_screenshot_in_store_order_is_kept():
    statuses = mark_within_game_duplicates(
        [(4, "ffffffffffffffff", "ok"), (2, "fffffffffffffffe", "duplicate_in_game")],
        max_distance=2,
    )
    assert statuses == {2: "ok", 4: "duplicate_in_game"}


def test_chunk_layout_for_distance_4_is_13_13_13_13_12_bits():
    sizes = [mask.bit_length() for _, mask in chunk_layout(4)]
    assert sizes == [13, 13, 13, 13, 12]
    assert sum(sizes) == 64


def brute_force_pairs(hashes, max_distance):
    values = [(appid, int(phash, 16)) for appid, phash in hashes]
    return {
        (min(a, b), max(a, b))
        for (a, x), (b, y) in combinations(values, 2)
        if a != b and hamming(x, y) <= max_distance
    }


def flip_bits(value: int, count: int, rng: random.Random) -> int:
    for bit in rng.sample(range(64), count):
        value ^= 1 << bit
    return value


def test_pigeonhole_buckets_find_exactly_the_brute_force_pairs():
    rng = random.Random(20260930)
    hashes = []
    appid = 1
    while len(hashes) < 2000:
        base = rng.getrandbits(64)
        hashes.append((appid, f"{base:016x}"))
        roll = rng.random()
        if roll < 0.15:  # planted near-duplicate in another game, distance 0 to 4
            hashes.append((appid + 1, f"{flip_bits(base, rng.randint(0, 4), rng):016x}"))
        elif roll < 0.25:  # planted just-too-far copy, distance 5 or 6
            hashes.append((appid + 1, f"{flip_bits(base, rng.randint(5, 6), rng):016x}"))
        elif roll < 0.30:  # same-game near-duplicate must not pair
            hashes.append((appid, f"{flip_bits(base, 1, rng):016x}"))
        appid += 2
    hashes = hashes[:2000]

    expected = brute_force_pairs(hashes, 4)
    found = edition_candidate_pairs(hashes, 4)

    assert len(expected) > 200
    assert found == expected
    for distance in (0, 2, 6):
        assert edition_candidate_pairs(hashes, distance) == brute_force_pairs(hashes, distance)
