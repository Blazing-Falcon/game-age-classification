"""Seeded random order that stays stable as items are added. Pure: no I/O."""

from __future__ import annotations

import hashlib


def seeded_key(seed: int | str, item_id: int) -> bytes:
    """Sort key for a seeded shuffle. A keyed hash (not a shuffled list) keeps the order the same on
    every run, and new items land at random places without reordering the others."""
    return hashlib.blake2b(f"{seed}:{item_id}".encode(), digest_size=8).digest()
