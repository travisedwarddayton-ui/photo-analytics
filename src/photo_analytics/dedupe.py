from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image

from .lancedb_io import stable_id
from . import config


def phash_bytes(path: str | Path) -> bytes | None:
    try:
        with Image.open(path) as im:
            h = imagehash.phash(im)
    except Exception:
        return None
    return h.hash.tobytes()


def hamming(a: bytes, b: bytes) -> int:
    return bin(int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).count("1")


def group_near_duplicates(items: list[tuple[str, bytes]],
                          threshold: int = config.PHASH_HAMMING_THRESHOLD) -> dict[str, str]:
    """items: list of (photo_id, phash_bytes). Returns photo_id -> group_id."""
    buckets: dict[int, list[tuple[str, bytes]]] = defaultdict(list)
    for pid, h in items:
        if h is None:
            continue
        key = int.from_bytes(h, "big") >> (64 - 12)
        buckets[key].append((pid, h))

    parent: dict[str, str] = {pid: pid for pid, _ in items if _ is not None}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for key, members in buckets.items():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                if hamming(members[i][1], members[j][1]) <= threshold:
                    union(members[i][0], members[j][0])

    groups: dict[str, list[str]] = defaultdict(list)
    for pid in parent:
        groups[find(pid)].append(pid)

    out: dict[str, str] = {}
    for root, members in groups.items():
        if len(members) > 1:
            gid = stable_id("dup", root)
            for m in members:
                out[m] = gid
    return out
