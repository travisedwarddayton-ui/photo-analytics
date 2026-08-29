"""Synthesize a small Takeout-shaped fixture for sanity-testing.

Creates ~30 photos across a couple of fake albums with sidecar JSON files
matching the Google Takeout schema (photoTakenTime, geoData, description, etc).
No real face content, so face_count will be 0 — that's expected.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("/mnt/projects/dev/photo-analytics/takeout/extracted/Takeout/Google Photos")
ROOT.mkdir(parents=True, exist_ok=True)


def make_photo(path: Path, color: tuple, label: str):
    im = Image.new("RGB", (800, 600), color=color)
    d = ImageDraw.Draw(im)
    d.rectangle([100, 100, 700, 500], outline="white", width=4)
    d.text((150, 150), label, fill="white")
    im.save(path, "JPEG", quality=85)


def make_sidecar(photo_path: Path, taken_at: datetime, lat: float | None, lng: float | None,
                 desc: str, favorite: bool, albums: list[str]):
    sidecar = {
        "title": photo_path.name,
        "description": desc,
        "photoTakenTime": {"timestamp": str(int(taken_at.timestamp())), "formatted": taken_at.isoformat()},
        "geoData": {
            "latitude": lat or 0.0,
            "longitude": lng or 0.0,
            "altitude": 0.0,
        },
        "favorited": favorite,
        "trashed": False,
        "albums": [{"title": a} for a in albums],
    }
    sidecar_path = photo_path.with_suffix(photo_path.suffix + ".json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2))


def main():
    random.seed(42)

    # Trip 1: Lisbon Apr 2023
    lisbon = ROOT / "Photos from 2023"
    lisbon.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        p = lisbon / f"lisbon_{i:03d}.jpg"
        make_photo(p, (200 - i * 8, 100 + i * 6, 80), f"Lisbon {i}")
        ts = datetime(2023, 4, 12, 10, 0, tzinfo=timezone.utc) + timedelta(hours=i)
        make_sidecar(p, ts, 38.7223 + random.uniform(-0.05, 0.05),
                     -9.1393 + random.uniform(-0.05, 0.05),
                     "Lisbon trip", i == 3, ["Lisbon 2023"])

    # Trip 2: Madrid May 2023
    madrid = ROOT / "Photos from 2023"
    for i in range(8):
        p = madrid / f"madrid_{i:03d}.jpg"
        make_photo(p, (80, 200 - i * 6, 200 - i * 4), f"Madrid {i}")
        ts = datetime(2023, 5, 20, 9, 0, tzinfo=timezone.utc) + timedelta(hours=i)
        make_sidecar(p, ts, 40.4168 + random.uniform(-0.05, 0.05),
                     -3.7038 + random.uniform(-0.05, 0.05),
                     "Madrid trip", False, ["Spain 2023"])

    # Some near-duplicates of lisbon_000
    for i in range(3):
        p = lisbon / f"lisbon_000_dup_{i}.jpg"
        # near-identical color
        make_photo(p, (200 + i, 100, 80), "Lisbon 0")
        ts = datetime(2023, 4, 12, 10, 1, tzinfo=timezone.utc) + timedelta(seconds=i * 30)
        make_sidecar(p, ts, 38.7223, -9.1393, "Lisbon dup", False, ["Lisbon 2023"])

    # Home photos, no GPS
    home = ROOT / "Photos from 2024"
    home.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        p = home / f"home_{i:03d}.jpg"
        make_photo(p, (60 + i * 5, 60 + i * 8, 60), f"Home {i}")
        ts = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc) + timedelta(days=i * 10)
        make_sidecar(p, ts, None, None, "", False, [])

    print(f"Fixture created at {ROOT}")
    n = sum(1 for _ in ROOT.rglob("*.jpg"))
    print(f"Total photos: {n}")


if __name__ == "__main__":
    main()
