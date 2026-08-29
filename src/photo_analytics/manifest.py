from __future__ import annotations

import hashlib
import json
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import piexif
from PIL import Image, ExifTags
import pillow_heif

from . import config
from .lancedb_io import stable_id

pillow_heif.register_heif_opener()


@dataclass
class PhotoRecord:
    id: str
    source_path: str
    takeout_archive: str
    sidecar_filename: str
    taken_at: datetime | None
    lat: float | None
    lng: float | None
    width: int | None
    height: int | None
    camera_make: str | None
    camera_model: str | None
    orientation: int | None
    google_description: str | None
    album_names: list[str]
    is_favorite: bool
    trashed: bool


def unpack_takeout(raw_dir: Path = config.TAKEOUT_RAW,
                   extract_dir: Path = config.TAKEOUT_EXTRACTED) -> list[Path]:
    extracted = []
    for archive in sorted(raw_dir.glob("*.tgz")) + sorted(raw_dir.glob("*.tar.gz")) + sorted(raw_dir.glob("*.zip")):
        marker = extract_dir / f".{archive.name}.done"
        if marker.exists():
            continue
        if archive.suffix == ".zip":
            import zipfile
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(extract_dir)
        else:
            with tarfile.open(archive, "r:gz") as tf:
                tf.extractall(extract_dir)
        marker.write_text(datetime.now(timezone.utc).isoformat())
        extracted.append(archive)
    return extracted


def _sha_path_id(path: Path) -> str:
    return stable_id(str(path.relative_to(config.TAKEOUT_EXTRACTED)))


def _parse_sidecar(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _sidecar_for(photo: Path) -> Path | None:
    candidates = [
        photo.with_suffix(photo.suffix + ".json"),
        photo.with_suffix(photo.suffix + ".supplemental-metadata.json"),
        photo.parent / (photo.name + ".json"),
        photo.parent / (photo.stem + ".json"),
    ]
    for c in candidates:
        if c.exists():
            return c
    matches = list(photo.parent.glob(photo.stem + "*.json"))
    return matches[0] if matches else None


def _exif_taken_at(img: Image.Image) -> datetime | None:
    try:
        exif = img.getexif()
    except Exception:
        return None
    tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    for key in ("DateTimeOriginal", "DateTime", "DateTimeDigitized"):
        s = tag_map.get(key)
        if s and isinstance(s, str):
            for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
                try:
                    return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
    return None


def _exif_camera(img: Image.Image) -> tuple[str | None, str | None, int | None]:
    try:
        exif = img.getexif()
    except Exception:
        return None, None, None
    tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    make = tag_map.get("Make")
    model = tag_map.get("Model")
    orient = tag_map.get("Orientation")
    return (str(make).strip() if make else None,
            str(model).strip() if model else None,
            int(orient) if isinstance(orient, int) else None)


def _walk_photos(extract_dir: Path) -> Iterator[Path]:
    for p in extract_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in config.IMAGE_EXTS:
            yield p


def iter_manifest(extract_dir: Path = config.TAKEOUT_EXTRACTED,
                  archive_hint: str = "") -> Iterator[PhotoRecord]:
    for photo_path in _walk_photos(extract_dir):
        sidecar_path = _sidecar_for(photo_path)
        sidecar = _parse_sidecar(sidecar_path) if sidecar_path else None

        try:
            with Image.open(photo_path) as im:
                width, height = im.size
                exif_taken = _exif_taken_at(im)
                make, model, orient = _exif_camera(im)
        except Exception:
            width = height = None
            exif_taken = None
            make = model = orient = None

        taken_at = None
        lat = lng = None
        google_description = None
        album_names: list[str] = []
        is_favorite = False
        trashed = False

        if sidecar:
            ts = sidecar.get("photoTakenTime", {}).get("timestamp")
            if ts:
                taken_at = datetime.fromtimestamp(int(ts), tz=timezone.utc)
            geo = sidecar.get("geoData") or sidecar.get("geoDataExif") or {}
            if geo.get("latitude") not in (None, 0.0) or geo.get("longitude") not in (None, 0.0):
                lat = float(geo.get("latitude")) if geo.get("latitude") is not None else None
                lng = float(geo.get("longitude")) if geo.get("longitude") is not None else None
            google_description = sidecar.get("description") or None
            is_favorite = bool(sidecar.get("favorited", False))
            trashed = bool(sidecar.get("trashed", False))
            albums_field = sidecar.get("albums") or []
            if isinstance(albums_field, list):
                album_names = [a.get("title", "") for a in albums_field if isinstance(a, dict) and a.get("title")]

        if taken_at is None:
            taken_at = exif_taken

        if taken_at is None:
            for parent in photo_path.parents:
                name = parent.name
                if name.startswith("Photos from "):
                    try:
                        taken_at = datetime(int(name.split()[-1]), 1, 1, tzinfo=timezone.utc)
                    except ValueError:
                        pass
                    if "Albums" not in str(parent.parent):
                        album_names.append(name)
                    break

        if taken_at is None:
            taken_at = datetime.fromtimestamp(photo_path.stat().st_mtime, tz=timezone.utc)

        for parent in photo_path.parents:
            if parent == extract_dir:
                break
            if parent.name and not parent.name.startswith("Photos from "):
                if parent.name not in ("Google Photos", "Takeout") and parent.name not in album_names:
                    album_names.append(parent.name)

        yield PhotoRecord(
            id=_sha_path_id(photo_path),
            source_path=str(photo_path),
            takeout_archive=archive_hint,
            sidecar_filename=sidecar_path.name if sidecar_path else "",
            taken_at=taken_at,
            lat=lat,
            lng=lng,
            width=width,
            height=height,
            camera_make=make,
            camera_model=model,
            orientation=orient,
            google_description=google_description,
            album_names=sorted(set(album_names)),
            is_favorite=is_favorite,
            trashed=trashed,
        )


def open_image(path: str | Path) -> Image.Image:
    return Image.open(path)
