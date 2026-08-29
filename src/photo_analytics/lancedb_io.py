from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Iterable

import lancedb
import pyarrow as pa

from . import config

SIGLIP_DIM = 1024
ARCFACE_DIM = 512


def photos_schema() -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("source_path", pa.string()),
        pa.field("takeout_archive", pa.string()),
        pa.field("sidecar_filename", pa.string()),
        pa.field("taken_at", pa.timestamp("us", tz="UTC")),
        pa.field("year", pa.int32()),
        pa.field("month", pa.int32()),
        pa.field("lat", pa.float64()),
        pa.field("lng", pa.float64()),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
        pa.field("camera_make", pa.string()),
        pa.field("camera_model", pa.string()),
        pa.field("orientation", pa.int32()),
        pa.field("phash", pa.binary(8)),
        pa.field("near_dup_group_id", pa.string()),
        pa.field("google_description", pa.string()),
        pa.field("album_names", pa.list_(pa.string())),
        pa.field("is_favorite", pa.bool_()),
        pa.field("trashed", pa.bool_()),
        pa.field("image_embedding", pa.list_(pa.float32(), SIGLIP_DIM)),
        pa.field("trip_id", pa.string()),
        pa.field("face_count", pa.int32()),
    ])


def faces_schema() -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field("bbox_x", pa.float32()),
        pa.field("bbox_y", pa.float32()),
        pa.field("bbox_w", pa.float32()),
        pa.field("bbox_h", pa.float32()),
        pa.field("confidence", pa.float32()),
        pa.field("face_embedding", pa.list_(pa.float32(), ARCFACE_DIM)),
        pa.field("cluster_id", pa.string()),
    ])


def trips_schema() -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("start_time", pa.timestamp("us", tz="UTC")),
        pa.field("end_time", pa.timestamp("us", tz="UTC")),
        pa.field("centroid_lat", pa.float64()),
        pa.field("centroid_lng", pa.float64()),
        pa.field("bbox_n", pa.float64()),
        pa.field("bbox_s", pa.float64()),
        pa.field("bbox_e", pa.float64()),
        pa.field("bbox_w", pa.float64()),
        pa.field("photo_count", pa.int32()),
    ])


def people_schema() -> pa.Schema:
    return pa.schema([
        pa.field("cluster_id", pa.string()),
        pa.field("label", pa.string()),
        pa.field("representative_photo_ids", pa.list_(pa.string())),
        pa.field("photo_count", pa.int32()),
        pa.field("face_count", pa.int32()),
        pa.field("first_seen", pa.timestamp("us", tz="UTC")),
        pa.field("last_seen", pa.timestamp("us", tz="UTC")),
    ])


@lru_cache(maxsize=1)
def connect():
    return lancedb.connect(config.GCS_LANCEDB_URI)


def ensure_table(name: str, schema: pa.Schema):
    db = connect()
    try:
        return db.open_table(name)
    except (FileNotFoundError, ValueError):
        pass
    try:
        return db.create_table(name, schema=schema, exist_ok=True)
    except TypeError:
        return db.create_table(name, schema=schema, mode="overwrite")


def ensure_all_tables() -> None:
    ensure_table(config.PHOTOS_TABLE, photos_schema())
    ensure_table(config.FACES_TABLE, faces_schema())
    ensure_table(config.TRIPS_TABLE, trips_schema())
    ensure_table(config.PEOPLE_TABLE, people_schema())


def upsert(table_name: str, rows: list[dict], schema: pa.Schema, key: str = "id") -> int:
    if not rows:
        return 0
    tbl = ensure_table(table_name, schema)
    batch = pa.Table.from_pylist(rows, schema=schema)
    tbl.merge_insert(key).when_matched_update_all().when_not_matched_insert_all().execute(batch)
    return len(rows)


def existing_ids(table_name: str, schema: pa.Schema, ids: Iterable[str]) -> set[str]:
    tbl = ensure_table(table_name, schema)
    ids_list = list(ids)
    if not ids_list:
        return set()
    quoted = ",".join("'" + i.replace("'", "''") + "'" for i in ids_list)
    df = tbl.search().where(f"id IN ({quoted})").select(["id"]).limit(len(ids_list)).to_pandas()
    return set(df["id"].tolist())


def stable_id(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:24]
