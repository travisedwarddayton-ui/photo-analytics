"""LangGraph ingestion pipeline.

State flows in chunks (batches of photos) rather than one-photo-at-a-time so
GPU passes stay batched and LanceDB writes are coalesced.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

import numpy as np
from langgraph.graph import StateGraph, START, END
from tqdm import tqdm

from . import config
from .dedupe import group_near_duplicates, phash_bytes
from .lancedb_io import (
    ensure_all_tables,
    existing_ids,
    faces_schema,
    photos_schema,
    upsert,
)
from .manifest import PhotoRecord, iter_manifest, unpack_takeout
from .models import face as face_model
from .models import siglip


CHUNK_SIZE = 256


class IngestState(TypedDict, total=False):
    chunk: list[PhotoRecord]
    photo_rows: list[dict]
    face_rows: list[dict]
    stats: dict


def node_unpack(state: IngestState) -> IngestState:
    extracted = unpack_takeout()
    print(f"[unpack] extracted {len(extracted)} archives")
    return state


def _record_to_row(r: PhotoRecord) -> dict:
    return {
        "id": r.id,
        "source_path": r.source_path,
        "takeout_archive": r.takeout_archive,
        "sidecar_filename": r.sidecar_filename,
        "taken_at": r.taken_at if r.taken_at else datetime(1970, 1, 1, tzinfo=timezone.utc),
        "year": r.taken_at.year if r.taken_at else 0,
        "month": r.taken_at.month if r.taken_at else 0,
        "lat": r.lat if r.lat is not None else float("nan"),
        "lng": r.lng if r.lng is not None else float("nan"),
        "width": r.width or 0,
        "height": r.height or 0,
        "camera_make": r.camera_make or "",
        "camera_model": r.camera_model or "",
        "orientation": r.orientation or 0,
        "phash": b"\x00" * 8,
        "near_dup_group_id": "",
        "google_description": r.google_description or "",
        "album_names": r.album_names,
        "is_favorite": r.is_favorite,
        "trashed": r.trashed,
        "image_embedding": [0.0] * 1024,
        "trip_id": "",
        "face_count": 0,
    }


def node_dedupe(state: IngestState) -> IngestState:
    chunk = state["chunk"]
    items = []
    rows = [_record_to_row(r) for r in chunk]
    for r, row in zip(chunk, rows):
        h = phash_bytes(r.source_path)
        if h is not None:
            row["phash"] = h
            items.append((r.id, h))
    groups = group_near_duplicates(items)
    for row in rows:
        row["near_dup_group_id"] = groups.get(row["id"], "")
    state["photo_rows"] = rows
    return state


def node_embed_images(state: IngestState) -> IngestState:
    chunk = state["chunk"]
    rows = state["photo_rows"]
    paths = [r.source_path for r in chunk]
    ok_mask, embs = siglip.embed_images(paths)
    j = 0
    for row, ok in zip(rows, ok_mask):
        if ok:
            row["image_embedding"] = embs[j].tolist()
            j += 1
    return state


def node_faces(state: IngestState) -> IngestState:
    chunk = state["chunk"]
    rows = state["photo_rows"]
    face_rows: list[dict] = []
    counts: dict[str, int] = {}
    for r, row in zip(chunk, rows):
        faces = face_model.detect_faces(r.id, r.source_path)
        counts[r.id] = len(faces)
        for f in faces:
            face_rows.append({
                "id": f.id,
                "photo_id": f.photo_id,
                "bbox_x": f.bbox_x,
                "bbox_y": f.bbox_y,
                "bbox_w": f.bbox_w,
                "bbox_h": f.bbox_h,
                "confidence": f.confidence,
                "face_embedding": f.face_embedding.tolist(),
                "cluster_id": "",
            })
    for row in rows:
        row["face_count"] = counts.get(row["id"], 0)
    state["face_rows"] = face_rows
    return state


def node_write(state: IngestState) -> IngestState:
    n_p = upsert(config.PHOTOS_TABLE, state["photo_rows"], photos_schema(), key="id")
    n_f = upsert(config.FACES_TABLE, state["face_rows"], faces_schema(), key="id")
    stats = state.get("stats", {"photos": 0, "faces": 0})
    stats["photos"] += n_p
    stats["faces"] += n_f
    state["stats"] = stats
    return state


def build_chunk_graph():
    g = StateGraph(IngestState)
    g.add_node("dedupe", node_dedupe)
    g.add_node("embed_images", node_embed_images)
    g.add_node("faces", node_faces)
    g.add_node("write", node_write)
    g.add_edge(START, "dedupe")
    g.add_edge("dedupe", "embed_images")
    g.add_edge("embed_images", "faces")
    g.add_edge("faces", "write")
    g.add_edge("write", END)
    return g.compile()


def run_full_ingest(limit: int | None = None, chunk_size: int = CHUNK_SIZE, skip_existing: bool = True) -> dict:
    ensure_all_tables()
    unpack_takeout()
    chunk_graph = build_chunk_graph()

    state_file = config.STATE_DIR / "ingest_progress.json"
    progress = {}
    if state_file.exists():
        try:
            progress = json.loads(state_file.read_text())
        except Exception:
            progress = {}

    all_records = list(iter_manifest())
    print(f"[manifest] {len(all_records)} photos discovered")

    if skip_existing:
        already = existing_ids(config.PHOTOS_TABLE, photos_schema(), [r.id for r in all_records])
        all_records = [r for r in all_records if r.id not in already]
        print(f"[manifest] {len(all_records)} remaining after skip-existing")

    if limit:
        all_records = all_records[:limit]

    stats = {"photos": 0, "faces": 0}
    t0 = time.time()
    for i in tqdm(range(0, len(all_records), chunk_size), desc="chunks"):
        chunk = all_records[i:i + chunk_size]
        state: IngestState = {"chunk": chunk, "stats": stats}
        result = chunk_graph.invoke(state)
        stats = result["stats"]
        progress["last_chunk_done_at"] = datetime.now(timezone.utc).isoformat()
        progress["photos_total"] = stats["photos"]
        state_file.write_text(json.dumps(progress))

    elapsed = time.time() - t0
    return {**stats, "elapsed_sec": elapsed, "n_chunks": (len(all_records) + chunk_size - 1) // chunk_size}
