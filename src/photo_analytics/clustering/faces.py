from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

import numpy as np
import pandas as pd

import hdbscan

from .. import config
from ..lancedb_io import (
    ARCFACE_DIM,
    connect,
    faces_schema,
    people_schema,
    stable_id,
    upsert,
)


def cluster_faces(min_cluster_size: int = config.HDBSCAN_FACES_MIN_CLUSTER) -> dict[str, int]:
    db = connect()
    faces_tbl = db.open_table(config.FACES_TABLE)
    photos_tbl = db.open_table(config.PHOTOS_TABLE)

    df = faces_tbl.to_pandas()
    if df.empty:
        return {"faces": 0, "clusters": 0}

    X = np.stack(df["face_embedding"].apply(np.asarray).values).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    dist = np.clip(1.0 - (X @ X.T), 0.0, 2.0).astype(np.float64)

    clusterer = hdbscan.HDBSCAN(
        metric="precomputed",
        min_cluster_size=min_cluster_size,
        min_samples=2,
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(dist)
    df["cluster_int"] = labels
    df["cluster_id"] = [
        stable_id("person", str(int(l))) if l >= 0 else None for l in labels
    ]

    update_rows = df[["id", "photo_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
                      "confidence", "face_embedding", "cluster_id"]].to_dict("records")
    for r in update_rows:
        r["face_embedding"] = list(map(float, r["face_embedding"]))
        if r["cluster_id"] is None:
            r["cluster_id"] = ""
    upsert(config.FACES_TABLE, update_rows, faces_schema(), key="id")

    photos_df = photos_tbl.to_pandas()[["id", "taken_at"]].set_index("id")
    df = df.join(photos_df, on="photo_id")

    people_rows = []
    for cid, grp in df[df["cluster_id"] != ""].groupby("cluster_id"):
        photo_ids = grp["photo_id"].unique().tolist()
        ts = grp["taken_at"].dropna()
        first = ts.min() if not ts.empty else None
        last = ts.max() if not ts.empty else None
        people_rows.append({
            "cluster_id": cid,
            "label": "",
            "representative_photo_ids": photo_ids[:8],
            "photo_count": int(len(photo_ids)),
            "face_count": int(len(grp)),
            "first_seen": first.to_pydatetime() if first is not None else datetime(1970, 1, 1, tzinfo=timezone.utc),
            "last_seen": last.to_pydatetime() if last is not None else datetime(1970, 1, 1, tzinfo=timezone.utc),
        })

    upsert(config.PEOPLE_TABLE, people_rows, people_schema(), key="cluster_id")
    n_clusters = int((labels >= 0).sum() > 0 and labels.max() + 1)
    return {"faces": len(df), "clusters": n_clusters, "noise": int((labels < 0).sum())}
