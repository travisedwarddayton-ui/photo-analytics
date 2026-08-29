from __future__ import annotations

from datetime import datetime, timezone
from math import radians

import hdbscan
import numpy as np
import pandas as pd

from .. import config
from ..lancedb_io import connect, photos_schema, stable_id, trips_schema, upsert


EARTH_KM = 6371.0


def _to_xyz_time(lat: np.ndarray, lng: np.ndarray, t: np.ndarray) -> np.ndarray:
    lat_r = np.radians(lat)
    lng_r = np.radians(lng)
    x = EARTH_KM * np.cos(lat_r) * np.cos(lng_r)
    y = EARTH_KM * np.cos(lat_r) * np.sin(lng_r)
    z = EARTH_KM * np.sin(lat_r)
    days = (t - t.min()) / np.timedelta64(1, "D")
    w = days * config.TRIP_TIME_SCALE_KM_PER_DAY
    return np.stack([x, y, z, w], axis=1)


def cluster_trips(min_cluster_size: int = config.HDBSCAN_TRIPS_MIN_CLUSTER) -> dict[str, int]:
    db = connect()
    photos_tbl = db.open_table(config.PHOTOS_TABLE)
    df = photos_tbl.to_pandas()
    geo = df.dropna(subset=["lat", "lng", "taken_at"]).copy()
    geo = geo[(geo["lat"] != 0) | (geo["lng"] != 0)]
    if len(geo) < min_cluster_size:
        return {"trips": 0, "photos_with_gps": int(len(geo))}

    geo["taken_at"] = pd.to_datetime(geo["taken_at"], utc=True)
    geo = geo.sort_values("taken_at")
    feats = _to_xyz_time(geo["lat"].values, geo["lng"].values, geo["taken_at"].values)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=3,
        cluster_selection_method="eom",
        metric="euclidean",
    )
    labels = clusterer.fit_predict(feats)
    geo["trip_int"] = labels

    trip_rows = []
    for tid, grp in geo[geo["trip_int"] >= 0].groupby("trip_int"):
        trip_id = stable_id("trip", str(int(tid)))
        trip_rows.append({
            "id": trip_id,
            "start_time": grp["taken_at"].min().to_pydatetime(),
            "end_time": grp["taken_at"].max().to_pydatetime(),
            "centroid_lat": float(grp["lat"].mean()),
            "centroid_lng": float(grp["lng"].mean()),
            "bbox_n": float(grp["lat"].max()),
            "bbox_s": float(grp["lat"].min()),
            "bbox_e": float(grp["lng"].max()),
            "bbox_w": float(grp["lng"].min()),
            "photo_count": int(len(grp)),
        })
        photo_ids = grp["id"].tolist()
        quoted = ",".join("'" + p + "'" for p in photo_ids)
        photos_tbl.update(where=f"id IN ({quoted})", values={"trip_id": trip_id})

    upsert(config.TRIPS_TABLE, trip_rows, trips_schema(), key="id")
    return {"trips": len(trip_rows), "noise": int((labels < 0).sum()), "photos_with_gps": int(len(geo))}
