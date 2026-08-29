from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from . import config
from .lancedb_io import connect
from .models import siglip


def search(text: str, limit: int = 24, year: int | None = None,
           month: int | None = None, trip_id: str | None = None,
           person_id: str | None = None) -> pd.DataFrame:
    db = connect()
    tbl = db.open_table(config.PHOTOS_TABLE)
    q_emb = siglip.embed_text([text])[0]
    q = tbl.search(q_emb.tolist(), vector_column_name="image_embedding")
    filters = []
    if year is not None:
        filters.append(f"year = {year}")
    if month is not None:
        filters.append(f"month = {month}")
    if trip_id:
        filters.append(f"trip_id = '{trip_id}'")
    if filters:
        q = q.where(" AND ".join(filters))
    df = q.limit(limit).to_pandas()
    if person_id:
        faces = db.open_table(config.FACES_TABLE).to_pandas()
        photo_ids_with_person = set(faces[faces["cluster_id"] == person_id]["photo_id"])
        df = df[df["id"].isin(photo_ids_with_person)]
    return df


def who_with(person_id: str, top_k: int = 10) -> pd.DataFrame:
    db = connect()
    faces = db.open_table(config.FACES_TABLE).to_pandas()
    photos_with_p = set(faces[faces["cluster_id"] == person_id]["photo_id"])
    co = faces[(faces["photo_id"].isin(photos_with_p)) & (faces["cluster_id"] != person_id) & (faces["cluster_id"] != "")]
    return co.groupby("cluster_id").size().sort_values(ascending=False).head(top_k).reset_index(name="co_photo_count")


def photos_of(person_id: str, since: datetime | None = None, limit: int = 100) -> pd.DataFrame:
    db = connect()
    faces = db.open_table(config.FACES_TABLE).to_pandas()
    ids = list(set(faces[faces["cluster_id"] == person_id]["photo_id"]))
    if not ids:
        return pd.DataFrame()
    photos = db.open_table(config.PHOTOS_TABLE)
    quoted = ",".join("'" + i + "'" for i in ids)
    where = f"id IN ({quoted})"
    if since is not None:
        where += f" AND taken_at >= timestamp '{since.isoformat()}'"
    return photos.search().where(where).limit(limit).to_pandas()


def trips(min_photos: int = 5) -> pd.DataFrame:
    tbl = connect().open_table(config.TRIPS_TABLE)
    return tbl.to_pandas().query(f"photo_count >= {min_photos}").sort_values("start_time", ascending=False)


def people(min_photos: int = 5) -> pd.DataFrame:
    tbl = connect().open_table(config.PEOPLE_TABLE)
    return tbl.to_pandas().query(f"photo_count >= {min_photos}").sort_values("photo_count", ascending=False)


def label_person(cluster_id: str, label: str) -> None:
    tbl = connect().open_table(config.PEOPLE_TABLE)
    tbl.update(where=f"cluster_id = '{cluster_id}'", values={"label": label})


def stats() -> dict[str, Any]:
    db = connect()
    out = {}
    for name in (config.PHOTOS_TABLE, config.FACES_TABLE, config.TRIPS_TABLE, config.PEOPLE_TABLE):
        try:
            out[name] = db.open_table(name).count_rows()
        except Exception:
            out[name] = 0
    return out
