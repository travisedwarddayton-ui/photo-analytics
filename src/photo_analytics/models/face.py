from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image

from .. import config
from ..lancedb_io import stable_id


@dataclass
class FaceRow:
    id: str
    photo_id: str
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float
    confidence: float
    face_embedding: np.ndarray


@lru_cache(maxsize=1)
def _load():
    app = FaceAnalysis(name=config.FACE_MODEL_PACK, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=config.FACE_DET_SIZE)
    return app


def detect_faces(photo_id: str, image_path: str | Path) -> list[FaceRow]:
    app = _load()
    try:
        with Image.open(image_path) as im:
            arr = np.array(im.convert("RGB"))[..., ::-1]
    except Exception:
        return []
    faces = app.get(arr)
    rows: list[FaceRow] = []
    for i, f in enumerate(faces):
        if float(f.det_score) < config.FACE_MIN_CONFIDENCE:
            continue
        x1, y1, x2, y2 = [float(v) for v in f.bbox]
        emb = f.normed_embedding.astype(np.float32)
        rows.append(FaceRow(
            id=stable_id("face", photo_id, str(i)),
            photo_id=photo_id,
            bbox_x=x1, bbox_y=y1, bbox_w=x2 - x1, bbox_h=y2 - y1,
            confidence=float(f.det_score),
            face_embedding=emb,
        ))
    return rows
