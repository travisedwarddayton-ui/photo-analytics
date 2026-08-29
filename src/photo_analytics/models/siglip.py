from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

from .. import config


@lru_cache(maxsize=1)
def _load():
    model, _, preprocess = open_clip.create_model_and_transforms(
        config.SIGLIP_MODEL, pretrained=config.SIGLIP_PRETRAINED
    )
    tokenizer = open_clip.get_tokenizer(config.SIGLIP_MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()
    return model, preprocess, tokenizer, device


def embed_images(paths: list[str | Path], batch_size: int = config.SIGLIP_BATCH) -> tuple[list[bool], np.ndarray]:
    """Returns (ok_mask, embeddings). embeddings has shape [n_ok, D]. Failed entries are skipped."""
    model, preprocess, _, device = _load()
    tensors: list[torch.Tensor] = []
    ok_mask: list[bool] = []
    for p in paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                tensors.append(preprocess(im))
            ok_mask.append(True)
        except Exception:
            ok_mask.append(False)

    if not tensors:
        return ok_mask, np.zeros((0, 1024), dtype=np.float32)

    out = []
    dtype = torch.float16 if device == "cuda" else torch.float32
    with torch.inference_mode():
        for i in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[i:i + batch_size]).to(device, dtype=dtype)
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            out.append(feats.float().cpu().numpy())
    embs = np.concatenate(out, axis=0).astype(np.float32)
    return ok_mask, embs


def embed_text(queries: list[str]) -> np.ndarray:
    model, _, tokenizer, device = _load()
    tokens = tokenizer(queries).to(device)
    with torch.inference_mode():
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.float().cpu().numpy().astype(np.float32)


def embedding_dim() -> int:
    return embed_text(["probe"]).shape[1]
