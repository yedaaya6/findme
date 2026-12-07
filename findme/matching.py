"""Score faces against reference embeddings: brute-force numpy, no vector index.

A (N x 512) @ (512 x k) matrix product over tens of thousands of faces takes milliseconds,
so an ANN index (FAISS etc.) would add a dependency without a measurable benefit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from findme.cache import FaceTable

STRATEGIES = ("max", "centroid", "mean")


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def face_scores(embeddings: np.ndarray, refs: np.ndarray, strategy: str = "max") -> np.ndarray:
    """Cosine-based score of each face (rows of ``embeddings``) against the reference set.

    - ``max``: similarity to the closest reference (default; robust to appearance changes);
    - ``centroid``: similarity to the normalized mean reference embedding (a single prototype);
    - ``mean``: average similarity over all references.
    """
    if len(embeddings) == 0:
        return np.zeros(0, dtype=np.float32)
    refs = l2norm(refs)
    if strategy == "centroid":
        return embeddings @ l2norm(refs.mean(axis=0))
    sims = embeddings @ refs.T  # (N, k)
    if strategy == "max":
        return sims.max(axis=1)
    if strategy == "mean":
        return sims.mean(axis=1)
    raise ValueError(f"Unknown strategy {strategy!r}; choose from {STRATEGIES}")


@dataclass
class ImageMatch:
    stable_id: str
    name: str
    link: str | None
    score: float                                # best face score in the image
    face_idx: int                               # which face scored best
    box: tuple[float, float, float, float]      # its normalized box


def rank_images(table: FaceTable, refs: np.ndarray, strategy: str = "max") -> list[ImageMatch]:
    """One entry per image that has at least one face, sorted by best face score."""
    scores = face_scores(table.embeddings, refs, strategy)
    best: dict[str, int] = {}
    for i, sid in enumerate(table.stable_ids):
        j = best.get(sid)
        if j is None or scores[i] > scores[j]:
            best[sid] = i
    out = [ImageMatch(sid, table.names.get(sid, sid), table.links.get(sid), float(scores[i]),
                      int(table.face_idx[i]), tuple(float(v) for v in table.boxes[i]))
           for sid, i in best.items()]
    out.sort(key=lambda m: -m.score)
    return out
