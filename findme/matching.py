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


CANDIDATE = 0.25  # stage-1 (MobileFaceNet) score above which a face gets the stage-2 model


def score_table(table: FaceTable, refs, strategy: str = "max", *, cache=None, embedder=None,
                embedder_key: str | None = None, candidate: float = CANDIDATE) -> np.ndarray:
    """Final score of every face in ``table``.

    ``refs`` is an array of reference embeddings, or a ``References`` object. With a cascade
    embedder, faces whose stage-1 score is >= ``candidate`` are re-scored with stage-2
    embeddings (computed from cached crops on first use, then cached). Faces below the bar
    keep their stage-1 score, which is below any useful threshold anyway.
    """
    ref1 = getattr(refs, "embeddings", refs)
    ref2 = getattr(refs, "embeddings2", None)
    scores = face_scores(table.embeddings, ref1, strategy)
    if ref2 is None or len(ref2) == 0 or cache is None or not getattr(embedder, "has_rerank", 0):
        return scores
    cand = np.nonzero(scores >= candidate)[0]
    keys = [(table.stable_ids[i], int(table.face_idx[i])) for i in cand]
    embs, crops = cache.stage2(keys, embedder_key)
    if crops:
        new = dict(zip(crops, embedder.rerank(list(crops.values()))))
        cache.put_stage2(embedder_key, new)
        embs.update(new)
    out = scores.copy()
    for i, key in zip(cand, keys):
        if key in embs:
            out[i] = face_scores(embs[key][None, :], ref2, strategy)[0]
    return out


def rank_images(table: FaceTable, refs, strategy: str = "max",
                scores: np.ndarray | None = None) -> list[ImageMatch]:
    """One entry per image that has at least one face, sorted by best face score."""
    if scores is None:
        scores = face_scores(table.embeddings, getattr(refs, "embeddings", refs), strategy)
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


def rank(table: FaceTable, refs, strategy: str = "max", *, cache=None, embedder=None,
         embedder_key: str | None = None, with_scores: bool = False):
    """score_table + rank_images: the one call the CLI, web UI and eval use.

    With ``with_scores`` also returns the per-face scores (for ``adaptive_threshold``).
    """
    scores = score_table(table, refs, strategy, cache=cache, embedder=embedder,
                         embedder_key=embedder_key)
    ranked = rank_images(table, refs, strategy, scores=scores)
    return (ranked, scores) if with_scores else ranked


DEFAULT_K = 7.0
FALLBACK_THRESHOLD = 0.35


def adaptive_threshold(face_scores_all: np.ndarray, k: float = DEFAULT_K,
                       floor: float = 0.25, cap: float = 0.6, min_faces: int = 50) -> dict:
    """A per-folder, per-reference-set threshold that needs no labels.

    Almost every face in an event folder belongs to someone else, so the folder itself shows
    what "a stranger's score" looks like for *these* references. The threshold is placed k
    robust standard deviations above that impostor distribution (median + k * 1.4826 * MAD;
    median/MAD so the few true matches don't inflate it), clamped to [floor, cap]. Same idea
    as z-norm score normalization in speaker verification. k itself is chosen with
    ``findme eval``.
    """
    s = np.asarray(face_scores_all, dtype=np.float64)
    s = s[np.isfinite(s)]
    if len(s) < min_faces:
        return {"threshold": FALLBACK_THRESHOLD, "rule": f"fixed (fewer than {min_faces} faces)",
                "k": k, "median": None, "robust_sd": None}
    med = float(np.median(s))
    rsd = float(1.4826 * np.median(np.abs(s - med)))
    t = float(min(cap, max(floor, med + k * rsd)))
    return {"threshold": round(t, 4), "rule": f"median + {k:g} x robust sd of all face scores",
            "k": k, "median": round(med, 4), "robust_sd": round(rsd, 4)}
