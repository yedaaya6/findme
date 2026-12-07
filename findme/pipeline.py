"""Scan a source into the cache, and embed reference photos."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from findme.cache import Cache
from findme.embedder import Embedder, Face, decode_image
from findme.sources.base import ImageSource
from findme.sources.local import LocalFolderSource

log = logging.getLogger("findme")

ProgressFn = Callable[[int, int, str], None]  # (done, total, current name)


@dataclass
class ScanStats:
    source_id: str
    total: int = 0
    cached: int = 0
    processed: int = 0
    failed: int = 0
    faces: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


def embedder_key(embedder: Embedder, max_side: int | None) -> str:
    return f"{embedder.name}@{max_side or 'full'}"


def scan(source: ImageSource, embedder: Embedder, cache: Cache, *, max_side: int | None = 1600,
         progress: ProgressFn | None = None, limit: int | None = None,
         on_image: Callable[[str, np.ndarray], None] | None = None) -> ScanStats:
    """Detect and embed every image of ``source`` that is not cached yet.

    ``on_image(stable_id, rgb)`` is called for each newly decoded image (the web UI uses it to
    store a small preview).
    """
    t0 = time.perf_counter()
    ekey = embedder_key(embedder, max_side)
    refs = source.list_items()
    if limit:
        refs = refs[:limit]  # for quick benchmarks on a big folder
    stats = ScanStats(source.source_id, total=len(refs))
    cache.record_source(source.source_id, [(r.stable_id, r.display_name, r.link) for r in refs])

    done_ids = cache.cached_ids([r.stable_id for r in refs], ekey)
    todo = [r for r in refs if r.stable_id not in done_ids]
    stats.cached = len(refs) - len(todo)
    done = stats.cached
    if progress:
        progress(done, stats.total, "")

    # downloads run concurrently inside source.fetch; embedding runs here as bytes arrive
    for ref, data in source.fetch(todo):
        done += 1
        if isinstance(data, Exception):
            stats.failed += 1
            stats.errors.append(f"{ref.display_name}: {data}")
            log.warning("fetch failed: %s: %s", ref.display_name, data)
        else:
            try:
                rgb = decode_image(data, max_side)
                faces = embedder.detect_and_embed(rgb)
                cache.put(ref.stable_id, ekey, faces, size=(rgb.shape[1], rgb.shape[0]))
                if on_image:
                    on_image(ref.stable_id, rgb)
                stats.processed += 1
                stats.faces += len(faces)
            except Exception as e:  # corrupt image etc.: report, keep going
                stats.failed += 1
                stats.errors.append(f"{ref.display_name}: {type(e).__name__}: {e}")
                log.warning("could not process %s: %s", ref.display_name, e)
        if progress:
            progress(done, stats.total, ref.display_name)
    stats.seconds = time.perf_counter() - t0
    return stats


@dataclass
class References:
    embeddings: np.ndarray            # (k, D)
    names: list[str]
    warnings: list[str]


def pick_reference_face(faces: list[Face]) -> Face | None:
    """The reference photo's subject: the largest confidently detected face."""
    good = [f for f in faces if f.det_score >= 0.6] or faces
    return max(good, key=lambda f: f.area, default=None)


def embed_references(source: ImageSource | str, embedder: Embedder, cache: Cache | None = None,
                     max_side: int | None = 1600) -> References:
    if isinstance(source, str):
        source = LocalFolderSource(source)
    ekey = embedder_key(embedder, max_side)
    embs, names, warnings = [], [], []
    refs = source.list_items()
    cached = cache.cached_ids([r.stable_id for r in refs], ekey) if cache else set()
    for ref in refs:
        if ref.stable_id in cached:
            faces = cache.get_faces(ref.stable_id, ekey)
        else:
            [(_, data)] = list(source.fetch([ref]))
            if isinstance(data, Exception):
                warnings.append(f"{ref.display_name}: could not read ({data})")
                continue
            rgb = decode_image(data, max_side)
            faces = embedder.detect_and_embed(rgb)
            if cache:
                cache.put(ref.stable_id, ekey, faces, size=(rgb.shape[1], rgb.shape[0]))
        face = pick_reference_face(faces)
        if face is None:
            warnings.append(f"{ref.display_name}: no face found, skipped")
            continue
        if len(faces) > 1:
            warnings.append(f"{ref.display_name}: {len(faces)} faces, using the largest")
        embs.append(face.embedding)
        names.append(ref.display_name)
    dim = getattr(embedder, "dim", 512)
    return References(np.array(embs, dtype=np.float32).reshape(-1, dim), names, warnings)
