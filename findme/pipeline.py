"""Scan a source into the cache, and embed reference photos."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from findme.cache import Cache
from findme.embedder import Embedder, decode_image
from findme.references import Resolution, resolve_references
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
    embeddings: np.ndarray            # (k, D), one per photo where your face was identified
    names: list[str]                  # the photos those embeddings come from
    warnings: list[str]
    resolution: Resolution | None = None
    embeddings2: np.ndarray | None = None  # stage-2 embeddings (cascade embedders)


CHOICES_FILE = ".choices.json"  # manual "this face is me" picks, stored next to the photos


def load_choices(folder: str | Path) -> dict[str, int]:
    p = Path(folder) / CHOICES_FILE
    try:
        return {str(k): int(v) for k, v in json.loads(p.read_text()).items()}
    except (OSError, ValueError, AttributeError):
        return {}


def save_choice(folder: str | Path, name: str, face_idx: int | None) -> None:
    choices = load_choices(folder)
    if face_idx is None:
        choices.pop(name, None)
    else:
        choices[name] = int(face_idx)
    (Path(folder) / CHOICES_FILE).write_text(json.dumps(choices, indent=1))


def embed_references(source: ImageSource | str, embedder: Embedder, cache: Cache | None = None,
                     max_side: int | None = 1600,
                     overrides: dict[str, int] | None = None) -> References:
    """Embed reference photos and decide which face in each one is the user.

    Photos may contain several people: see ``findme.references`` for how the recurring face
    is found. ``overrides`` (photo name -> face index) are manual picks; for a local folder
    they default to the folder's ``.choices.json``.
    """
    if isinstance(source, (str, Path)):
        source = LocalFolderSource(source)
    if overrides is None and isinstance(source, LocalFolderSource):
        overrides = load_choices(source.root)
    ekey = embedder_key(embedder, max_side)
    warnings: list[str] = []
    refs = source.list_items()
    cached = cache.cached_ids([r.stable_id for r in refs], ekey) if cache else set()
    names, faces_per_photo = [], []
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
        names.append(ref.display_name)
        faces_per_photo.append(faces)

    res = resolve_references(names, faces_per_photo, overrides)
    embs, used, crops = [], [], []
    for c in res.choices:
        if c.chosen is None:
            warnings.append(f"{c.name}: {c.how}, skipped")
        else:
            embs.append(c.faces[c.chosen].embedding)
            crops.append(c.faces[c.chosen].crop)
            used.append(c.name)
    warnings += res.notes
    dim = getattr(embedder, "dim", 512)
    emb2 = None
    if getattr(embedder, "has_rerank", False) and crops and all(crops):
        emb2 = embedder.rerank(crops)
    return References(np.array(embs, dtype=np.float32).reshape(-1, dim), used, warnings, res,
                      emb2)
