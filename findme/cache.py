"""SQLite cache: per image (stable id + embedder) the detected faces and their embeddings.

Re-scanning the same Drive folder or archive skips every image already in the cache, so a
re-run only lists the folder and loads vectors from disk.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from findme.embedder import Face

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    stable_id   TEXT NOT NULL,
    embedder    TEXT NOT NULL,
    width       INTEGER,
    height      INTEGER,
    n_faces     INTEGER NOT NULL,
    error       TEXT,
    scanned_at  REAL NOT NULL,
    PRIMARY KEY (stable_id, embedder)
);
CREATE TABLE IF NOT EXISTS faces (
    stable_id   TEXT NOT NULL,
    embedder    TEXT NOT NULL,
    face_idx    INTEGER NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    det_score   REAL,
    embedding   BLOB NOT NULL,
    crop        BLOB,          -- aligned face crop (cascade embedders), for stage-2 re-embedding
    embedding2  BLOB,          -- stage-2 embedding, filled lazily for candidate faces
    PRIMARY KEY (stable_id, embedder, face_idx)
);
-- which images belong to which source (Drive folder / archive), for searching a scan later
CREATE TABLE IF NOT EXISTS source_items (
    source_id    TEXT NOT NULL,
    stable_id    TEXT NOT NULL,
    display_name TEXT NOT NULL,
    link         TEXT,
    PRIMARY KEY (source_id, stable_id)
);
CREATE TABLE IF NOT EXISTS feedback (
    stable_id   TEXT NOT NULL,
    face_idx    INTEGER NOT NULL,
    is_me       INTEGER NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (stable_id, face_idx)
);
"""


@dataclass
class FaceTable:
    """All faces of one source, as arrays ready for brute-force matching."""
    embeddings: np.ndarray          # (N, D) float32, L2-normalized
    stable_ids: list[str]
    face_idx: np.ndarray            # (N,) int
    boxes: np.ndarray               # (N, 4) normalized x1 y1 x2 y2
    det_scores: np.ndarray          # (N,)
    names: dict[str, str]           # stable_id -> display name
    links: dict[str, str | None]    # stable_id -> link
    n_images: int                   # images in the source (including those without faces)


def default_cache_path() -> Path:
    from findme.config import data_dir

    return data_dir() / "cache.sqlite"


class Cache:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_cache_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(faces)")}
        for col in ("crop", "embedding2"):  # caches created before the cascade existed
            if col not in cols:
                self._db.execute(f"ALTER TABLE faces ADD COLUMN {col} BLOB")
        self._lock = threading.Lock()

    def close(self) -> None:
        self._db.close()

    def cached_ids(self, stable_ids: list[str], embedder: str) -> set[str]:
        found: set[str] = set()
        with self._lock:
            for i in range(0, len(stable_ids), 900):
                chunk = stable_ids[i:i + 900]
                q = (f"SELECT stable_id FROM images WHERE embedder=? AND error IS NULL AND "
                     f"stable_id IN ({','.join('?' * len(chunk))})")
                found.update(r[0] for r in self._db.execute(q, [embedder, *chunk]))
        return found

    def put(self, stable_id: str, embedder: str, faces: list[Face],
            size: tuple[int, int] | None = None, error: str | None = None) -> None:
        w, h = size if size else (None, None)
        with self._lock, self._db:
            self._db.execute("DELETE FROM faces WHERE stable_id=? AND embedder=?",
                             (stable_id, embedder))
            self._db.execute("INSERT OR REPLACE INTO images VALUES (?,?,?,?,?,?,?)",
                             (stable_id, embedder, w, h, len(faces), error, time.time()))
            self._db.executemany(
                "INSERT INTO faces VALUES (?,?,?,?,?,?,?,?,?,?,NULL)",
                [(stable_id, embedder, i, *f.box, f.det_score,
                  np.asarray(f.embedding, dtype=np.float32).tobytes(), f.crop)
                 for i, f in enumerate(faces)])

    def get_faces(self, stable_id: str, embedder: str) -> list[Face]:
        with self._lock:
            rows = self._db.execute(
                "SELECT x1,y1,x2,y2,det_score,embedding,crop FROM faces WHERE stable_id=? AND "
                "embedder=? ORDER BY face_idx", (stable_id, embedder)).fetchall()
        return [Face((r[0], r[1], r[2], r[3]), r[4], np.frombuffer(r[5], dtype=np.float32), r[6])
                for r in rows]

    def stage2(self, keys: list[tuple[str, int]], embedder: str
               ) -> tuple[dict[tuple[str, int], np.ndarray], dict[tuple[str, int], bytes]]:
        """For (stable_id, face_idx) keys: cached stage-2 embeddings, and crops of the rest."""
        embs, crops = {}, {}
        with self._lock:
            for sid, idx in keys:
                row = self._db.execute(
                    "SELECT embedding2, crop FROM faces WHERE stable_id=? AND embedder=? AND "
                    "face_idx=?", (sid, embedder, int(idx))).fetchone()
                if row is None:
                    continue
                if row[0] is not None:
                    embs[(sid, idx)] = np.frombuffer(row[0], dtype=np.float32)
                elif row[1] is not None:
                    crops[(sid, idx)] = row[1]
        return embs, crops

    def put_stage2(self, embedder: str, items: dict[tuple[str, int], np.ndarray]) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "UPDATE faces SET embedding2=? WHERE stable_id=? AND embedder=? AND face_idx=?",
                [(np.asarray(e, dtype=np.float32).tobytes(), sid, embedder, int(idx))
                 for (sid, idx), e in items.items()])

    def record_source(self, source_id: str, items: list[tuple[str, str, str | None]]) -> None:
        """Replace the item list of a source with (stable_id, display_name, link) rows."""
        with self._lock, self._db:
            self._db.execute("DELETE FROM source_items WHERE source_id=?", (source_id,))
            self._db.executemany("INSERT OR REPLACE INTO source_items VALUES (?,?,?,?)",
                                 [(source_id, *it) for it in items])

    def item(self, source_id: str, stable_id: str) -> tuple[str, str | None] | None:
        """(display_name, link) of one image of a source."""
        with self._lock:
            return self._db.execute(
                "SELECT display_name, link FROM source_items WHERE source_id=? AND stable_id=?",
                (source_id, stable_id)).fetchone()

    def sources(self) -> list[tuple[str, int]]:
        with self._lock:
            return self._db.execute("SELECT source_id, COUNT(*) FROM source_items "
                                    "GROUP BY source_id").fetchall()

    def face_table(self, source_id: str, embedder: str) -> FaceTable:
        with self._lock:
            items = self._db.execute(
                "SELECT stable_id, display_name, link FROM source_items WHERE source_id=?",
                (source_id,)).fetchall()
            rows = self._db.execute(
                "SELECT f.stable_id, f.face_idx, f.x1, f.y1, f.x2, f.y2, f.det_score, f.embedding "
                "FROM faces f JOIN source_items s ON s.stable_id = f.stable_id "
                "WHERE s.source_id=? AND f.embedder=? ORDER BY f.stable_id, f.face_idx",
                (source_id, embedder)).fetchall()
        dim = len(rows[0][7]) // 4 if rows else 512
        return FaceTable(
            embeddings=(np.frombuffer(b"".join(r[7] for r in rows), dtype=np.float32)
                        .reshape(len(rows), dim)),
            stable_ids=[r[0] for r in rows],
            face_idx=np.array([r[1] for r in rows], dtype=np.int64),
            boxes=np.array([r[2:6] for r in rows], dtype=np.float32).reshape(-1, 4),
            det_scores=np.array([r[6] for r in rows], dtype=np.float32),
            names={r[0]: r[1] for r in items},
            links={r[0]: r[2] for r in items},
            n_images=len(items),
        )

    def set_feedback(self, stable_id: str, face_idx: int, is_me: bool | None) -> None:
        with self._lock, self._db:
            if is_me is None:
                self._db.execute("DELETE FROM feedback WHERE stable_id=? AND face_idx=?",
                                 (stable_id, face_idx))
            else:
                self._db.execute("INSERT OR REPLACE INTO feedback VALUES (?,?,?,?)",
                                 (stable_id, face_idx, int(is_me), time.time()))

    def feedback(self) -> dict[tuple[str, int], bool]:
        with self._lock:
            return {(r[0], r[1]): bool(r[2])
                    for r in self._db.execute("SELECT stable_id, face_idx, is_me FROM feedback")}
