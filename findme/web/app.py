"""Local web UI: FastAPI backend + a single static HTML page (findme/web/static/index.html)."""
from __future__ import annotations

import hashlib
import io
import shutil
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel

from findme import config
from findme.cache import Cache
from findme.embedder import Embedder, decode_image, make_embedder
from findme.matching import STRATEGIES, adaptive_threshold, rank
from findme.pipeline import embed_references, embedder_key, save_choice, scan
from findme.sources import ImageSource, SourceError, open_source
from findme.sources.base import ItemRef, is_image_name
from findme.sources.local import LocalFolderSource

STATIC = Path(__file__).parent / "static"
PREVIEW_SIDE = 640


@dataclass
class Job:
    id: str
    label: str
    state: str = "listing"          # listing | scanning | done | error
    done: int = 0
    total: int = 0
    current: str = ""
    error: str | None = None
    source_id: str | None = None
    started: float = field(default_factory=time.time)
    summary: dict | None = None
    eta_seconds: float | None = None
    _base: tuple[float, int] | None = None   # (time, done) when uncached work started


class Settings(BaseModel):
    drive_api_key: str


class Choice(BaseModel):
    name: str
    face_idx: int | None


class Feedback(BaseModel):
    stable_id: str
    face_idx: int
    is_me: bool | None


def create_app(cache_path: str | None = None, det_size: int = 640, max_side: int | None = 1600,
               model: str = "cascade",
               data_dir: str | Path | None = None, embedder: Embedder | None = None) -> FastAPI:
    data_dir = Path(data_dir) if data_dir else config.data_dir()
    uploads = data_dir / "uploads"
    previews = data_dir / "previews"
    refs_dir = data_dir / "refs"
    for d in (uploads, previews, refs_dir):
        d.mkdir(parents=True, exist_ok=True)
    cache = Cache(cache_path or data_dir / "cache.sqlite")
    app = FastAPI(title="findme")
    state = {"embedder": embedder, "jobs": {}, "sources": {}}
    model_lock = threading.Lock()  # one scan at a time on the CPU; keeps memory flat

    def get_embedder() -> Embedder:
        if state["embedder"] is None:
            state["embedder"] = make_embedder(model, det_size=det_size)
        return state["embedder"]

    def ekey() -> str:
        return embedder_key(get_embedder(), max_side)

    def preview_path(stable_id: str) -> Path:
        return previews / (hashlib.sha1(stable_id.encode()).hexdigest() + ".jpg")

    def save_preview(stable_id: str, rgb) -> None:
        img = Image.fromarray(rgb)
        img.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
        img.save(preview_path(stable_id), "JPEG", quality=82)

    def run_job(job: Job, make_source) -> None:
        try:
            source: ImageSource = make_source()
            job.source_id = source.source_id
            state["sources"][source.source_id] = source
            with model_lock:
                job.state = "scanning"

                def progress(done, total, name):
                    job.done, job.total, job.current = done, total, name
                    now = time.time()
                    if job._base is None:
                        job._base = (now, done)  # first call: cached images already counted
                    elif done > job._base[1]:
                        rate = (now - job._base[0]) / (done - job._base[1])
                        job.eta_seconds = round(rate * (total - done))

                st = scan(source, get_embedder(), cache, max_side=max_side, progress=progress,
                          on_image=save_preview)
            job.summary = {"total": st.total, "cached": st.cached, "processed": st.processed,
                           "failed": st.failed, "seconds": round(st.seconds, 1),
                           "errors": st.errors[:20]}
            job.state = "done"
        except SourceError as e:
            job.state, job.error = "error", str(e)
        except Exception as e:  # surface anything else in the UI too
            job.state, job.error = "error", f"{type(e).__name__}: {e}"

    def start(label: str, make_source) -> dict:
        job = Job(uuid.uuid4().hex[:12], label)
        state["jobs"][job.id] = job
        threading.Thread(target=run_job, args=(job, make_source), daemon=True).start()
        return {"job_id": job.id}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.post("/api/scan")
    async def scan_source(url: str = Form(""), archive: UploadFile | None = File(None)):
        if archive is not None and archive.filename:
            if not archive.filename.lower().endswith((".zip", ".rar")):
                raise HTTPException(400, "Upload a .zip or .rar archive")
            suffix = Path(archive.filename).suffix.lower()
            tmp = uploads / f"upload-{uuid.uuid4().hex}{suffix}"
            with open(tmp, "wb") as f:
                shutil.copyfileobj(archive.file, f, 1 << 20)
            return start(archive.filename, lambda: open_source(str(tmp)))
        if not url.strip():
            raise HTTPException(400, "Paste a Drive folder link or upload an archive")
        return start(url.strip(), lambda: open_source(url.strip()))

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = state["jobs"].get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        return {k: v for k, v in job.__dict__.items() if not k.startswith("_")}

    def refs_state() -> dict:
        with model_lock:
            refs = embed_references(LocalFolderSource(refs_dir), get_embedder(), cache, max_side)
        res = refs.resolution
        return {
            "refs": [{"name": c.name, "boxes": [f.box for f in c.faces], "chosen": c.chosen,
                      "how": c.how} for c in (res.choices if res else [])],
            "n_used": len(refs.names), "ambiguous": bool(res and res.ambiguous),
            "warnings": refs.warnings,
        }

    def ref_file(name: str) -> Path:
        p = refs_dir / Path(name).name  # basename only: no path tricks
        if p.name != name or not p.is_file() or not is_image_name(p.name):
            raise HTTPException(404, "no such reference photo")
        return p

    @app.get("/api/settings")
    def get_settings():
        return {"has_drive_key": bool(config.get_setting(config.KEY_NAME)),
                "data_dir": str(data_dir)}

    @app.post("/api/settings")
    def save_settings(s: Settings):
        key = s.drive_api_key.strip()
        if not key.startswith("AIza") or len(key) < 30:
            raise HTTPException(400, "That doesn't look like a Google API key (starts with AIza)")
        config.set_setting(config.KEY_NAME, key)
        return get_settings()

    @app.get("/api/refs")
    def list_refs():
        return refs_state()

    @app.post("/api/refs")
    async def upload_refs(files: list[UploadFile] = File(...)):
        for f in files:
            name = Path(f.filename or "").name  # never trust client paths
            if not is_image_name(name):
                continue
            (refs_dir / name).write_bytes(await f.read())
            save_choice(refs_dir, name, None)  # a replaced photo loses its old manual pick
        return refs_state()

    @app.get("/api/refs/image")
    def ref_image(name: str):
        return FileResponse(ref_file(name))

    @app.post("/api/refs/choice")
    def choose_ref_face(choice: Choice):
        ref_file(choice.name)
        save_choice(refs_dir, choice.name, choice.face_idx)
        return refs_state()

    @app.delete("/api/refs")
    def clear_refs():
        for p in refs_dir.iterdir():
            if p.is_file():
                p.unlink()
        return refs_state()

    @app.get("/api/results")
    def results(source_id: str, strategy: str = "max"):
        if strategy not in STRATEGIES:
            raise HTTPException(400, f"strategy must be one of {STRATEGIES}")
        with model_lock:
            refs = embed_references(LocalFolderSource(refs_dir), get_embedder(), cache, max_side)
        if len(refs.embeddings) == 0:
            raise HTTPException(400, "Upload at least one reference photo with a visible face")
        t0 = time.perf_counter()
        table = cache.face_table(source_id, ekey())
        ranked, face_sc = rank(table, refs, strategy, cache=cache, embedder=get_embedder(),
                               embedder_key=ekey(), with_scores=True)
        suggested = adaptive_threshold(face_sc)
        ms = (time.perf_counter() - t0) * 1000
        fb = cache.feedback()
        return {
            "n_images": table.n_images, "n_faces": len(table.stable_ids),
            "n_refs": len(refs.names), "ref_warnings": refs.warnings, "match_ms": round(ms, 2),
            "suggested": suggested,
            "results": [{
                "stable_id": m.stable_id, "name": m.name, "link": m.link,
                "score": round(m.score, 4), "face_idx": m.face_idx, "box": m.box,
                "feedback": fb.get((m.stable_id, m.face_idx)),
            } for m in ranked],
        }

    @app.get("/api/preview")
    def preview(stable_id: str, source_id: str | None = None):
        p = preview_path(stable_id)
        if not p.exists():
            src = state["sources"].get(source_id or "")
            if src is None:
                raise HTTPException(404, "preview not available; rescan the source")
            for _, data in src.fetch([_ref(cache, source_id, stable_id)]):
                if isinstance(data, Exception):
                    raise HTTPException(502, str(data))
                save_preview(stable_id, decode_image(data, PREVIEW_SIDE))
        return FileResponse(p, media_type="image/jpeg",
                            headers={"Cache-Control": "max-age=86400"})

    @app.post("/api/feedback")
    def feedback(fb: Feedback):
        cache.set_feedback(fb.stable_id, fb.face_idx, fb.is_me)
        return {"ok": True}

    @app.get("/api/download")
    def download(source_id: str, threshold: float, strategy: str = "max"):
        src = state["sources"].get(source_id)
        if src is None:
            raise HTTPException(409, "Scan this source again in this session to download it")
        with model_lock:
            refs = embed_references(LocalFolderSource(refs_dir), get_embedder(), cache, max_side)
        table = cache.face_table(source_id, ekey())
        hits = [m for m in rank(table, refs, strategy, cache=cache, embedder=get_embedder(),
                                embedder_key=ekey()) if m.score >= threshold]
        fb = cache.feedback()
        hits = [m for m in hits if fb.get((m.stable_id, m.face_idx)) is not False]
        item_refs = [ItemRef(m.stable_id, m.name, m.link) for m in hits]
        buf = io.BytesIO()
        old_mode = getattr(src, "mode", None)
        if old_mode:
            src.mode = "original"  # full-resolution originals, not the scanning thumbnails
        try:
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
                used: set[str] = set()
                for ref, data in src.fetch(item_refs):
                    if isinstance(data, Exception):
                        continue
                    name = ref.display_name
                    while name in used:
                        name = "_" + name
                    used.add(name)
                    zf.writestr(name, data)
        finally:
            if old_mode:
                src.mode = old_mode
        buf.seek(0)
        return StreamingResponse(buf, media_type="application/zip", headers={
            "Content-Disposition": 'attachment; filename="findme-matches.zip"'})

    @app.get("/api/sources")
    def sources():
        return {"sources": [{"source_id": s, "n_images": n} for s, n in cache.sources()]}

    return app


def _ref(cache: Cache, source_id: str, stable_id: str) -> ItemRef:
    row = cache.item(source_id, stable_id)
    if not row:
        raise HTTPException(404, "unknown image")
    return ItemRef(stable_id, row[0], row[1])
