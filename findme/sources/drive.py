"""DriveFolderSource: images in a public ("anyone with the link") Google Drive folder.

Uses the official Drive API v3 with an API key; no OAuth, no gdown, no HTML scraping.
Two download modes:
- ``thumb``: the file's ``thumbnailLink`` with an ``=s1600`` size suffix (~10x less data);
- ``original``: ``files.get?alt=media`` (full resolution; the pipeline resizes locally).
``auto`` tries ``thumb`` per file and falls back to ``original``.
"""
from __future__ import annotations

import io
import os
import random
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Iterator
from urllib.parse import parse_qs, urlparse

import requests

from findme.sources.base import ImageSource, ItemRef, SourceError

API = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"
ARCHIVE_MIMES = {"application/zip", "application/x-zip-compressed", "application/x-rar-compressed",
                 "application/vnd.rar", "application/x-rar"}
RETRY_STATUS = {403, 429, 500, 502, 503, 504}
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,}$")


def looks_like_drive_url(s: str) -> bool:
    return "drive.google.com" in s or "docs.google.com" in s


def parse_drive_id(url: str) -> str:
    """Extract the file/folder id from the many Drive URL shapes (or accept a bare id)."""
    url = url.strip()
    if _ID_RE.match(url):
        return url
    parsed = urlparse(url)
    m = re.search(r"/(?:folders|d)/([A-Za-z0-9_-]{10,})", parsed.path)
    if m:
        return m.group(1)
    qs = parse_qs(parsed.query)
    if "id" in qs and _ID_RE.match(qs["id"][0]):
        return qs["id"][0]
    raise SourceError(f"Could not find a Drive folder or file id in: {url}")


def get_api_key(api_key: str | None = None) -> str:
    key = api_key or os.environ.get("FINDME_DRIVE_API_KEY") or _read_dotenv("FINDME_DRIVE_API_KEY")
    if not key:
        raise SourceError("A Google Drive API key is required: set FINDME_DRIVE_API_KEY "
                          "in the environment or in a .env file (see .env.example)")
    return key


def _read_dotenv(name: str) -> str | None:
    try:
        with open(".env", encoding="utf-8") as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k.strip() == name and v.strip():
                    return v.strip().strip('"').strip("'")
    except OSError:
        pass
    return None


class DriveClient:
    """Thin Drive v3 client: API key auth, connection pooling, retry with backoff."""

    def __init__(self, api_key: str, max_retries: int = 5, pool: int = 32, timeout: float = 60):
        self.api_key = api_key
        self.max_retries = max_retries
        self.timeout = timeout
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=pool, pool_maxsize=pool)
        self.session.mount("https://", adapter)

    def get(self, url: str, params: dict | None = None, with_key: bool = True,
            stream: bool = False, retries: int | None = None) -> requests.Response:
        params = dict(params or {})
        max_retries = self.max_retries if retries is None else retries
        if with_key:
            params["key"] = self.api_key
        delay = 1.0
        for attempt in range(max_retries + 1):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout, stream=stream)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == max_retries:
                    raise
            else:
                if r.status_code < 400:
                    return r
                retryable = r.status_code in RETRY_STATUS and not _is_permanent_403(r)
                if not retryable or attempt == max_retries:
                    r.raise_for_status()
            time.sleep(delay + random.uniform(0, delay))  # exponential backoff with jitter
            delay = min(delay * 2, 32)
        raise AssertionError("unreachable")

    def file_meta(self, file_id: str) -> dict:
        try:
            return self.get(f"{API}/files/{file_id}", {
                "fields": "id,name,mimeType,modifiedTime,size,webViewLink",
                "supportsAllDrives": "true"}).json()
        except requests.HTTPError as e:
            raise _friendly(e, file_id) from e

    def list_children(self, folder_id: str) -> Iterator[dict]:
        q = (f"'{folder_id}' in parents and trashed = false and "
             f"(mimeType contains 'image/' or mimeType = '{FOLDER_MIME}')")
        page_token = None
        while True:
            params = {
                "q": q, "pageSize": 1000, "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
                "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,size,"
                          "thumbnailLink,webViewLink,imageMediaMetadata(width,height))",
            }
            if page_token:
                params["pageToken"] = page_token
            try:
                data = self.get(f"{API}/files", params).json()
            except requests.HTTPError as e:
                raise _friendly(e, folder_id) from e
            yield from data.get("files", [])
            page_token = data.get("nextPageToken")
            if not page_token:
                return

    def download_media(self, file_id: str) -> bytes:
        r = self.get(f"{API}/files/{file_id}", {"alt": "media", "supportsAllDrives": "true"})
        return r.content


def _is_permanent_403(r: requests.Response) -> bool:
    """403s that retrying won't fix (vs. rate limit 403s)."""
    if r.status_code != 403:
        return False
    try:
        reasons = {e.get("reason") for e in r.json()["error"].get("errors", [])}
    except Exception:
        return False
    return not reasons & {"rateLimitExceeded", "userRateLimitExceeded"}


def _friendly(e: requests.HTTPError, target: str) -> SourceError:
    code = e.response.status_code if e.response is not None else None
    if code == 404:
        return SourceError(f"Drive item {target} not found. Is it shared as "
                           "'Anyone with the link'?")
    if code in (400, 403):
        detail = ""
        try:
            detail = e.response.json()["error"]["message"]
        except Exception:
            pass
        return SourceError(f"Drive refused the request ({code}): {detail or e}. Check the API "
                           "key, that the Drive API is enabled, and that the item is public.")
    return SourceError(f"Drive request failed: {e}")


@dataclass
class _DriveFile:
    ref: ItemRef
    file_id: str
    thumbnail: str | None


def thumb_url(thumbnail_link: str, size: int) -> str:
    """Rewrite the size suffix of a Drive thumbnailLink (``...=s220`` -> ``...=s1600``)."""
    if re.search(r"=s\d+(-[a-z0-9-]+)?$", thumbnail_link):
        return re.sub(r"=s\d+(-[a-z0-9-]+)?$", f"=s{size}", thumbnail_link)
    return f"{thumbnail_link}=s{size}"


class DriveFolderSource(ImageSource):
    def __init__(self, url: str, api_key: str | None = None, *, mode: str = "auto",
                 thumb_size: int = 1600, workers: int = 24, recursive: bool = True):
        if mode not in {"auto", "thumb", "original"}:
            raise ValueError(f"bad mode {mode}")
        self.folder_id = parse_drive_id(url)
        self.client = DriveClient(get_api_key(api_key), pool=workers)
        self.mode = mode
        self.thumb_size = thumb_size
        self.workers = workers
        self.recursive = recursive
        self.source_id = f"drive:{self.folder_id}"
        # the download variant is part of the cache key: s1600 thumbs and originals give
        # different detections
        self.variant = "original" if mode == "original" else f"s{thumb_size}"
        self._files: dict[str, _DriveFile] = {}
        self.stats = {"thumb_ok": 0, "thumb_failed": 0, "original": 0, "bytes": 0}
        self._lock = threading.Lock()

    def list_items(self) -> list[ItemRef]:
        refs = []
        stack = [("", self.folder_id)]
        seen = set()
        while stack:
            prefix, fid = stack.pop()
            if fid in seen:
                continue
            seen.add(fid)
            for f in self.client.list_children(fid):
                name = prefix + f["name"]
                if f["mimeType"] == FOLDER_MIME:
                    if self.recursive:
                        stack.append((name + "/", f["id"]))
                    continue
                stable = f"drive:{f['id']}:{f.get('modifiedTime', '')}:{self.variant}"
                link = f.get("webViewLink") or f"https://drive.google.com/file/d/{f['id']}/view"
                ref = ItemRef(stable, name, link)
                self._files[stable] = _DriveFile(ref, f["id"], f.get("thumbnailLink"))
                refs.append(ref)
        refs.sort(key=lambda r: r.display_name)
        return refs

    def _fetch_one(self, ref: ItemRef) -> bytes:
        df = self._files[ref.stable_id]
        if self.mode in ("auto", "thumb") and df.thumbnail:
            try:
                # few retries: a thumbnail that fails falls back to the original anyway
                data = self.client.get(thumb_url(df.thumbnail, self.thumb_size),
                                       with_key=False, retries=1).content
                if _looks_like_image(data):
                    with self._lock:
                        self.stats["thumb_ok"] += 1
                        self.stats["bytes"] += len(data)
                    return data
            except requests.RequestException:
                pass
            with self._lock:
                self.stats["thumb_failed"] += 1
            if self.mode == "thumb":
                raise SourceError(f"thumbnail unavailable for {ref.display_name}")
        data = self.client.download_media(df.file_id)
        with self._lock:
            self.stats["original"] += 1
            self.stats["bytes"] += len(data)
        return data

    def fetch(self, refs: list[ItemRef]) -> Iterator[tuple[ItemRef, bytes | Exception]]:
        if not refs:
            return
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self._fetch_one, r): r for r in refs}
            for fut in as_completed(futures):
                ref = futures[fut]
                try:
                    yield ref, fut.result()
                except Exception as e:  # one bad file must not kill the scan
                    yield ref, e


def _looks_like_image(data: bytes) -> bool:
    return data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or \
        data[:4] == b"RIFF" or data[:6] in (b"GIF87a", b"GIF89a")


def open_drive_link(url: str, api_key: str | None = None, **kwargs) -> ImageSource:
    """A Drive URL may point at a folder or at a single shared ZIP/RAR archive."""
    from findme.sources.archive import ArchiveSource

    item_id = parse_drive_id(url)
    client = DriveClient(get_api_key(api_key))
    meta = client.file_meta(item_id)
    if meta["mimeType"] == FOLDER_MIME:
        return DriveFolderSource(url, api_key=api_key, **kwargs)
    name = meta.get("name", "")
    if meta["mimeType"] in ARCHIVE_MIMES or name.lower().endswith((".zip", ".rar")):
        suffix = ".rar" if name.lower().endswith(".rar") else ".zip"
        tmp = tempfile.NamedTemporaryFile(prefix="findme-", suffix=suffix, delete=False)
        r = client.get(f"{API}/files/{item_id}", {"alt": "media", "supportsAllDrives": "true"},
                       stream=True)
        with tmp:
            for chunk in r.iter_content(1 << 20):
                tmp.write(chunk)
        link = meta.get("webViewLink")
        return ArchiveSource(tmp.name, link=link)
    raise SourceError(f"Drive item '{name}' is neither a folder nor a ZIP/RAR archive")


def probe_thumbnails(url: str, api_key: str | None = None, n: int = 5,
                     size: int = 1600) -> dict:
    """Verify-early check: does thumbnailLink=s<size> work with an API key for public files?"""
    from PIL import Image

    src = DriveFolderSource(url, api_key=api_key, mode="thumb", thumb_size=size)
    refs = src.list_items()[:n]
    out = {"files_listed": len(src._files), "probed": []}
    for ref in refs:
        df = src._files[ref.stable_id]
        row = {"name": ref.display_name, "has_thumbnail_link": bool(df.thumbnail)}
        if df.thumbnail:
            t0 = time.perf_counter()
            try:
                r = src.client.get(thumb_url(df.thumbnail, size), with_key=False)
                img = Image.open(io.BytesIO(r.content))
                row.update(ok=True, status=r.status_code, bytes=len(r.content),
                           size=img.size, seconds=round(time.perf_counter() - t0, 2))
            except Exception as e:
                row.update(ok=False, error=f"{type(e).__name__}: {e}")
        t0 = time.perf_counter()
        try:
            data = src.client.download_media(df.file_id)
            img = Image.open(io.BytesIO(data))
            row.update(original_bytes=len(data), original_size=img.size,
                       original_seconds=round(time.perf_counter() - t0, 2))
        except Exception as e:
            row.update(original_error=f"{type(e).__name__}: {e}")
        out["probed"].append(row)
    return out
