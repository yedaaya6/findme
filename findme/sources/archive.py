"""ArchiveSource: images inside a ZIP or RAR archive.

Archives are treated as untrusted input:
- members are read into memory one at a time and never written to disk, so paths taken from
  the archive (``../../etc/passwd``, absolute paths) cannot escape anywhere (no zip-slip);
- per-member and total uncompressed sizes are capped, and the cap is enforced on the bytes
  actually read, not only on the (forgeable) size in the header (zip bombs);
- password-protected archives raise a clear SourceError.
"""
from __future__ import annotations

import hashlib
import posixpath
import shutil
import zipfile
from pathlib import Path
from typing import Iterator

from findme.sources.base import ImageSource, ItemRef, SourceError, is_image_name

MAX_MEMBER_BYTES = 64 * 1024 * 1024          # a single photo larger than this is suspicious
MAX_TOTAL_BYTES = 20 * 1024 * 1024 * 1024    # 20 GB of decompressed images per archive
MAX_MEMBERS = 100_000


def is_archive_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in {".zip", ".rar"}


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def safe_member_name(name: str) -> str | None:
    """Normalized display path for a member, or None if it is unsafe or not a file."""
    name = name.replace("\\", "/")
    norm = posixpath.normpath(name)
    if name.endswith("/") or norm.startswith("/") or norm == ".." or norm.startswith("../"):
        return None
    if len(norm) > 1 and norm[1] == ":":  # Windows drive letter
        return None
    return norm


class ArchiveSource(ImageSource):
    def __init__(self, path: str | Path, *, max_member_bytes: int = MAX_MEMBER_BYTES,
                 max_total_bytes: int = MAX_TOTAL_BYTES, link: str | None = None,
                 content_hash: str | None = None):
        self.path = Path(path)
        if not self.path.is_file():
            raise SourceError(f"Archive not found: {path}")
        self.max_member_bytes = max_member_bytes
        self.max_total_bytes = max_total_bytes
        self.link = link
        self.kind = self._detect_kind()
        self.archive_hash = content_hash or file_sha256(self.path)
        self.source_id = f"archive:{self.archive_hash}"
        self._archive = self._open()
        self._members: dict[str, str] = {}  # display name -> raw member name
        self._total_read = 0

    # -- opening -----------------------------------------------------------------------------
    def _detect_kind(self) -> str:
        with open(self.path, "rb") as f:
            magic = f.read(8)
        if magic.startswith(b"PK"):
            return "zip"
        if magic.startswith(b"Rar!\x1a\x07"):
            return "rar"
        raise SourceError(f"{self.path.name} is not a ZIP or RAR archive")

    def _open(self):
        if self.kind == "zip":
            try:
                return zipfile.ZipFile(self.path)
            except zipfile.BadZipFile as e:
                raise SourceError(f"Corrupt ZIP archive: {e}") from e
        return self._open_rar()

    def _open_rar(self):
        try:
            import rarfile
        except ImportError as e:
            raise SourceError("RAR support needs the 'rarfile' package: pip install rarfile") from e
        if not rar_backend_available():
            raise SourceError(
                "Reading RAR archives needs an external tool: install 'unrar', '7z' (p7zip) or "
                "'bsdtar' (libarchive). e.g. `sudo apt install unrar` / `brew install rar` / "
                "`brew install p7zip`. See README.")
        try:
            rf = rarfile.RarFile(self.path)
        except rarfile.PasswordRequired as e:
            raise SourceError("This RAR archive is password-protected; that is not supported") from e
        except rarfile.Error as e:
            raise SourceError(f"Cannot open RAR archive: {e}") from e
        if rf.needs_password():
            raise SourceError("This RAR archive is password-protected; that is not supported")
        return rf

    # -- listing -----------------------------------------------------------------------------
    def list_items(self) -> list[ItemRef]:
        infos = self._archive.infolist()
        if len(infos) > MAX_MEMBERS:
            raise SourceError(f"Archive has {len(infos)} entries; the limit is {MAX_MEMBERS}")
        refs: list[ItemRef] = []
        encrypted_images = 0
        for info in infos:
            raw = info.filename
            name = safe_member_name(raw)
            if name is None or not is_image_name(name):
                continue
            if self._is_encrypted(info):
                encrypted_images += 1
                continue
            if info.file_size > self.max_member_bytes:
                continue  # header already says it is too big
            self._members[name] = raw
            refs.append(ItemRef(f"{self.source_id}:{name}", name, self.link))
        if encrypted_images and not refs:
            raise SourceError("This archive is password-protected; that is not supported")
        return refs

    def _is_encrypted(self, info) -> bool:
        if self.kind == "zip":
            return bool(info.flag_bits & 0x1)
        return bool(getattr(info, "needs_password", lambda: False)())

    # -- reading -----------------------------------------------------------------------------
    def read_member(self, name: str) -> bytes:
        raw = self._members.get(name)
        if raw is None:
            raise SourceError(f"No such image in archive: {name}")
        if self._total_read >= self.max_total_bytes:
            raise SourceError("Archive exceeds the total uncompressed size limit")
        limit = min(self.max_member_bytes, self.max_total_bytes - self._total_read)
        try:
            with self._archive.open(raw) as f:
                data = f.read(limit + 1)
        except RuntimeError as e:  # zipfile raises RuntimeError for encrypted members
            raise SourceError(f"Cannot read {name}: {e}") from e
        except Exception as e:
            if type(e).__name__ in {"PasswordRequired", "BadRarFile", "RarCannotExec"}:
                raise SourceError(f"Cannot read {name}: {e}") from e
            raise
        if len(data) > limit:
            raise SourceError(f"{name} is larger than the size limit; skipped")
        self._total_read += len(data)
        return data

    def fetch(self, refs: list[ItemRef]) -> Iterator[tuple[ItemRef, bytes | Exception]]:
        for ref in refs:
            try:
                yield ref, self.read_member(ref.display_name)
            except (SourceError, OSError, zipfile.BadZipFile) as e:
                yield ref, e

    def close(self) -> None:
        self._archive.close()


def rar_backend_available() -> bool:
    return any(shutil.which(tool) for tool in ("unrar", "7z", "7zz", "bsdtar", "unar"))
