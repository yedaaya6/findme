"""ImageSource interface: the pipeline, cache and gallery don't care where images come from."""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class SourceError(Exception):
    """A user-facing error about an input source (bad link, password-protected archive, ...)."""


@dataclass(frozen=True)
class ImageItem:
    stable_id: str            # cache key: never changes for the same image content/version
    display_name: str         # what the gallery shows (file name or member path)
    data: bytes               # encoded image bytes
    link: str | None = None   # link to the original (Drive), or None


@dataclass(frozen=True)
class ItemRef:
    """A cheap handle to an image, listed before any bytes are fetched.

    Lets the pipeline skip cached items without downloading them.
    """
    stable_id: str
    display_name: str
    link: str | None = None


class ImageSource(ABC):
    """Lists image references cheaply, then fetches bytes on demand."""

    #: identifies the source as a whole (folder id, archive hash) for storing scan results
    source_id: str

    @abstractmethod
    def list_items(self) -> list[ItemRef]:
        ...

    @abstractmethod
    def fetch(self, refs: list[ItemRef]) -> Iterator[tuple[ItemRef, bytes | Exception]]:
        """Yield (ref, bytes) for each ref, or (ref, exception) on failure. Order may differ."""

    def __iter__(self) -> Iterator[ImageItem]:
        refs = self.list_items()
        for ref, data in self.fetch(refs):
            if isinstance(data, Exception):
                continue
            yield ImageItem(ref.stable_id, ref.display_name, data, ref.link)

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def is_image_name(name: str) -> bool:
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    if not base or base.startswith("."):
        return False
    parts = name.replace("\\", "/").split("/")
    if any(p == "__MACOSX" or p.startswith(".") for p in parts[:-1]):
        return False
    return os.path.splitext(base)[1].lower() in IMAGE_EXTENSIONS


def open_source(spec: str, api_key: str | None = None, **kwargs) -> ImageSource:
    """Pick a source from a CLI argument: Drive folder/file URL, archive path, or local folder."""
    from findme.sources.archive import ArchiveSource, is_archive_path
    from findme.sources.drive import looks_like_drive_url, open_drive_link
    from findme.sources.local import LocalFolderSource

    if looks_like_drive_url(spec):
        return open_drive_link(spec, api_key=api_key, **kwargs)
    path = Path(spec).expanduser()
    if path.is_dir():
        return LocalFolderSource(path)
    if path.is_file() and is_archive_path(path):
        return ArchiveSource(path)
    if path.exists():
        raise SourceError(f"Unsupported input file: {spec} (expected .zip or .rar)")
    raise SourceError(f"Not a Drive link, archive, or folder: {spec}")
