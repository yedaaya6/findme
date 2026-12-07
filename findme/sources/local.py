"""LocalFolderSource: a directory of images on disk (used for reference photos and eval sets)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

from findme.sources.base import ImageSource, ItemRef, is_image_name


class LocalFolderSource(ImageSource):
    def __init__(self, root: str | Path, recursive: bool = True):
        self.root = Path(root).expanduser().resolve()
        self.recursive = recursive
        self.source_id = "local:" + hashlib.sha1(str(self.root).encode()).hexdigest()[:16]

    def list_items(self) -> list[ItemRef]:
        pattern = "**/*" if self.recursive else "*"
        refs = []
        for p in sorted(self.root.glob(pattern)):
            rel = p.relative_to(self.root).as_posix()
            if p.is_file() and is_image_name(rel):
                st = p.stat()
                # path + mtime + size: changes when the file changes
                key = hashlib.sha1(f"{p}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()
                refs.append(ItemRef(f"local:{key}", rel, None))
        self._paths = {r.stable_id: self.root / r.display_name for r in refs}
        return refs

    def fetch(self, refs: list[ItemRef]) -> Iterator[tuple[ItemRef, bytes | Exception]]:
        for ref in refs:
            try:
                yield ref, (self.root / ref.display_name).read_bytes()
            except OSError as e:
                yield ref, e
