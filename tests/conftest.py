import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from findme.embedder import Embedder, Face


def jpeg_bytes(color=(200, 100, 50), size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


class FakeEmbedder(Embedder):
    """Deterministic stand-in: one 'face' whose embedding is derived from the mean color."""
    name = "fake"
    dim = 4

    def __init__(self):
        self.calls = 0

    def detect_and_embed(self, rgb):
        self.calls += 1
        v = np.r_[rgb.reshape(-1, 3).mean(axis=0), 1.0].astype(np.float32)
        return [Face((0.1, 0.1, 0.5, 0.5), 0.9, v / np.linalg.norm(v))]


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def make_zip(tmp_path):
    def _make(members: dict[str, bytes], name="a.zip", encrypt: set[str] = frozenset()):
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as zf:
            for n, data in members.items():
                zf.writestr(zipfile.ZipInfo(n), data)
        if encrypt:  # set the "encrypted" flag bit in local + central headers, like zip -P does
            raw = bytearray(path.read_bytes())
            for sig, off in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
                i = raw.find(sig)
                while i != -1:
                    raw[i + off] |= 0x1
                    i = raw.find(sig, i + 4)
            path.write_bytes(bytes(raw))
        return path
    return _make


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    """Never touch the real per-user data folder from tests."""
    monkeypatch.setenv("FINDME_HOME", str(tmp_path / "findme-home"))
    monkeypatch.delenv("FINDME_DRIVE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
