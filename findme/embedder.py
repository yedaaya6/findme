"""Face detection + embedding behind a swappable Embedder interface.

v1 uses InsightFace buffalo_l (SCRFD-10G detector + ArcFace R50 trained on WebFace600K, 512-d).
A later in-house model (ResNet + ArcFace loss) plugs in by implementing ``Embedder``.
"""
from __future__ import annotations

import io
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

try:  # HEIC support is optional
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except ImportError:
    pass


@dataclass
class Face:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2, normalized to [0, 1] of the image
    det_score: float
    embedding: np.ndarray                   # L2-normalized float32 vector

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class Embedder(ABC):
    #: unique id of model + settings; part of the cache key so results never mix
    name: str
    dim: int

    @abstractmethod
    def detect_and_embed(self, rgb: np.ndarray) -> list[Face]:
        """Find all faces in an RGB uint8 image and return normalized boxes + embeddings."""


def decode_image(data: bytes, max_side: int | None = 1600) -> np.ndarray:
    """Decode bytes to an RGB uint8 array, honoring EXIF rotation, optionally downscaled.

    Downscaling here makes originals and 1600px Drive thumbnails go through the same
    detector input, so the resolution trade-off is a single knob (``max_side``).
    """
    img = Image.open(io.BytesIO(data))
    if max_side and img.format == "JPEG":
        img.draft("RGB", (max_side, max_side))  # fast DCT-domain downscale for big JPEGs
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(img)


class InsightFaceEmbedder(Embedder):
    dim = 512

    def __init__(self, model: str = "buffalo_l", det_size: int = 640, det_thresh: float = 0.5,
                 min_face_px: int = 20, providers: list[str] | None = None):
        from insightface.app import FaceAnalysis

        self.model = model
        self.det_size = det_size
        self.min_face_px = min_face_px
        self.name = f"insightface-{model}-det{det_size}"
        self._app = FaceAnalysis(name=model, allowed_modules=["detection", "recognition"],
                                 providers=providers or ["CPUExecutionProvider"])
        self._app.prepare(ctx_id=-1, det_size=(det_size, det_size), det_thresh=det_thresh)

    def detect_and_embed(self, rgb: np.ndarray) -> list[Face]:
        h, w = rgb.shape[:2]
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        faces = []
        for f in self._app.get(bgr):
            x1, y1, x2, y2 = (float(v) for v in f.bbox)
            if min(x2 - x1, y2 - y1) < self.min_face_px:
                continue  # too small for a reliable embedding
            emb = np.asarray(f.normed_embedding, dtype=np.float32)
            faces.append(Face(
                box=(max(0.0, x1 / w), max(0.0, y1 / h), min(1.0, x2 / w), min(1.0, y2 / h)),
                det_score=float(f.det_score), embedding=emb))
        return faces


def make_embedder(name: str = "insightface", **kwargs) -> Embedder:
    if name == "insightface":
        return InsightFaceEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder: {name}")
