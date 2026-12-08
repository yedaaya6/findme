"""Face detection + embedding behind a swappable Embedder interface.

v1 uses InsightFace buffalo_l (SCRFD-10G detector + ArcFace R50 trained on WebFace600K, 512-d).
A later in-house model (ResNet + ArcFace loss) plugs in by implementing ``Embedder``.
"""
from __future__ import annotations

import io
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

# insightface calls a scikit-image API that is deprecated (harmless; noisy in the CLI)
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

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
    crop: bytes | None = None               # aligned 112x112 face, JPEG (cascade embedders)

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

    #: cascade embedders re-embed promising faces with a stronger model; others don't
    has_rerank: bool = False

    def rerank(self, crops: list[bytes]) -> np.ndarray:
        """Second-stage embeddings (N, D2) for stored aligned face crops."""
        raise NotImplementedError


def set_threads(model, threads: int | None, providers: list[str]) -> None:
    """Recreate an insightface model's ONNX session with a fixed thread count.

    onnxruntime's default thread pool is a poor fit for hybrid laptop CPUs (2 performance + 8
    efficiency cores): on an i7-1355U, 4 threads made detection 2.7x faster than the default,
    and several single-threaded worker processes beat one multi-threaded process by 2x.
    """
    if not threads:
        return
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    model.session = ort.InferenceSession(model.model_file, sess_options=so, providers=providers)


def uses_gpu(providers: list[str]) -> bool:
    return providers[0] != "CPUExecutionProvider"


def pick_providers() -> list[str]:
    """Use a GPU when onnxruntime has one (CUDA on NVIDIA, DirectML on any Windows GPU,
    CoreML on Apple), otherwise the CPU."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"]
    return [p for p in preferred if p in available] + ["CPUExecutionProvider"]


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
                 min_face_px: int = 20, providers: list[str] | None = None,
                 threads: int | None = None):
        from insightface.app import FaceAnalysis

        providers = providers or pick_providers()
        self.providers = providers
        self.model = model
        self.det_size = det_size
        self.min_face_px = min_face_px
        self.name = f"insightface-{model}-det{det_size}"
        self._app = FaceAnalysis(name=model, allowed_modules=["detection", "recognition"],
                                 providers=providers)
        self._app.prepare(ctx_id=-1, det_size=(det_size, det_size), det_thresh=det_thresh)
        for m in self._app.models.values():
            set_threads(m, threads, providers)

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


class CascadeEmbedder(Embedder):
    """Two-stage recognition: cheap embeddings for every face, strong ones only where needed.

    Profiling a real event folder (9 faces per photo) showed ~80% of the time in the ArcFace
    R50 recognition network (~80 ms per face on a CPU) and ~11% in detection. Here:

    - stage 1, at scan time: SCRFD-10G detection + MobileFaceNet (w600k_mbf, ~6 ms per face)
      for every face; the aligned 112x112 crop is kept (JPEG, ~5 KB) in the cache;
    - stage 2, at search time: R50 embeddings only for faces whose stage-1 score clears a low
      candidate bar (see ``findme.matching.score_faces``), computed from the stored crops, so
      no image is downloaded twice and the result is cached for the next search.

    On a sample of the event folder, stage-1 and R50 scores correlate at 0.986 and every
    photo the R50 pipeline matched scores >= 0.39 under MobileFaceNet, while the best
    non-match scores 0.20.
    """
    has_rerank = True
    dim = 512

    def __init__(self, det_size: int = 640, det_thresh: float = 0.5, min_face_px: int = 20,
                 providers: list[str] | None = None, threads: int | None = None):
        from insightface.app import FaceAnalysis
        from insightface.model_zoo import get_model
        from insightface.utils import ensure_available

        providers = providers or pick_providers()
        self.providers = providers
        self.det_size = det_size
        self.min_face_px = min_face_px
        self.name = f"cascade-mbf-r50-det{det_size}"
        # buffalo_l: SCRFD-10G detector + R50 recognizer; buffalo_s: MobileFaceNet recognizer
        app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                           providers=providers)
        app.prepare(ctx_id=-1, det_size=(det_size, det_size), det_thresh=det_thresh)
        self._det = app.models["detection"]
        self._strong = app.models["recognition"]
        small_dir = ensure_available("models", "buffalo_s", root="~/.insightface")
        self._fast = get_model(f"{small_dir}/w600k_mbf.onnx", providers=providers)
        self._fast.prepare(ctx_id=-1)
        for m in (self._det, self._strong, self._fast):
            set_threads(m, threads, providers)

    def detect_and_embed(self, rgb: np.ndarray) -> list[Face]:
        import cv2
        from insightface.utils import face_align

        h, w = rgb.shape[:2]
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        boxes, kps = self._det.detect(bgr, max_num=0, metric="default")
        keep = [i for i, b in enumerate(boxes)
                if min(b[2] - b[0], b[3] - b[1]) >= self.min_face_px]
        if not keep:
            return []
        crops = [face_align.norm_crop(bgr, landmark=kps[i], image_size=112) for i in keep]
        embs = _l2(self._fast.get_feat(crops))
        faces = []
        for i, crop, emb in zip(keep, crops, embs):
            x1, y1, x2, y2, score = (float(v) for v in boxes[i])
            ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            faces.append(Face((max(0.0, x1 / w), max(0.0, y1 / h), min(1.0, x2 / w),
                               min(1.0, y2 / h)), score, emb, jpg.tobytes() if ok else None))
        return faces

    def rerank(self, crops: list[bytes]) -> np.ndarray:
        import cv2

        if not crops:
            return np.zeros((0, 512), dtype=np.float32)
        imgs = [cv2.imdecode(np.frombuffer(c, np.uint8), cv2.IMREAD_COLOR) for c in crops]
        out = []
        for i in range(0, len(imgs), 64):
            out.append(self._strong.get_feat(imgs[i:i + 64]))
        return _l2(np.concatenate(out))


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


MODELS = ("cascade", "accurate", "fast")


def make_embedder(name: str = "cascade", **kwargs) -> Embedder:
    """cascade (default): MobileFaceNet for all faces, R50 for candidates.
    accurate: R50 for every face (the v1 pipeline). fast: buffalo_s end to end."""
    if name == "cascade":
        emb = CascadeEmbedder(**kwargs)
    elif name in ("accurate", "insightface"):
        emb = InsightFaceEmbedder(model="buffalo_l", **kwargs)
    elif name == "fast":
        emb = InsightFaceEmbedder(model="buffalo_s", **kwargs)
    else:
        raise ValueError(f"Unknown model {name!r}; choose from {MODELS}")
    emb.spec = (name, {k: v for k, v in kwargs.items() if k != "threads"})  # for worker processes
    return emb
