import numpy as np
import pytest

from findme.cache import Cache, FaceTable
from findme.evaluate import average_precision, choose_threshold, pr_curve
from findme.matching import face_scores, l2norm, rank_images
from findme.pipeline import embed_references, scan
from findme.sources.local import LocalFolderSource


def test_max_vs_centroid():
    # two references that look different (beard / no beard): a face equal to one of them
    # scores 1.0 under max, but less under the centroid
    refs = l2norm(np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))
    face = l2norm(np.array([[1, 0, 0]], dtype=np.float32))
    assert face_scores(face, refs, "max")[0] == pytest.approx(1.0)
    assert face_scores(face, refs, "centroid")[0] == pytest.approx(np.sqrt(0.5))
    assert face_scores(face, refs, "mean")[0] == pytest.approx(0.5)


def test_rank_images_best_face_per_image():
    emb = l2norm(np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32))
    t = FaceTable(emb, ["img1", "img1", "img2"], np.array([0, 1, 0]),
                  np.zeros((3, 4), np.float32), np.ones(3, np.float32),
                  {"img1": "one.jpg", "img2": "two.jpg", "img3": "none.jpg"}, {}, 3)
    ranked = rank_images(t, np.array([[0, 1]], dtype=np.float32))
    assert [m.name for m in ranked] == ["one.jpg", "two.jpg"]
    assert ranked[0].face_idx == 1


def test_pr_curve_and_ap():
    scores = np.array([0.9, 0.8, 0.7, 0.3, -np.inf])
    labels = np.array([1, 0, 1, 0, 1], dtype=bool)
    thr, p, r = pr_curve(scores, labels)
    assert list(thr) == [0.9, 0.8, 0.7, 0.3]
    assert list(p) == pytest.approx([1, 0.5, 2 / 3, 0.5])
    assert list(r) == pytest.approx([1 / 3, 1 / 3, 2 / 3, 2 / 3])  # -inf positive never found
    assert average_precision(p, r) == pytest.approx(1 / 3 + (1 / 3) * (2 / 3))


def test_choose_threshold_margin():
    thr, p, r = pr_curve(np.array([0.9, 0.7, 0.2, 0.1]), np.array([1, 1, 0, 0], dtype=bool))
    c = choose_threshold(thr, p, r, 0.95)
    assert c["recall"] == 1.0 and c["precision"] == 1.0
    assert c["threshold"] == pytest.approx(0.45)  # midway between 0.7 and 0.2


def _write_imgs(d, colors):
    from PIL import Image

    d.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(colors):
        Image.new("RGB", (32, 32), c).save(d / f"{i}.jpg")


def test_scan_is_cached_on_rerun(tmp_path, fake_embedder):
    _write_imgs(tmp_path / "photos", [(255, 0, 0), (0, 255, 0), (0, 0, 255)])
    cache = Cache(tmp_path / "c.sqlite")
    src = LocalFolderSource(tmp_path / "photos")
    s1 = scan(src, fake_embedder, cache)
    assert (s1.processed, s1.cached, fake_embedder.calls) == (3, 0, 3)
    s2 = scan(src, fake_embedder, cache)
    assert (s2.processed, s2.cached, fake_embedder.calls) == (0, 3, 3)

    _write_imgs(tmp_path / "refs", [(250, 5, 5)])
    refs = embed_references(str(tmp_path / "refs"), fake_embedder, cache)
    from findme.pipeline import embedder_key
    table = cache.face_table(src.source_id, embedder_key(fake_embedder, 1600))
    ranked = rank_images(table, refs.embeddings)
    assert ranked[0].name == "0.jpg"


def test_feedback_roundtrip(tmp_path):
    c = Cache(tmp_path / "c.sqlite")
    c.set_feedback("x", 0, True)
    c.set_feedback("y", 1, False)
    c.set_feedback("y", 1, None)
    assert c.feedback() == {("x", 0): True}


def test_cascade_rescoring_uses_stage2_for_candidates_only(tmp_path):
    from findme.embedder import Embedder, Face
    from findme.matching import score_table

    class Cascade(Embedder):
        name, dim, has_rerank = "cas", 2, True

        def __init__(self):
            self.reranked = 0

        def detect_and_embed(self, rgb):
            return []

        def rerank(self, crops):
            self.reranked += len(crops)
            # stage 2 "sees" identity in the crop byte: b"me" -> [1, 0], else [0, 1]
            return np.array([[1.0, 0.0] if c == b"me" else [0.0, 1.0] for c in crops],
                            dtype=np.float32)

    cache = Cache(tmp_path / "c.sqlite")
    s1 = l2norm(np.array([[1, 0.2], [0.9, 0.5], [0, 1]], dtype=np.float32))
    cache.put("a", "cas", [Face((0, 0, 1, 1), 0.9, s1[0], b"me")])
    cache.put("b", "cas", [Face((0, 0, 1, 1), 0.9, s1[1], b"other")])
    cache.put("c", "cas", [Face((0, 0, 1, 1), 0.9, s1[2], b"me")])  # stage 1 too far: skipped
    cache.record_source("src", [("a", "a", None), ("b", "b", None), ("c", "c", None)])
    table = cache.face_table("src", "cas")

    class Refs:
        embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
        embeddings2 = np.array([[1.0, 0.0]], dtype=np.float32)

    emb = Cascade()
    sc = score_table(table, Refs(), cache=cache, embedder=emb, embedder_key="cas")
    assert sc[0] == pytest.approx(1.0) and sc[1] == pytest.approx(0.0)  # re-scored
    assert sc[2] < 0.25 and emb.reranked == 2
    score_table(table, Refs(), cache=cache, embedder=emb, embedder_key="cas")
    assert emb.reranked == 2  # stage-2 embeddings were cached


def test_adaptive_threshold_sits_above_impostors():
    from findme.matching import adaptive_threshold

    rng = np.random.default_rng(0)
    impostors = rng.normal(0.06, 0.05, 4000)
    genuine = rng.uniform(0.5, 0.8, 30)
    a = adaptive_threshold(np.r_[impostors, genuine], k=7)
    assert 0.35 < a["threshold"] < 0.5
    assert (genuine >= a["threshold"]).all() and (impostors >= a["threshold"]).mean() < 1e-3
    assert adaptive_threshold(np.array([0.1, 0.9]))["threshold"] == 0.35  # too few faces
