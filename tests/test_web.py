import io
import zipfile

from fastapi.testclient import TestClient

from conftest import jpeg_bytes
from findme.web.app import create_app


def test_end_to_end_archive_flow(tmp_path, fake_embedder, make_zip):
    app = create_app(data_dir=tmp_path / "d", embedder=fake_embedder)
    c = TestClient(app)
    assert "findme" in c.get("/").text

    r = c.post("/api/refs", files=[("files", ("me.jpg", jpeg_bytes((250, 0, 0)), "image/jpeg"))])
    assert r.status_code == 200 and [x["name"] for x in r.json()["refs"]] == ["me.jpg"]
    assert c.get("/api/refs/image", params={"name": "me.jpg"}).status_code == 200
    assert c.get("/api/refs/image", params={"name": "../cache.sqlite"}).status_code == 404
    st = c.post("/api/refs/choice", json={"name": "me.jpg", "face_idx": 0}).json()
    assert st["refs"][0]["how"] == "chosen by you"

    archive = make_zip({"red.jpg": jpeg_bytes((240, 10, 10)), "blue.jpg": jpeg_bytes((0, 0, 250))})
    r = c.post("/api/scan", files={"archive": ("photos.zip", archive.read_bytes(), "application/zip")})
    job_id = r.json()["job_id"]
    for _ in range(200):
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["state"] in ("done", "error"):
            break
        import time; time.sleep(0.02)
    assert j["state"] == "done", j
    sid = j["source_id"]

    res = c.get("/api/results", params={"source_id": sid}).json()
    assert [x["name"] for x in res["results"]] == ["red.jpg", "blue.jpg"]
    top = res["results"][0]
    assert c.get("/api/preview", params={"stable_id": top["stable_id"]}).status_code == 200

    assert c.post("/api/feedback", json={"stable_id": top["stable_id"], "face_idx": 0,
                                         "is_me": True}).json()["ok"]
    res = c.get("/api/results", params={"source_id": sid}).json()
    assert res["results"][0]["feedback"] is True

    r = c.get("/api/download", params={"source_id": sid, "threshold": 0.99})
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert names == ["red.jpg"]


def test_bad_inputs(tmp_path, fake_embedder):
    c = TestClient(create_app(data_dir=tmp_path / "d", embedder=fake_embedder))
    assert c.post("/api/scan", data={"url": ""}).status_code == 400
    r = c.post("/api/scan", files={"archive": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400


def test_settings_store_key_in_data_dir(tmp_path, fake_embedder):
    from findme import config

    c = TestClient(create_app(embedder=fake_embedder))
    assert c.get("/api/settings").json()["has_drive_key"] is False
    assert c.post("/api/settings", json={"drive_api_key": "nope"}).status_code == 400
    key = "AIza" + "x" * 35
    assert c.post("/api/settings", json={"drive_api_key": key}).json()["has_drive_key"]
    assert config.get_setting(config.KEY_NAME) == key
    assert config.settings_path().parent == tmp_path / "findme-home"
