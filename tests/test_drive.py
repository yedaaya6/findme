import pytest
import requests

from conftest import jpeg_bytes
from findme.sources.base import SourceError
from findme.sources.drive import DriveFolderSource, parse_drive_id, thumb_url

FID = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"


@pytest.mark.parametrize("url", [
    f"https://drive.google.com/drive/folders/{FID}",
    f"https://drive.google.com/drive/folders/{FID}?usp=sharing",
    f"https://drive.google.com/drive/u/1/folders/{FID}",
    f"https://drive.google.com/open?id={FID}",
    f"https://drive.google.com/file/d/{FID}/view?usp=drive_link",
    FID,
])
def test_parse_drive_id(url):
    assert parse_drive_id(url) == FID


def test_parse_drive_id_bad():
    with pytest.raises(SourceError):
        parse_drive_id("https://drive.google.com/drive/my-drive")


def test_thumb_url():
    assert thumb_url("https://lh3.googleusercontent.com/abc=s220", 1600).endswith("abc=s1600")
    assert thumb_url("https://lh3.googleusercontent.com/abc=s220-c", 1600).endswith("abc=s1600")


class FakeResp:
    def __init__(self, status=200, json=None, content=b""):
        self.status_code, self._json, self.content = status, json, content

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


def _file(fid, name, mime="image/jpeg", thumb=True):
    return {"id": fid, "name": name, "mimeType": mime, "modifiedTime": "2026-01-01T00:00:00Z",
            "thumbnailLink": f"https://lh3.example/{fid}=s220" if thumb else None}


def make_source(monkeypatch, routes, mode="auto"):
    calls = []

    def fake_get(self, url, params=None, timeout=None, stream=False):
        calls.append((url, dict(params or {})))
        return routes(url, params or {})

    monkeypatch.setattr(requests.Session, "get", fake_get)
    monkeypatch.setattr("time.sleep", lambda s: None)
    src = DriveFolderSource(f"https://drive.google.com/drive/folders/{FID}", api_key="k",
                            mode=mode, workers=4)
    return src, calls


def test_lists_with_pagination_and_subfolders(monkeypatch):
    img = jpeg_bytes()

    def routes(url, params):
        q = params.get("q", "")
        if url.endswith("/files") and FID in q:
            if params.get("pageToken") != "p2":
                return FakeResp(json={"files": [_file("a", "a.jpg"),
                                                 _file("sub", "day2", "application/vnd.google-apps.folder")],
                                      "nextPageToken": "p2"})
            return FakeResp(json={"files": [_file("b", "b.jpg")]})
        if url.endswith("/files") and "'sub'" in q:
            return FakeResp(json={"files": [_file("c", "c.jpg", thumb=False)]})
        if "lh3.example" in url:
            return FakeResp(content=img)
        if url.endswith("/files/c") and params.get("alt") == "media":
            return FakeResp(content=img)
        raise AssertionError(url)

    src, calls = make_source(monkeypatch, routes)
    refs = src.list_items()
    assert [r.display_name for r in refs] == ["a.jpg", "b.jpg", "day2/c.jpg"]
    assert all(r.stable_id.endswith(":s1600") for r in refs)
    got = dict((r.display_name, d) for r, d in src.fetch(refs))
    assert all(d == img for d in got.values())
    assert src.stats["thumb_ok"] == 2 and src.stats["original"] == 1
    assert any("=s1600" in u for u, _ in calls)


def test_thumbnail_failure_falls_back_to_original(monkeypatch):
    img = jpeg_bytes()

    def routes(url, params):
        if url.endswith("/files"):
            return FakeResp(json={"files": [_file("a", "a.jpg")]})
        if "lh3.example" in url:
            return FakeResp(status=404)
        return FakeResp(content=img)

    src, _ = make_source(monkeypatch, routes)
    [(ref, data)] = list(src.fetch(src.list_items()))
    assert data == img and src.stats["thumb_failed"] == 1 and src.stats["original"] == 1


def test_retries_on_429_then_succeeds(monkeypatch):
    img = jpeg_bytes()
    n = {"media": 0}

    def routes(url, params):
        if url.endswith("/files"):
            return FakeResp(json={"files": [_file("a", "a.jpg", thumb=False)]})
        n["media"] += 1
        return FakeResp(status=429) if n["media"] < 3 else FakeResp(content=img)

    src, _ = make_source(monkeypatch, routes)
    [(_, data)] = list(src.fetch(src.list_items()))
    assert data == img and n["media"] == 3


def test_not_found_is_friendly(monkeypatch):
    src, _ = make_source(monkeypatch, lambda u, p: FakeResp(status=404, json={}))
    with pytest.raises(SourceError, match="Anyone with the link"):
        src.list_items()
