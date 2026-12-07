import zipfile

import pytest

from conftest import jpeg_bytes
from findme.sources.archive import ArchiveSource, safe_member_name
from findme.sources.base import SourceError, is_image_name, open_source


def test_lists_images_skips_junk_and_handles_nested(make_zip):
    img = jpeg_bytes()
    path = make_zip({
        "a.jpg": img, "day1/b.JPG": img, "day1/deep/c.png": img,
        "__MACOSX/day1/._b.JPG": b"junk", ".hidden.jpg": img, "day1/.DS_Store": b"x",
        "notes.txt": b"hi", "day1/": b"",
    })
    with ArchiveSource(path) as src:
        names = sorted(r.display_name for r in src.list_items())
        assert names == ["a.jpg", "day1/b.JPG", "day1/deep/c.png"]
        items = list(src)
        assert all(it.data == img for it in items)
        assert all(it.stable_id.startswith(f"archive:{src.archive_hash}:") for it in items)


def test_stable_id_depends_on_content(make_zip):
    a = make_zip({"x.jpg": jpeg_bytes((1, 2, 3))}, name="a.zip")
    b = make_zip({"x.jpg": jpeg_bytes((250, 2, 3))}, name="b.zip")
    with ArchiveSource(a) as sa, ArchiveSource(b) as sb:
        assert sa.list_items()[0].stable_id != sb.list_items()[0].stable_id


@pytest.mark.parametrize("name", ["../evil.jpg", "/etc/evil.jpg", "a/../../evil.jpg",
                                  "C:/evil.jpg", "..\\evil.jpg"])
def test_zip_slip_names_rejected(name):
    assert safe_member_name(name) is None


def test_zip_slip_members_never_listed(make_zip):
    path = make_zip({"../evil.jpg": jpeg_bytes(), "ok.jpg": jpeg_bytes()})
    with ArchiveSource(path) as src:
        assert [r.display_name for r in src.list_items()] == ["ok.jpg"]


def test_member_size_cap_enforced_on_bytes_read(tmp_path):
    # header claims a small size is not trusted: the read itself is capped
    path = tmp_path / "bomb.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.jpg", b"\0" * 2_000_000)  # compresses to ~2 KB
    with ArchiveSource(path, max_member_bytes=1_000_000) as src:
        refs = src.list_items()
        assert refs == []  # header size already over the cap
    with ArchiveSource(path, max_member_bytes=10_000_000, max_total_bytes=500_000) as src:
        [(_, res)] = list(src.fetch(src.list_items()))
        assert isinstance(res, SourceError)


def test_password_protected_zip_clear_error(make_zip):
    path = make_zip({"a.jpg": jpeg_bytes()}, encrypt={"a.jpg"})
    with ArchiveSource(path) as src, pytest.raises(SourceError, match="password"):
        src.list_items()


def test_not_an_archive(tmp_path):
    p = tmp_path / "fake.zip"
    p.write_bytes(b"hello world")
    with pytest.raises(SourceError, match="not a ZIP or RAR"):
        ArchiveSource(p)


def test_open_source_dispatch(make_zip, tmp_path):
    path = make_zip({"a.jpg": jpeg_bytes()})
    assert isinstance(open_source(str(path)), ArchiveSource)
    with pytest.raises(SourceError):
        open_source(str(tmp_path / "missing.zip"))


def test_is_image_name():
    assert is_image_name("x/y/IMG_1.JPEG")
    assert not is_image_name("x/.thumbs/a.jpg")
    assert not is_image_name("a.gif.txt")


def test_rar_without_backend_gives_install_hint(tmp_path, monkeypatch):
    p = tmp_path / "x.rar"
    p.write_bytes(b"Rar!\x1a\x07\x01\x00" + b"\0" * 32)
    monkeypatch.setattr("findme.sources.archive.rar_backend_available", lambda: False)
    with pytest.raises(SourceError, match="unrar"):
        ArchiveSource(p)
