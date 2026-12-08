"""Per-user data folder and settings, so the tool behaves the same from any working folder.

Default locations (override with the FINDME_HOME environment variable):
- Windows: %LOCALAPPDATA%\\findme
- macOS:   ~/Library/Application Support/findme
- Linux:   $XDG_DATA_HOME/findme or ~/.local/share/findme

It holds the cache, reference photos, previews, uploads and settings.env (the Drive API key).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

KEY_NAME = "FINDME_DRIVE_API_KEY"


def data_dir() -> Path:
    if os.environ.get("FINDME_HOME"):
        d = Path(os.environ["FINDME_HOME"]).expanduser()
    elif sys.platform == "win32":
        d = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "findme"
    elif sys.platform == "darwin":
        d = Path.home() / "Library" / "Application Support" / "findme"
    else:
        d = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "findme"
    d.mkdir(parents=True, exist_ok=True)
    return d


def settings_path() -> Path:
    return data_dir() / "settings.env"


def _read_env_file(path: Path, name: str) -> str | None:
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            k, _, v = line.strip().partition("=")
            if k.strip() == name and v.strip():
                return v.strip().strip('"').strip("'")
    except OSError:
        pass
    return None


def get_setting(name: str) -> str | None:
    """Environment first, then ./.env (developer setup), then the per-user settings file."""
    return (os.environ.get(name) or _read_env_file(Path(".env"), name)
            or _read_env_file(settings_path(), name))


def set_setting(name: str, value: str) -> None:
    path = settings_path()
    lines = []
    if path.exists():
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                 if ln.partition("=")[0].strip() != name]
    lines.append(f"{name}={value.strip()}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
