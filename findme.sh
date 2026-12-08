#!/usr/bin/env bash
# macOS / Linux: one-time setup if needed, then start the web page.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/findme ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install .
fi
exec .venv/bin/findme serve "$@"
