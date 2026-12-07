"""Check whether Drive thumbnailLink=s1600 works with an API key for public files.

Standard library only. Usage:
    FINDME_DRIVE_API_KEY=... python3 check_thumbnails.py <public-drive-folder-url>
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

key = os.environ.get("FINDME_DRIVE_API_KEY") or sys.exit("set FINDME_DRIVE_API_KEY")
url = sys.argv[1] if len(sys.argv) > 1 else sys.exit("usage: check_thumbnails.py <folder-url>")
folder = re.search(r"/folders/([A-Za-z0-9_-]+)", url).group(1)
q = urllib.parse.urlencode({
    "q": f"'{folder}' in parents and mimeType contains 'image/' and trashed = false",
    "fields": "files(id,name,size,thumbnailLink)", "pageSize": 5, "key": key})
files = json.load(urllib.request.urlopen(f"https://www.googleapis.com/drive/v3/files?{q}"))["files"]
ok = 0
for f in files:
    link = f.get("thumbnailLink")
    if not link:
        print(f"{f['name']}: no thumbnailLink")
        continue
    t = re.sub(r"=s\d+(-[a-z0-9-]+)?$", "=s1600", link)
    t0 = time.time()
    try:
        r = urllib.request.urlopen(t)
        data = r.read()
        is_jpeg = data[:3] == b"\xff\xd8\xff"
        ok += r.status == 200 and is_jpeg
        print(f"{f['name']}: HTTP {r.status}, {len(data) / 1e3:.0f} KB thumbnail vs "
              f"{int(f.get('size', 0)) / 1e6:.1f} MB original, {time.time() - t0:.2f}s, "
              f"{'JPEG' if is_jpeg else r.headers.get('Content-Type')}")
    except Exception as e:
        print(f"{f['name']}: FAILED {e}")
print(f"\nRESULT: thumbnailLink=s1600 worked for {ok}/{len(files)} files")
