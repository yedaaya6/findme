# findme

Find every photo you appear in, from a public Google Drive folder or a ZIP/RAR archive, given a
few reference photos of yourself. Results show up in a local web gallery with a live threshold
slider, a box around the matched face, links back to Drive, and a ZIP download of the matches.

> Status: v1 in progress. Evaluation numbers on a real hand-labelled set are pending; the
> numbers below are pipeline benchmarks, not accuracy claims.

## Quick start (no programming needed)

**Windows**
1. Install [Python 3.10+](https://www.python.org/downloads/) (tick "Add python.exe to PATH").
2. Download this project (green **Code** button → **Download ZIP**) and unzip it.
3. Double-click **`install-windows.bat`** once (a few minutes), then **`findme.bat`** whenever
   you want to use it. The page opens in your browser.

**macOS / Linux:** run `./findme.sh` (it installs itself the first time).

In the page: upload a few photos of yourself (group photos are fine), then paste a public Google
Drive folder link or upload a ZIP/RAR of photos. Drive links need a free Google API key the first
time; the page explains how to get one and remembers it. Everything runs on your computer.

## How it works

```
ImageSource ──bytes──▶ decode (EXIF-rotate, ≤1600 px) ──▶ Embedder ──▶ SQLite cache
 (Drive / ZIP / RAR / folder)                         (SCRFD + ArcFace)     │
                                                                           ▼
            reference photos ──▶ Embedder ──▶ k × 512  ──▶  cosine, max over refs ──▶ gallery
```

- **Recognition:** InsightFace `buffalo_l` (SCRFD-10G detector + ArcFace R50, 512-d,
  L2-normalized, cosine similarity). No training in v1. All model code sits behind an
  `Embedder` interface (`findme/embedder.py`) so a self-trained model can be swapped in and
  compared on the same eval set.
- **Sources:** `ImageSource` (`findme/sources/`) lists cheap `ItemRef`s first and fetches bytes
  on demand, so cached images are never downloaded again.
  - `DriveFolderSource`: Drive API v3 with an API key (public "anyone with the link" folders),
    pagination, subfolders, 24 concurrent downloads, exponential backoff with jitter on
    403-rate-limit/429/5xx. Downloads the `thumbnailLink` at `=s1600` and falls back to
    `files.get?alt=media` per file.
  - `ArchiveSource`: ZIP (stdlib) and RAR (`rarfile` + an external tool). Members are read in
    memory one at a time, never extracted, so archive paths can't escape (no zip-slip). Per-file
    and total uncompressed sizes are capped on the bytes actually read (zip bombs). Password
    protected archives give a clear error. `__MACOSX/`, hidden files and non-images are skipped.
  - A Drive link to a single shared `.zip`/`.rar` file is downloaded and opened as an archive.
- **Group photos as references:** you don't need solo photos of yourself. In reference photos
  with several people, the identity that recurs across the photos is taken as you
  (`findme/references.py`): each face gets a "support" count of other photos that contain a
  face with cosine ≥ 0.35, the best-supported face is the anchor, and every photo then
  contributes the face closest to the (refined) centroid. Photos you're not in are skipped, and
  if another person appears in as many photos as you (a partner, say), the UI asks you to click
  your face once. Manual picks are stored in the reference folder's `.choices.json`.
- **Two-stage recognition (default `--model cascade`):** profiling the event folder below
  showed ~80% of the time in the ArcFace R50 network (~80 ms per face on a CPU, 9 faces per
  photo) and only ~11% in detection. So every face first gets a MobileFaceNet embedding
  (~6 ms), and only faces scoring ≥ 0.25 against your references (a few percent) get R50, computed
  from the aligned crop stored in the cache, so nothing is downloaded twice. Same 24 matches as R50
  on every face, scores within 0.015, 3.5× faster. `--model accurate` runs R50 on every face.
- **GPU when available:** onnxruntime's CUDA (NVIDIA), DirectML (any Windows GPU:
  `pip uninstall onnxruntime && pip install onnxruntime-directml`) or CoreML providers are picked
  automatically; otherwise the CPU.
- **Cache:** SQLite keyed by `stable_id` (Drive file id + `modifiedTime` + download variant, or
  archive SHA-256 + member path) and embedder settings. Stores normalized face boxes and
  embeddings.
- **Matching:** each face is scored by its **max** cosine similarity to any reference; a photo's
  score is its best face. `findme eval` compares this with the similarity to the mean reference
  embedding (`centroid`) and the mean similarity (`mean`).
- **Automatic per-folder threshold:** a fixed cut-off would not transfer between events and
  reference sets, so the default is computed from the folder itself, without labels. Almost every
  face in an event belongs to someone else, which shows what a stranger's score looks like for
  *these* references; the threshold sits k robust standard deviations above that (median +
  k·1.4826·MAD, so the few true matches don't inflate it), clamped to [0.25, 0.6]. It is the same
  idea as z-norm score normalization in speaker verification. On the 674-photo event (4,265 faces):
  median 0.06, robust sd 0.053, so k = 7 gives 0.43, which falls in the gap between the weakest
  match (0.53) and the next face (0.41). The web slider starts there and can be moved; `findme eval`
  reports precision/recall of this label-free rule for k = 4…9 next to the best fixed threshold
  fit on the labels (an optimistic upper bound).
- **No vector index:** brute-force numpy. Matching 16 faces takes < 1 ms; a 512-d matrix product
  over 50k faces is still milliseconds, so FAISS would add a dependency for nothing.

## Measured so far

Real event folder: 674 public Drive photos (11–19 MB originals, ~5700×3800), 8 reference photos
(4 of them group photos).

| What | Result |
|---|---|
| Listing the 674-photo folder (API key) | ~1.2 s |
| `thumbnailLink=s1600` with an API key, public folder | works: 300–520 KB vs 11.6–18.9 MB originals (25–40× less data), < 1 s each |
| Full first scan, laptop (Intel i7-1355U, CPU only, 1600 px thumbnails), v1 (`accurate`, one process) | 33 min for 674 photos, 5,050 faces: ~2.9 s/photo, bound by face recognition on the CPU, not by downloads |
| Same, two-stage `cascade`, one process | 10.1 min |
| Same, `cascade` + 6 worker processes (current default) | **3.9 min** (2.9 photos/s), 8.5× faster than v1, the same 36 matches with identical scores |
| Same folder again (everything cached, incl. stage-2 embeddings) | 12.6 s; matching 186 ms |
| Matching 5,050 faces against 8 references (brute-force numpy) | 225 ms |
| Picking the user's face in the 8 reference photos (4 with other people) | 8 / 8 correct |
| Scan of originals via `alt=media` instead (cloud VM, 4 vCPU) | ~0.8–1.1 s/photo, 13 MB downloaded per photo |

Where the time goes (per photo, 1600 px, 4 vCPU, 9 faces per photo on average):

| Stage | `accurate` | `cascade` |
|---|---|---|
| decode | 23 ms | 23 ms |
| SCRFD-10G detection (640) | 104 ms | 104 ms |
| recognition | 764 ms (R50, every face) | ~55 ms (MobileFaceNet) + R50 for candidates only |

64-photo sample from the event folder (24 matches), cold cache: `accurate` 69 s, `cascade` 20 s
(3.5×), identical match set, max score difference 0.015. Full 674-photo folder on the laptop:
`accurate` 33 min → `cascade` 10 min, the same 36 matches.

Scanning also runs in several single-threaded worker processes (`--procs`, default = CPU threads,
max 6) instead of one multi-threaded process: onnxruntime's default thread pool is a poor fit for
hybrid laptop CPUs (2 performance + 8 efficiency cores), where it took the full folder from
10.1 to 3.9 min (2.6×); on a 4-vCPU VM it is 1.4×. 4, 6 and 8 workers were within noise on the
laptop. Results are identical either way. A smaller detector input saves less than
it costs: `--det-size 320` cuts detection to 35 ms but loses a third of the (small) faces.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then put your Drive API key in .env
```

Windows (PowerShell): `python` may be the Microsoft Store stub; use `py -m venv .venv`, then
`.venv\Scripts\pip install -e .` and run `.venv\Scripts\findme ...`. `insightface` installs
from a prebuilt wheel.

The cache lives in the per-user data folder (`findme where`), so scans are reused whichever folder
you start from.

The InsightFace weights (~280 MB) download on first use to `~/.insightface`. They are licensed
for non-commercial research use only.

**RAR support** needs one of these tools on the PATH: `unrar`, `7z`, or `bsdtar`.
Ubuntu: `sudo apt install unrar` (or `p7zip-full`, `libarchive-tools`). macOS: `brew install
p7zip` or `brew install libarchive`. Windows: install 7-Zip and add it to PATH.

**Drive API key:** in Google Cloud Console enable the Drive API, create an API key, and restrict it
to the Drive API. The folder must be shared as "Anyone with the link".

## Usage

```bash
# scan once (cached), then search with a folder of 3-10 photos of yourself
findme scan   "https://drive.google.com/drive/folders/<id>"
findme search "https://drive.google.com/drive/folders/<id>" --ref my_photos/ --zip matches.zip
findme search event_photos.zip --ref my_photos/ --json matches.json   # threshold: auto
findme search event_photos.zip --ref my_photos/ --threshold 0.4       # or fixed

# web UI on http://127.0.0.1:8000
findme serve

# check whether Drive serves 1600 px thumbnails for public files with an API key
findme drive-check "https://drive.google.com/drive/folders/<id>"
```

Useful options: `--model cascade|accurate|fast`, `--max-side 1600|full` (detector input
resolution), `--det-size 640|1024`, `--mode auto|thumb|original` (Drive download), `--limit N`
(benchmark on a subset). `findme where` prints the per-user data folder (cache, references,
settings): `%LOCALAPPDATA%\findme` on Windows, `~/Library/Application Support/findme` on macOS,
`~/.local/share/findme` on Linux, or `$FINDME_HOME`.

## Evaluation

```bash
# labelled set as folders: labelled/me/*.jpg and labelled/not_me/*.jpg
findme eval labelled/ --ref my_photos/ --out eval_out
# or any source + a CSV of name,label (1 = me, 0 = not me)
findme eval photos.zip --ref my_photos/ --labels labels.csv
# or the "me / not me" clicks from the web UI
findme eval "https://drive.google.com/drive/folders/<id>" --ref my_photos/ --labels feedback
# resolution trade-off: small faces in group photos vs download size and speed
findme eval labelled/ --ref my_photos/ --sides 800,1600,full
```

The decision being evaluated is per photo ("am I in this photo?"). Photos where no face is
detected get score −∞, so detector misses count as lost recall. Output in `eval_out/`:
`report.md`, `report.json`, `pr_curve.png` (one curve per matching strategy) and `scores.png`
(score distribution of my photos vs. others, with the threshold).

**Threshold rule:** the highest-recall operating point whose precision is at least 0.95 (a
missed photo is lost, a false match costs one click), placed midway between the weakest
accepted photo and the next score below it so unseen photos get a margin. If no threshold
reaches the precision floor, max F1 is used.

Result on the real labelled set: *pending* ("found X of Y photos of me with Z false matches").

## Tests

```bash
pytest
```

Unit tests cover archive safety (zip-slip names, size caps, encrypted members, junk files,
missing RAR backend), Drive URL parsing, pagination and subfolders, thumbnail fallback,
429 retry, matching strategies, PR/AP math, threshold choice, cache re-runs and the web API.

## Roadmap

1. HDBSCAN clustering of all faces in a folder ("who appears here").
2. Feedback loop: confirmed matches become extra references.
3. OAuth for private folders, and a "my photos" Drive folder of shortcuts.
4. Own model: ImageNet-pretrained ResNet fine-tuned with ArcFace loss on a public face dataset,
   behind the `Embedder` interface, compared to InsightFace on the same eval set.

## Privacy

Everything runs locally. The API key lives in `.env`; the cache, previews, uploads, reference
photos and any images are git-ignored.
