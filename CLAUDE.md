# findme — find yourself in a Google Drive photo folder

## What this is
A portfolio project for job interviews (algorithms / ML roles). The user pastes a link to a
Google Drive folder (e.g. photos from an event) or gives a ZIP/RAR archive of photos, plus a few
reference photos of himself, and the
tool returns every photo he appears in, shown in a local web gallery.

The goal is a **finished, demo-able tool** with a few engineering decisions that can be defended
with numbers. Prefer finished and measured over sophisticated and half-done.

## Decisions already made (and why)
- **Recognition engine:** InsightFace (`buffalo_l`: SCRFD detector + ArcFace embeddings, 512-d,
  cosine similarity). No training in v1. Note: InsightFace pretrained weights are licensed for
  non-commercial use only — fine for a portfolio, worth knowing if asked.
- **Drive access:** public "anyone with the link" folders via **Drive API v3 + API key**
  (no OAuth in v1). Parse the folder ID from the pasted URL, list files with
  `q="'<id>' in parents and mimeType contains 'image/'"`, handle pagination and subfolders.
  OAuth is a later optional feature (private folders, writing a "my photos" folder back to Drive).
  Do not use `gdown` or HTML scraping: unofficial, brittle, and capped at 50 files per folder.
- **Download size:** event photos are 5–10 MB each. Try fetching a resized version (~1600 px)
  instead of the original; this is roughly 10× less data. **Verify early** that `thumbnailLink`
  (with `=s1600` size suffix) actually works with an API key for public files; if not, fall back to
  `files.get?alt=media` and resize locally. The trade-off (small faces in group photos may be
  missed at lower resolution) should be measured with the evaluation script.
- **Second input source: ZIP / RAR archives** (photographers often send event photos as one
  archive). Accept a local archive file (CLI path or upload in the web UI), and also a single
  archive file shared on Drive. Design an `ImageSource` interface from the start
  (`DriveFolderSource`, `ArchiveSource`, later `LocalFolderSource`) that yields
  `(stable_id, display_name, image_bytes, link_to_original_or_None)`, so the pipeline, cache and
  gallery don't care where images come from.
  - ZIP: stdlib `zipfile`. RAR: `rarfile`, which needs an external backend (`unrar`, `7z` or
    `bsdtar`) installed on the machine — detect it and give a clear error message if missing;
    document the install in the README.
  - Read members straight from the archive (in memory, one at a time) instead of extracting
    everything to disk. Skip non-images, `__MACOSX/` and hidden files; handle nested folders.
  - Treat archives as untrusted: never write members to paths taken from the archive (zip-slip),
    cap per-file and total uncompressed size (zip bombs), handle password-protected archives with a
    clear error.
  - Cache key: archive content hash + member path. Gallery results show the member path; the web UI
    should offer downloading the matched photos as a new ZIP.
- **Download concurrently** (thread pool or asyncio, a few dozen requests in flight), with retry
  and backoff on 403/429.
- **Cache** per Drive file ID (+ modifiedTime) in SQLite: face boxes, embeddings. Re-running on the
  same folder must be near-instant.
- **Matching:** keep one embedding per reference photo and score each face by its **max similarity
  to any reference** (not the mean — the mean is a weak prototype when the user looks different
  across photos, e.g. beard / no beard). Compare both variants in the evaluation.
- **No vector DB / FAISS:** brute-force numpy over tens of thousands of 512-d vectors takes
  milliseconds. "Measured, didn't need it" is the interview answer.

## Interface
- CLI: `findme scan <drive-folder-url | archive.zip | archive.rar>` and `findme search --ref <dir-of-my-photos>`
  (or one combined command).
- Local web UI (FastAPI + a single HTML page): paste link or upload an archive, upload reference photos, progress bar,
  gallery of matches sorted by similarity, a box drawn around the matched face, a **threshold
  slider** that updates results live, a link from each result to the original in Drive, and
  "this is me / not me" buttons (store the feedback; later it feeds the reference set).

## Evaluation (do not skip — this is what interviewers ask about)
`findme eval`: given a hand-labelled set (~100–500 photos marked "me / not me"), output
precision/recall across thresholds, the PR curve as an image, and the chosen threshold with
justification. Target sentence for the README: "found X of Y photos of me with Z false matches."

## Later (in this order, only after v1 works end-to-end)
1. Cluster all faces in a folder (HDBSCAN on embeddings) → "who appears here", nameable clusters.
2. Feedback loop: confirmed matches become extra references.
3. OAuth for private folders + "create a Drive folder with my photos" (shortcuts).
4. Own model: fine-tune an ImageNet-pretrained ResNet with ArcFace loss on a public face dataset
   (e.g. CASIA-WebFace) on a single GPU, behind a swappable `Embedder` interface, and compare it to
   InsightFace on the user's labelled set. Design the `Embedder` interface from day one.

## Working style
- The user communicates in Hebrew; code, comments and README in English.
- Keep the repo clean and presentable: README with a demo GIF/screenshot, requirements file,
  `.gitignore` that excludes the API key, cache, and any personal photos.
- Never commit the API key; read it from an environment variable or a `.env` file.
