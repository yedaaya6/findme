"""Command line interface: findme scan / search / eval / drive-check / serve."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import zipfile
from pathlib import Path



def _max_side(v: str) -> int | None:
    return None if v.lower() in {"full", "0", "none"} else int(v)


def _progress(done: int, total: int, name: str) -> None:
    width = 30
    filled = int(width * done / max(total, 1))
    sys.stderr.write(f"\r[{'#' * filled}{'.' * (width - filled)}] {done}/{total} {name[:40]:<40}")
    if done >= total:
        sys.stderr.write("\n")
    sys.stderr.flush()


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cache", default=None,
                   help="SQLite cache path (default: cache.sqlite in the per-user data folder, "
                        "see `findme where`)")
    p.add_argument("--max-side", type=_max_side, default=1600,
                   help="downscale images to this long side before detection ('full' = none)")
    p.add_argument("--det-size", type=int, default=640, help="SCRFD detector input size")
    p.add_argument("--model", choices=["cascade", "accurate", "fast"], default="cascade",
                   help="cascade: fast model for every face, ArcFace R50 for candidates "
                        "(default); accurate: R50 for every face; fast: small models only")
    p.add_argument("--mode", choices=["auto", "thumb", "original"], default="auto",
                   help="Drive download: 1600px thumbnail, original file, or thumbnail w/ fallback")
    p.add_argument("--workers", type=int, default=24, help="concurrent Drive downloads")
    p.add_argument("--api-key", default=None, help="Drive API key (default: $FINDME_DRIVE_API_KEY)")
    p.add_argument("--limit", type=int, default=None, help="only the first N images (benchmarks)")
    p.add_argument("--procs", type=int, default=None,
                   help="parallel processes for face detection (default: auto)")


def _open(args):
    from findme.cache import Cache
    from findme.embedder import make_embedder
    from findme.sources import open_source

    kwargs = {}
    if "drive.google.com" in args.source or "docs.google.com" in args.source:
        kwargs = {"mode": args.mode, "workers": args.workers,
                  "thumb_size": args.max_side or 1600}
    source = open_source(args.source, api_key=args.api_key, **kwargs)
    return source, make_embedder(args.model, det_size=args.det_size), Cache(args.cache)


def cmd_scan(args) -> int:
    from findme.pipeline import scan

    source, embedder, cache = _open(args)
    with source:
        st = scan(source, embedder, cache, max_side=args.max_side, progress=_progress,
                  limit=args.limit, workers=args.procs)
    print(f"{st.total} images: {st.cached} cached, {st.processed} processed, {st.failed} failed, "
          f"{st.faces} new faces, {st.seconds:.1f}s")
    for e in st.errors[:10]:
        print("  !", e)
    if getattr(source, "stats", None):
        print("downloads:", source.stats)
    return 0


def cmd_search(args) -> int:
    from findme.matching import adaptive_threshold, rank
    from findme.pipeline import embed_references, embedder_key, scan

    source, embedder, cache = _open(args)
    with source:
        st = scan(source, embedder, cache, max_side=args.max_side, progress=_progress,
                  limit=args.limit, workers=args.procs)
        refs = embed_references(args.ref, embedder, cache, args.max_side)
        for w in refs.warnings:
            print("  ref:", w, file=sys.stderr)
        if len(refs.embeddings) == 0:
            print("error: no usable faces in the reference photos", file=sys.stderr)
            return 2
        t0 = time.perf_counter()
        table = cache.face_table(source.source_id, embedder_key(embedder, args.max_side))
        ekey = embedder_key(embedder, args.max_side)
        ranked, face_sc = rank(table, refs, args.strategy, cache=cache, embedder=embedder,
                               embedder_key=ekey, with_scores=True)
        match_ms = (time.perf_counter() - t0) * 1000
        if str(args.threshold).lower() == "auto":
            sug = adaptive_threshold(face_sc)
            args.threshold = sug["threshold"]
            print(f"threshold {args.threshold:.3f}: {sug['rule']}"
                  + (f" (median {sug['median']}, robust sd {sug['robust_sd']})"
                     if sug["median"] is not None else ""))
        else:
            args.threshold = float(args.threshold)
        hits = [m for m in ranked if m.score >= args.threshold]
        if getattr(source, "stats", None):
            print("downloads:", source.stats)
        print(f"{len(hits)} of {st.total} photos match (threshold {args.threshold}, "
              f"{len(table.stable_ids)} faces, {len(refs.names)} refs, matching {match_ms:.1f} ms)")
        for m in hits[: args.top]:
            print(f"  {m.score:.3f}  {m.name}" + (f"  {m.link}" if m.link else ""))
        if args.json:
            Path(args.json).write_text(json.dumps([m.__dict__ for m in hits], indent=2))
            print("wrote", args.json)
        if args.zip:
            _write_zip(source, hits, args.zip)
            print("wrote", args.zip)
    return 0


def _write_zip(source, hits, out: str) -> None:
    from findme.sources.base import ItemRef

    refs = [ItemRef(m.stable_id, m.name, m.link) for m in hits]
    used: set[str] = set()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:  # JPEGs don't compress
        for ref, data in _fetch_originals(source, refs):
            if isinstance(data, Exception):
                continue
            name = ref.display_name
            while name in used:
                name = "_" + name
            used.add(name)
            zf.writestr(name, data)


def _fetch_originals(source, refs):
    """For Drive, the ZIP should hold originals, not the 1600px thumbnails used for scanning."""
    if hasattr(source, "mode"):
        old = source.mode
        source.mode = "original"
        try:
            yield from source.fetch(refs)
        finally:
            source.mode = old
    else:
        yield from source.fetch(refs)


def cmd_eval(args) -> int:
    from findme.cache import Cache
    from findme.embedder import make_embedder
    from findme.evaluate import run_eval
    from findme.matching import STRATEGIES
    from findme.sources import open_source

    embedder = make_embedder(args.model, det_size=args.det_size)
    cache = Cache(args.cache)
    sides = [_max_side(s) for s in args.sides.split(",")] if args.sides else [args.max_side]
    rows = []
    for side in sides:
        kwargs = {}
        if "drive.google.com" in args.source:
            kwargs = {"mode": args.mode, "workers": args.workers,
                      "thumb_size": side or 1600}
            if side is None:
                kwargs["mode"] = "original"
        out = Path(args.out) / (f"side_{side or 'full'}" if len(sides) > 1 else "")
        with open_source(args.source, api_key=args.api_key, **kwargs) as source:
            rep = run_eval(source, args.ref, embedder, cache, labels_csv=args.labels,
                           max_side=side, strategies=STRATEGIES,
                           min_precision=args.min_precision, out_dir=out, progress=_progress)
        print(f"[max side {side or 'full'}] {rep['summary']}")
        for s, v in rep["strategies"].items():
            c = v["chosen"]
            print(f"   {s:<9} AP={v['average_precision']:.3f}  t={c['threshold']:.3f}  "
                  f"P={c['precision']:.3f}  R={c['recall']:.3f}")
        print(f"   report: {out / 'report.md'}  curve: {out / 'pr_curve.png'}")
        rows.append((side, rep))
    if len(rows) > 1:
        lines = ["| max side | best strategy | AP | recall @ chosen | false matches | scan s |",
                 "|---|---|---|---|---|---|"]
        for side, rep in rows:
            b = rep["strategies"][rep["best_strategy"]]
            lines.append(f"| {side or 'full'} | {rep['best_strategy']} | "
                         f"{b['average_precision']:.3f} | {b['chosen']['recall']:.3f} | "
                         f"{b['chosen']['false_matches']} | {rep['scan_seconds']} |")
        (Path(args.out) / "resolution.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    return 0


def cmd_drive_check(args) -> int:
    from findme.sources.drive import probe_thumbnails

    res = probe_thumbnails(args.url, api_key=args.api_key, n=args.n, size=args.size)
    print(json.dumps(res, indent=2, default=str))
    ok = [r for r in res["probed"] if r.get("ok")]
    print(f"\nthumbnailLink=s{args.size}: {len(ok)}/{len(res['probed'])} worked")
    return 0 if ok else 1


def cmd_serve(args) -> int:
    import uvicorn

    from findme.web.app import create_app

    if not args.no_browser:
        import threading
        import webbrowser

        threading.Timer(1.5, webbrowser.open, [f"http://{args.host}:{args.port}"]).start()
    app = create_app(cache_path=args.cache, det_size=args.det_size, max_side=args.max_side,
                     model=args.model)
    print(f"findme UI on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_where(args) -> int:
    from findme.config import data_dir, settings_path

    print("data folder:", data_dir())
    print("settings:   ", settings_path())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="findme", description="Find every photo you appear in.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="detect + embed all faces of a source into the cache")
    s.add_argument("source", help="Drive folder URL, Drive archive URL, .zip/.rar, or folder")
    _common(s)
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("search", help="scan (cached) and list photos that match your references")
    s.add_argument("source")
    s.add_argument("--ref", required=True, help="folder with a few photos of you")
    s.add_argument("--threshold", default="auto",
                   help="a number, or 'auto' (default): computed per folder from the score "
                        "distribution of all faces, see findme.matching.adaptive_threshold")
    s.add_argument("--strategy", choices=["max", "centroid", "mean"], default="max")
    s.add_argument("--top", type=int, default=50, help="how many matches to print")
    s.add_argument("--json", help="write matches as JSON")
    s.add_argument("--zip", help="write the matched photos into a new ZIP")
    _common(s)
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("eval", help="precision/recall on a hand-labelled set + PR curve")
    s.add_argument("source", help="labelled photos: folder with me/ + not_me/, archive, or Drive")
    s.add_argument("--ref", required=True, help="reference photos (not part of the eval set)")
    s.add_argument("--labels", help="CSV name,label (1/0) if the source is not split in folders, or "
                        "'feedback' to use the web UI's me / not me clicks")
    s.add_argument("--sides", help="compare resolutions, e.g. 800,1600,full")
    s.add_argument("--min-precision", type=float, default=0.95)
    s.add_argument("--out", default="eval_out")
    _common(s)
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("drive-check", help="verify thumbnailLink=s1600 works with an API key")
    s.add_argument("url")
    s.add_argument("--n", type=int, default=5)
    s.add_argument("--size", type=int, default=1600)
    s.add_argument("--api-key", default=None)
    s.set_defaults(func=cmd_drive_check)

    s = sub.add_parser("where", help="show where the cache, references and settings live")
    s.set_defaults(func=cmd_where)

    s = sub.add_parser("serve", help="local web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--cache", default=None)
    s.add_argument("--det-size", type=int, default=640)
    s.add_argument("--max-side", type=_max_side, default=1600)
    s.add_argument("--model", choices=["cascade", "accurate", "fast"], default="cascade")
    s.add_argument("--no-browser", action="store_true", help="don't open the browser")
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    from findme.sources.base import SourceError

    try:
        return args.func(args)
    except SourceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
