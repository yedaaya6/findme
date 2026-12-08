"""findme eval: precision/recall of "is this photo of me?" on a hand-labelled set.

The decision being evaluated is per *photo*: a photo is predicted "me" when its best face
scores above the threshold. Photos where the detector finds no face are scored -inf, so
detector misses show up as lost recall rather than silently disappearing.

Labels come either from a folder with ``me/`` and ``not_me/`` subfolders, or from a CSV
(``name,label`` with label 1/0 or me/not_me) whose names match the source's display names.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from findme.cache import Cache
from findme.embedder import Embedder
from findme.matching import DEFAULT_K, STRATEGIES, adaptive_threshold, rank
from findme.pipeline import embed_references, embedder_key, scan
from findme.sources.base import ImageSource, SourceError
from findme.sources.local import LocalFolderSource

POSITIVE = {"1", "me", "yes", "true", "y"}
NEGATIVE = {"0", "not_me", "notme", "no", "false", "n"}


def load_labels(source: ImageSource, labels_csv: str | None) -> dict[str, bool]:
    """Map display_name -> is_me."""
    if labels_csv:
        out = {}
        with open(labels_csv, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) < 2 or row[0].strip().lower() in {"name", "file", "filename"}:
                    continue
                lab = row[1].strip().lower()
                if lab in POSITIVE:
                    out[row[0].strip()] = True
                elif lab in NEGATIVE:
                    out[row[0].strip()] = False
        return out
    # folder layout: me/... and not_me/...
    out = {}
    for ref in source.list_items():
        top = ref.display_name.split("/", 1)[0].lower()
        if top in {"me"}:
            out[ref.display_name] = True
        elif top in {"not_me", "notme", "others"}:
            out[ref.display_name] = False
    if not out:
        raise SourceError("No labels: use a folder with me/ and not_me/ subfolders, or --labels CSV")
    return out


def labels_from_feedback(cache: Cache, source_id: str) -> dict[str, bool]:
    """Use the web UI's "me / not me" clicks as labels: a photo is "me" if any of its faces
    was marked me, "not me" if it has feedback and none is "me".

    For an unbiased set, label photos at threshold 0 (or a random sample), not only the
    matches above the current threshold.
    """
    fb = cache.feedback()
    per_image: dict[str, bool] = {}
    for (sid, _), is_me in fb.items():
        per_image[sid] = per_image.get(sid, False) or is_me
    names = cache.face_table(source_id, "").names  # names only; embedder irrelevant
    out = {names[sid]: v for sid, v in per_image.items() if sid in names}
    if not out:
        raise SourceError("No feedback recorded for this source yet")
    return out


@dataclass
class Curve:
    strategy: str
    thresholds: list[float]
    precision: list[float]
    recall: list[float]
    average_precision: float


def pr_curve(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision and recall at every distinct score used as threshold (predict score >= t)."""
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order].astype(np.int64)
    finite = np.isfinite(s)
    s, y_f = s[finite], y[finite]
    tp = np.cumsum(y_f)
    fp = np.cumsum(1 - y_f)
    # keep the last index of each run of equal scores
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1] if len(s) else np.array([], dtype=int)
    n_pos = max(int(labels.sum()), 1)
    precision = tp[last] / np.maximum(tp[last] + fp[last], 1)
    recall = tp[last] / n_pos
    return s[last], precision, recall


def average_precision(precision: np.ndarray, recall: np.ndarray) -> float:
    """Step-wise AP (area under PR curve, no interpolation), as in sklearn."""
    r = np.r_[0.0, recall]
    return float(np.sum((r[1:] - r[:-1]) * precision))


def choose_threshold(thr, prec, rec, min_precision: float) -> dict:
    """Highest-recall threshold that keeps precision >= min_precision; else best F1.

    Rationale: the user reviews the gallery anyway, so a missed photo (lost forever) is worse
    than a false match (one click to dismiss) - but only up to a precision floor.
    """
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    ok = np.nonzero(prec >= min_precision)[0]
    if len(ok):
        i = ok[np.argmax(rec[ok])]
        rule = f"max recall with precision >= {min_precision:.2f}"
    else:
        i = int(np.argmax(f1))
        rule = f"max F1 (no threshold reaches precision {min_precision:.2f})"
    # thr[i] is the score of the weakest accepted photo; any value in (thr[i+1], thr[i]] gives
    # the same operating point on this set. Take the midpoint so unseen photos get a margin.
    t = float(thr[i]) if i + 1 >= len(thr) else float(thr[i] + thr[i + 1]) / 2
    return {"threshold": t, "precision": float(prec[i]), "recall": float(rec[i]),
            "f1": float(f1[i]), "rule": rule}


def run_eval(source: ImageSource, refs_dir: str, embedder: Embedder, cache: Cache, *,
             labels_csv: str | None = None, max_side: int | None = 1600,
             strategies: tuple[str, ...] = STRATEGIES, min_precision: float = 0.95,
             out_dir: str | Path = "eval_out", progress=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = scan(source, embedder, cache, max_side=max_side, progress=progress)
    if labels_csv == "feedback":
        labels = labels_from_feedback(cache, source.source_id)
    else:
        labels = load_labels(source, labels_csv)
    refs = embed_references(LocalFolderSource(refs_dir), embedder, cache, max_side)
    if len(refs.embeddings) == 0:
        raise SourceError("No usable reference faces")
    table = cache.face_table(source.source_id, embedder_key(embedder, max_side))
    name_of = table.names

    labelled_ids = [sid for sid, n in name_of.items() if n in labels]
    y = np.array([labels[name_of[sid]] for sid in labelled_ids], dtype=bool)
    no_face = set(labelled_ids) - set(table.stable_ids)

    report: dict = {
        "embedder": embedder.name, "max_side": max_side, "n_references": len(refs.names),
        "reference_warnings": refs.warnings,
        "n_labelled": int(len(y)), "n_positive": int(y.sum()), "n_negative": int((~y).sum()),
        "positives_without_detected_face": sum(1 for sid in no_face if labels[name_of[sid]]),
        "scan_seconds": round(stats.seconds, 2), "strategies": {},
    }
    curves = []
    all_scores: dict[str, np.ndarray] = {}
    face_sc_by = {}
    for strat in strategies:
        ranked_list, face_sc_by[strat] = rank(
            table, refs, strat, cache=cache, embedder=embedder,
            embedder_key=embedder_key(embedder, max_side), with_scores=True)
        ranked = {m.stable_id: m.score for m in ranked_list}
        scores = np.array([ranked.get(sid, -np.inf) for sid in labelled_ids], dtype=np.float64)
        thr, prec, rec = pr_curve(scores, y)
        ap = average_precision(prec, rec)
        chosen = choose_threshold(thr, prec, rec, min_precision)
        pred = scores >= chosen["threshold"]
        chosen.update(found=int((pred & y).sum()), of=int(y.sum()),
                      false_matches=int((pred & ~y).sum()))
        report["strategies"][strat] = {"average_precision": round(ap, 4), "chosen": chosen}
        curves.append(Curve(strat, thr.tolist(), prec.tolist(), rec.tolist(), ap))
        all_scores[strat] = scores

    best = max(report["strategies"], key=lambda s: report["strategies"][s]["average_precision"])
    report["best_strategy"] = best
    c = report["strategies"][best]["chosen"]

    # Label-free per-folder threshold (what users get by default) at several k. Unlike the
    # "chosen" threshold above, which is fit on these labels (an optimistic upper bound),
    # this one never sees the labels, so it is an honest estimate for a new folder.
    best_scores = all_scores[best]
    report["adaptive"] = []
    for k in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0):
        a = adaptive_threshold(face_sc_by[best], k=k)
        pred = best_scores >= a["threshold"]
        tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
        report["adaptive"].append({
            "k": k, "threshold": a["threshold"], "found": tp, "of": int(y.sum()),
            "false_matches": fp, "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(int(y.sum()), 1), 4)})
    d = next(a for a in report["adaptive"] if a["k"] == DEFAULT_K)
    report["summary"] = (
        f"found {d['found']} of {d['of']} photos of me with {d['false_matches']} false matches "
        f"using the automatic per-folder threshold ({d['threshold']:.3f}, k={DEFAULT_K:g}, no "
        f"labels used); best possible fixed threshold on this set: {c['found']} of {c['of']} "
        f"with {c['false_matches']} false matches at {c['threshold']:.3f} ({best} strategy)")
    plot_pr(curves, report, out_dir / "pr_curve.png")
    plot_scores(all_scores[best], y, report["strategies"][best]["chosen"]["threshold"], best,
                out_dir / "scores.png")
    (out_dir / "report.json").write_text(json.dumps(
        {**report, "curves": [asdict(cv) for cv in curves]}, indent=2))
    (out_dir / "report.md").write_text(render_markdown(report))
    return report


SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order per strategy


def plot_pr(curves: list[Curve], report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    color = {s: SERIES[i % len(SERIES)] for i, s in enumerate(STRATEGIES)}
    for cv in curves:
        ax.step([0.0, *cv.recall], [1.0, *cv.precision], where="post", linewidth=2, color=color[cv.strategy],
                label=f"{cv.strategy} (AP {cv.average_precision:.3f})")
        chosen = report["strategies"][cv.strategy]["chosen"]
        ax.plot(chosen["recall"], chosen["precision"], "o", markersize=8,
                color=color[cv.strategy], markeredgecolor="white", markeredgewidth=2)
    best = report["best_strategy"]
    ch = report["strategies"][best]["chosen"]
    ax.annotate(f"chosen: t={ch['threshold']:.3f}\nP={ch['precision']:.2f} R={ch['recall']:.2f}",
                (ch["recall"], ch["precision"]), xytext=(-110, -45), textcoords="offset points",
                fontsize=9, color="#191919",
                arrowprops={"arrowstyle": "-", "color": "#666666", "linewidth": 1})
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (share of my photos found)", color="#191919")
    ax.set_ylabel("Precision (share of matches that are me)", color="#191919")
    ax.tick_params(colors="#666666")
    ax.set_title(f"findme: photo-level PR, {report['n_positive']} me / "
                 f"{report['n_negative']} not me, {report['n_references']} refs",
                 color="#191919", fontsize=11, loc="left")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_scores(scores: np.ndarray, y: np.ndarray, threshold: float, strategy: str,
                path: Path) -> None:
    """Score distribution of my photos vs. others: shows how much margin the threshold has."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    finite = np.isfinite(scores)
    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=150)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    bins = np.linspace(min(-0.2, scores[finite].min(initial=0)), 1, 41)
    ax.hist(scores[finite & ~y], bins=bins, color=SERIES[1], alpha=0.8, label="not me",
            edgecolor="white", linewidth=1)
    ax.hist(scores[finite & y], bins=bins, color=SERIES[0], alpha=0.8, label="me",
            edgecolor="white", linewidth=1)
    ax.axvline(threshold, color="#191919", linewidth=1.5, linestyle="--")
    ax.annotate(f"threshold {threshold:.3f}", (threshold, ax.get_ylim()[1] * 0.92),
                xytext=(6, 0), textcoords="offset points", fontsize=9, color="#191919")
    ax.set_xlabel(f"best-face score per photo ({strategy})", color="#191919")
    ax.set_ylabel("photos", color="#191919")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render_markdown(r: dict) -> str:
    lines = [
        "# findme evaluation", "",
        f"**{r['summary']}**", "",
        f"- Embedder: `{r['embedder']}`, images decoded at max side {r['max_side'] or 'full'}",
        f"- Labelled photos: {r['n_labelled']} ({r['n_positive']} me, {r['n_negative']} not me)",
        f"- References: {r['n_references']}",
        f"- Positives where no face was detected: {r['positives_without_detected_face']}",
        "", "| strategy | AP | threshold | precision | recall | found | false matches |",
        "|---|---|---|---|---|---|---|",
    ]
    for s, v in r["strategies"].items():
        c = v["chosen"]
        lines.append(f"| {s} | {v['average_precision']:.3f} | {c['threshold']:.3f} | "
                     f"{c['precision']:.3f} | {c['recall']:.3f} | {c['found']}/{c['of']} | "
                     f"{c['false_matches']} |")
    lines += ["", "Automatic per-folder threshold (median + k x robust sd of all face scores; "
              "no labels used):", "", "| k | threshold | precision | recall | found | "
              "false matches |", "|---|---|---|---|---|---|"]
    for a in r.get("adaptive", []):
        lines.append(f"| {a['k']:g} | {a['threshold']:.3f} | {a['precision']:.3f} | "
                     f"{a['recall']:.3f} | {a['found']}/{a['of']} | {a['false_matches']} |")
    lines += ["", f"Fixed-threshold rule: {r['strategies'][r['best_strategy']]['chosen']['rule']}.",
              "", "![PR curve](pr_curve.png)", "", "![Score distribution](scores.png)", ""]
    return "\n".join(lines)
