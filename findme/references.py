"""Work out which face is *you* in reference photos that contain several people.

Finding ten solo photos of yourself is a chore; group photos are easy to find. The idea: the one
identity that recurs across (almost) all reference photos is the user. Concretely:

1. For every face in every photo, count in how many *other* photos there is a face with cosine
   similarity >= ``same_person`` (its "support").
2. The face with the most support (ties: higher summed similarity) is the anchor.
3. In every photo, pick the face closest to the anchor; average those into a centroid and pick
   again against the centroid (one refinement step). Faces below ``same_person`` are rejected,
   so a photo where you don't appear is skipped instead of poisoning the references.
4. If another identity has the same support as yours (e.g. you and your partner are in every
   photo), the result is flagged ambiguous and the UI asks you to click your face once; manual
   choices seed the centroid and win over the automatic pick.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from findme.embedder import Face
from findme.matching import l2norm

SAME_PERSON = 0.35  # cosine; ArcFace same-person pairs sit well above, strangers well below
MIN_DET_SCORE = 0.5


@dataclass
class RefChoice:
    name: str
    faces: list[Face]
    chosen: int | None          # index into faces, or None if this photo is skipped
    how: str                    # "only face", "recurring face", "chosen by you", "no match", ...
    similarity: float | None = None


@dataclass
class Resolution:
    choices: list[RefChoice]
    ambiguous: bool = False
    notes: list[str] = field(default_factory=list)


def _support(faces_per_photo: list[list[Face]], threshold: float):
    """(photo, face) -> (number of other photos with a matching face, summed best similarity)."""
    out = {}
    for i, faces in enumerate(faces_per_photo):
        for a, fa in enumerate(faces):
            n, total = 0, 0.0
            for j, others in enumerate(faces_per_photo):
                if j == i or not others:
                    continue
                best = max(float(fa.embedding @ g.embedding) for g in others)
                if best >= threshold:
                    n += 1
                    total += best
            out[(i, a)] = (n, total)
    return out


def resolve_references(names: list[str], faces_per_photo: list[list[Face]],
                       overrides: dict[str, int] | None = None,
                       same_person: float = SAME_PERSON) -> Resolution:
    overrides = overrides or {}
    faces_per_photo = [[f for f in faces if f.det_score >= MIN_DET_SCORE] or faces
                       for faces in faces_per_photo]
    n_photos = len(names)
    res = Resolution([RefChoice(n, f, None, "no face found") for n, f in zip(names, faces_per_photo)])

    # manual choices first
    seed = []
    for i, c in enumerate(res.choices):
        k = overrides.get(c.name)
        if k is not None and 0 <= k < len(c.faces):
            c.chosen, c.how = k, "chosen by you"
            seed.append(c.faces[k].embedding)

    multi = any(len(f) > 1 for f in faces_per_photo)
    if not multi and not seed:
        # classic case: one face per photo. Keep them all, but drop clear outliers.
        for c in res.choices:
            if c.faces:
                c.chosen, c.how = 0, "only face"
        _drop_outliers(res, same_person)
        return res

    if seed:
        centroid = l2norm(np.mean(seed, axis=0))
    else:
        support = _support(faces_per_photo, same_person)
        if not support:
            return res
        (ai, aj), (best_n, _) = max(support.items(), key=lambda kv: kv[1])
        centroid = faces_per_photo[ai][aj].embedding
        if best_n == 0:
            # nothing recurs: one group photo alone, or unrelated photos
            res.ambiguous = True
            res.notes.append("Could not find a face that appears in more than one photo; "
                             "using the largest face. Click your face to fix it.")
            for c in res.choices:
                if c.faces and c.chosen is None:
                    c.chosen = max(range(len(c.faces)), key=lambda k: c.faces[k].area)
                    c.how = "largest face (unsure)"
            return res

    for _ in range(2):  # pick against the anchor, then against the refined centroid
        picked = []
        for c in res.choices:
            if c.how == "chosen by you":
                picked.append(c.faces[c.chosen].embedding)
                continue
            if not c.faces:
                continue
            sims = [float(f.embedding @ centroid) for f in c.faces]
            k = int(np.argmax(sims))
            if sims[k] >= same_person:
                c.chosen, c.similarity = k, sims[k]
                c.how = "only face" if len(c.faces) == 1 else "recurring face"
                picked.append(c.faces[k].embedding)
            else:
                c.chosen, c.similarity, c.how = None, sims[k], "no match (you're not in it?)"
        if picked:
            centroid = l2norm(np.mean(picked, axis=0))

    # ambiguity: does another identity recur as often as the chosen one?
    if not seed and n_photos >= 2:
        mine = sum(c.chosen is not None for c in res.choices)
        support = _support(faces_per_photo, same_person)
        for (i, a), (n, _) in support.items():
            c = res.choices[i]
            if a != c.chosen and float(c.faces[a].embedding @ centroid) < same_person \
                    and n + 1 >= mine:
                res.ambiguous = True
                res.notes.append("Another person appears in as many photos as the face picked "
                                 "as you. Click your face in one photo to settle it.")
                break
    return res


def _drop_outliers(res: Resolution, same_person: float) -> None:
    chosen = [c for c in res.choices if c.chosen is not None]
    if len(chosen) < 3:
        return
    embs = np.stack([c.faces[c.chosen].embedding for c in chosen])
    for idx, c in enumerate(chosen):
        others = np.delete(embs, idx, axis=0)
        sim = float(c.faces[c.chosen].embedding @ l2norm(others.mean(axis=0)))
        c.similarity = sim
        if sim < same_person:
            c.chosen, c.how = None, "different person from the rest? skipped"
