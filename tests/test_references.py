import numpy as np

from findme.embedder import Face
from findme.matching import l2norm
from findme.references import resolve_references

rng = np.random.default_rng(0)
D = 64


def person():
    return l2norm(rng.normal(size=D))


def shot(identity, area=0.01):
    """A face of ``identity`` in a new photo: same direction plus pose/lighting noise."""
    emb = l2norm(identity + 0.5 * l2norm(rng.normal(size=D)))
    s = area ** 0.5
    return Face((0.1, 0.1, 0.1 + s, 0.1 + s), 0.9, emb)


def test_recurring_face_wins_even_when_not_largest():
    me = person()
    photos = [
        [shot(person(), 0.05), shot(me, 0.01), shot(person(), 0.04)],
        [shot(me, 0.02), shot(person(), 0.06)],
        [shot(person(), 0.09), shot(person(), 0.03), shot(me, 0.01)],
        [shot(me, 0.2)],
    ]
    res = resolve_references(["a", "b", "c", "d"], photos)
    assert [c.chosen for c in res.choices] == [1, 0, 2, 0]
    assert not res.ambiguous


def test_photo_without_me_is_skipped():
    me = person()
    photos = [[shot(me), shot(person())], [shot(person()), shot(me)], [shot(person()), shot(person())]]
    res = resolve_references(["a", "b", "c"], photos)
    assert [c.chosen for c in res.choices] == [0, 1, None]


def test_couple_in_every_photo_is_ambiguous_until_clicked():
    me, partner = person(), person()
    photos = [[shot(me), shot(partner)], [shot(partner), shot(me)], [shot(me), shot(partner)]]
    res = resolve_references(["a", "b", "c"], photos)
    assert res.ambiguous
    res = resolve_references(["a", "b", "c"], photos, overrides={"b": 1})
    assert not res.ambiguous
    assert [c.chosen for c in res.choices] == [0, 1, 0]
    assert res.choices[1].how == "chosen by you"


def test_solo_photos_keep_all_but_drop_a_stranger():
    me = person()
    photos = [[shot(me)], [shot(me)], [shot(me)], [shot(person())]]
    res = resolve_references(list("abcd"), photos)
    assert [c.chosen for c in res.choices] == [0, 0, 0, None]


def test_single_group_photo_falls_back_to_largest_and_flags():
    res = resolve_references(["a"], [[shot(person(), 0.01), shot(person(), 0.05)]])
    assert res.ambiguous and res.choices[0].chosen == 1
