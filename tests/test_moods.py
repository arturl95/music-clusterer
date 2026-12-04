import unicodedata

import numpy as np
import pytest

from mc.moods import (Mood, OverlapError, library_floor, load_moods, members, resolve_overlaps, select,
                      threshold)
from mc.similarity import LIBRARY_PAIR_PERCENTILE, pair_percentile

# Below every cosine: the seed-derived threshold alone decides membership.
NO_FLOOR = -1.0


def _write(tmp_path, text):
    p = tmp_path / "moods.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_seed_lookup_nfd_filename(tmp_path):
    nfc = "Café.mp3"
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd
    p = _write(tmp_path, f"- name: calm\n  seeds: ['{nfc}', b.mp3, c.mp3]\n")
    [mood] = load_moods(p, {nfd, "b.mp3", "c.mp3"})
    assert mood.seeds == [nfc, "b.mp3", "c.mp3"]
    assert mood.name == "calm"
    assert mood.description is None


def test_seed_lookup_exact_double_space(tmp_path):
    p = _write(tmp_path, "- seeds: ['A  B.mp3', c.mp3, d.mp3]\n")
    with pytest.raises(ValueError, match="A  B.mp3"):
        load_moods(p, {"A B.mp3", "c.mp3", "d.mp3"})


def test_seed_duplicate_match_raises(tmp_path):
    nfc = "Café.mp3"
    nfd = unicodedata.normalize("NFD", nfc)
    p = _write(tmp_path, f"- seeds: ['{nfc}', b.mp3, c.mp3]\n")
    with pytest.raises(ValueError, match="Café"):
        load_moods(p, {nfc, nfd, "b.mp3", "c.mp3"})


def test_load_moods_mapping_form_and_null_name(tmp_path):
    p = _write(tmp_path, "moods:\n  - name: null\n    seeds: [a.mp3, b.mp3]\n    description: x\n")
    [mood] = load_moods(p, {"a.mp3", "b.mp3"})
    assert mood.name is None and mood.description == "x"


def test_threshold_needs_two_seeds_and_members_needs_one():
    embs = {"a": np.array([1.0, 0]), "b": np.array([0.9, 0.1])}
    with pytest.raises(ValueError, match="one seed"):
        threshold(Mood("m", ["a"], None), embs)
    with pytest.raises(ValueError, match="no seeds"):
        members(Mood("m", [], None), embs, floor=NO_FLOOR)


def test_one_seed_mood_takes_nearest_15_seed_included():
    embs = {"s": _angle(0)}
    for i in range(60):
        embs[f"t{i:02d}"] = _angle(1 + i)
    out = members(Mood("m", ["s"], None), embs, floor=NO_FLOOR)
    names = [n for n, _ in out]
    assert len(out) == 15 and names[0] == "s"
    assert set(names[1:]) == {f"t{i:02d}" for i in range(14)}


def test_two_seed_mood_uses_nearest_seed_threshold():
    embs = {"a": _angle(0), "b": _angle(10)}
    for i in range(10):
        embs[f"near{i}"] = _angle(3 + i * 0.1)
    embs["far"] = _angle(60)
    out = members(Mood("m", ["a", "b"], None), embs, floor=NO_FLOOR)
    names = {n for n, _ in out}
    assert {"a", "b"} <= names and "far" not in names and len(names) == 12


def test_missing_seed_embedding_raises():
    mood = Mood("m", ["a", "b", "z"], None)
    embs = {"a": np.array([1.0, 0]), "b": np.array([1.0, 0.1])}
    with pytest.raises(KeyError, match="z"):
        members(mood, embs, floor=NO_FLOOR)


def _angle(deg):
    r = np.radians(deg)
    return np.array([np.cos(r), np.sin(r)])


def test_members_capped_and_sorted():
    embs = {f"s{i}": _angle(i) for i in range(3)}
    for i in range(100):
        embs[f"t{i:03d}"] = _angle(i * 0.05)
    embs["far.mp3"] = _angle(90)
    mood = Mood("m", ["s0", "s1", "s2"], None)
    out = members(mood, embs, floor=NO_FLOOR)
    assert len(out) == 40
    scores = [s for _, s in out]
    assert scores == sorted(scores, reverse=True)
    names = [n for n, _ in out]
    assert {"s0", "s1", "s2"} <= set(names)
    assert "far.mp3" not in names


def test_members_excludes_below_threshold_but_keeps_seeds():
    embs = {"a": _angle(0), "b": _angle(4), "c": _angle(8), "near": _angle(5), "far": _angle(60)}
    out = dict(members(Mood("m", ["a", "b", "c"], None), embs, floor=NO_FLOOR))
    assert set(out) == {"a", "b", "c", "near"}


def test_threshold_three_seeds():
    embs = {"a": _angle(0), "b": _angle(10), "c": _angle(20)}
    mood = Mood("m", ["a", "b", "c"], None)
    # leave-one-out nearest other seed: a->b 10deg, b->a or c 10deg, c->b 10deg
    assert threshold(mood, embs) == pytest.approx(np.cos(np.radians(10)))


def test_threshold_five_seeds():
    embs = {f"s{i}": _angle(i * 10) for i in range(5)}
    mood = Mood("m", list(embs), None)
    # every seed's nearest other seed is 10deg away
    assert threshold(mood, embs) == pytest.approx(np.cos(np.radians(10)))


def test_threshold_uses_least_connected_seed():
    embs = {"a": _angle(0), "b": _angle(5), "c": _angle(40)}
    assert threshold(Mood("m", ["a", "b", "c"], None), embs) == pytest.approx(np.cos(np.radians(35)))


def test_dissimilar_seeds_each_pull_in_own_neighbours():
    # Seeds in two places (0deg, and 88/90deg). A centroid would sit near 59deg and
    # prefer the in-between song; max-to-any-seed keeps each seed's neighbours.
    embs = {"a": _angle(0), "b": _angle(88), "c": _angle(90),
            "near_a": _angle(2), "near_bc": _angle(89), "between": _angle(45)}
    out = members(Mood("m", ["a", "b", "c"], None), embs, floor=NO_FLOOR, cap=5)
    assert {n for n, _ in out} == {"a", "b", "c", "near_a", "near_bc"}
    assert dict(out)["near_a"] == pytest.approx(np.cos(np.radians(2)))


def _pl(prefix_scores):
    return list(prefix_scores)


def test_resolve_overlaps_reassigns():
    shared = [f"x{i}" for i in range(6)]
    a = [(s, 0.9 if i < 3 else 0.5) for i, s in enumerate(shared)] + [(f"a{i}", 0.7) for i in range(4)]
    b = [(s, 0.5 if i < 3 else 0.9) for i, s in enumerate(shared)] + [(f"b{i}", 0.7) for i in range(4)]
    out, log = resolve_overlaps({"A": a, "B": b}, seeds={"A": set(), "B": set()})
    assert {n for n, _ in out["A"]} & {n for n, _ in out["B"]} == set()
    assert {n for n, _ in out["A"]} >= {"x0", "x1", "x2"}
    assert {n for n, _ in out["B"]} >= {"x3", "x4", "x5"}
    assert len(log) == 6


def test_resolve_overlaps_raises():
    pl = [(f"x{i}", 0.8) for i in range(5)]
    with pytest.raises(OverlapError) as e:
        resolve_overlaps({"A": list(pl), "B": list(pl)}, seeds={"A": set(), "B": set()})
    assert "A" in str(e.value) and "B" in str(e.value)
    assert e.value.pair == ("A", "B")


def test_resolve_overlaps_seed_never_moved():
    a = [("s", 0.5), ("p", 0.9)]
    b = [("s", 0.9), ("q", 0.9)]
    out, _ = resolve_overlaps({"A": a, "B": b}, seeds={"A": {"s"}, "B": set()})
    assert ("s", 0.5) in out["A"]
    assert "s" not in {n for n, _ in out["B"]}


def test_resolve_overlaps_shared_seed_unresolvable():
    a = [("s", 0.9)]
    b = [("s", 0.8)]
    with pytest.raises(OverlapError):
        resolve_overlaps({"A": a, "B": b}, seeds={"A": {"s"}, "B": {"s"}})


def test_resolve_overlaps_missing_seeds_entry_raises():
    with pytest.raises(ValueError, match="'B'"):
        resolve_overlaps({"A": [("s", 0.9)], "B": [("t", 0.8)]}, seeds={"A": set()})


def test_non_string_seed_raises(tmp_path):
    f = tmp_path / "m.yaml"
    f.write_text("- name: A\n  seeds:\n    - 123\n    - b.mp3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a string"):
        load_moods(f, {"123", "b.mp3"})


def test_duplicate_seed_raises(tmp_path):
    f = tmp_path / "m.yaml"
    f.write_text("- name: A\n  seeds:\n    - a.mp3\n    - a.mp3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        load_moods(f, {"a.mp3"})


@pytest.mark.parametrize("text,match", [
    ("moods: 5\n", "expected a list"),
    ("other: []\n", "'moods' key"),
    ("- name: A\n  seeds: a.mp3\n", "'seeds' list"),
    ("- just a string\n", "'seeds' list"),
])
def test_moods_shape_errors_raise(tmp_path, text, match):
    f = tmp_path / "m.yaml"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_moods(f, {"a.mp3"})


def test_wide_seed_threshold_is_raised_to_library_floor():
    # Two seeds 80deg apart give a seed threshold of cos(80deg) = 0.17, which would
    # admit nearly every song; the library floor (85th percentile pair cosine) binds.
    embs = {"a": _angle(0), "b": _angle(80)}
    for i in range(40):
        embs[f"t{i:02d}"] = _angle(i * 2)
    floor = library_floor(embs)
    sel = select(Mood("m", ["a", "b"], None), embs, floor=floor)
    assert sel.seed_threshold == pytest.approx(np.cos(np.radians(80)))
    assert floor > sel.seed_threshold
    assert sel.threshold == floor
    assert all(s >= floor for n, s in sel.songs if n not in {"a", "b"})
    wide = select(Mood("m", ["a", "b"], None), embs, floor=NO_FLOOR)
    assert sel.passed < wide.passed == len(embs)
    assert len(sel.songs) == sel.passed


def test_library_floor_is_the_cohesion_gate_percentile():
    embs = {f"t{i}": _angle(i * 7) for i in range(20)}
    unit = np.stack([v / np.linalg.norm(v) for v in embs.values()])
    assert library_floor(embs) == pytest.approx(pair_percentile(unit, LIBRARY_PAIR_PERCENTILE))
    assert LIBRARY_PAIR_PERCENTILE == 85.0


def test_selection_describe_reports_threshold_passed_kept():
    embs = {"a": _angle(0), "b": _angle(4)}
    for i in range(60):
        embs[f"t{i:02d}"] = _angle(i * 0.05)
    sel = select(Mood("m", ["a", "b"], None), embs, floor=0.5)
    assert sel.passed == 62 and len(sel.songs) == 40
    assert sel.describe() == (f"threshold {np.cos(np.radians(4)):.3f} (seeds {np.cos(np.radians(4)):.3f}, "
                              "library floor 0.500), passed 62, kept 40 before overlap resolution")
    one = select(Mood("m", ["a"], None), embs, floor=0.5)
    assert one.threshold is None and one.describe() == "1 seed, the 15 nearest songs"
