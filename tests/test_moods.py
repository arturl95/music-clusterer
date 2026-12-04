import unicodedata

import numpy as np
import pytest

from mc.moods import Mood, OverlapError, load_moods, members, resolve_overlaps, threshold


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


def test_mood_requires_three_seeds_for_build():
    mood = Mood("m", ["a", "b"], None)
    embs = {"a": np.array([1.0, 0]), "b": np.array([0.9, 0.1])}
    with pytest.raises(ValueError, match="3 seeds"):
        members(mood, embs)
    with pytest.raises(ValueError, match="3 seeds"):
        threshold(mood, embs)


def test_missing_seed_embedding_raises():
    mood = Mood("m", ["a", "b", "z"], None)
    embs = {"a": np.array([1.0, 0]), "b": np.array([1.0, 0.1])}
    with pytest.raises(KeyError, match="z"):
        members(mood, embs)


def _angle(deg):
    r = np.radians(deg)
    return np.array([np.cos(r), np.sin(r)])


def test_members_capped_and_sorted():
    embs = {f"s{i}": _angle(i) for i in range(3)}
    for i in range(100):
        embs[f"t{i:03d}"] = _angle(i * 0.05)
    embs["far.mp3"] = _angle(90)
    mood = Mood("m", ["s0", "s1", "s2"], None)
    out = members(mood, embs)
    assert len(out) == 40
    scores = [s for _, s in out]
    assert scores == sorted(scores, reverse=True)
    names = [n for n, _ in out]
    assert {"s0", "s1", "s2"} <= set(names)
    assert "far.mp3" not in names


def test_members_excludes_below_threshold_but_keeps_seeds():
    embs = {"a": _angle(0), "b": _angle(4), "c": _angle(8), "near": _angle(5), "far": _angle(60)}
    out = dict(members(Mood("m", ["a", "b", "c"], None), embs))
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
    out = members(Mood("m", ["a", "b", "c"], None), embs, cap=5)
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
