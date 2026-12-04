import json

import numpy as np
import pytest

from mc.discover import ATMOSPHERE_PHRASES, discover, members_hash
from mc.moods import Mood
from mc.store import Embedding

DIM = 32


def _data():
    """27 songs named s<style>m<mood>_<k>. Style blobs and mood blobs cut
    across each other: every style blob holds all three mood blobs."""
    rng = np.random.default_rng(0)
    embs, desc = {}, {}
    for sb in range(3):
        for mb in range(3):
            for k in range(3):
                style = np.zeros(DIM)
                style[sb * 10] = 10.0
                mood = np.zeros(DIM)
                mood[mb * 10 + 1] = 10.0
                name = f"s{sb}m{mb}_{k}.mp3"
                embs[name] = Embedding(
                    style + rng.normal(0, 0.1, DIM), mood + rng.normal(0, 0.1, DIM),
                    np.zeros(DIM) + 1.0, {},
                )
                desc[name] = {"tempo": 100.0 + sb, "mode": "major" if k % 2 else "minor",
                              "energy": 0.5, "tags": ["rock", f"t{sb}"]}
    return embs, desc


def _label(name: str, axis: str) -> str:
    return name.split("_")[0][0:2] if axis == "style" else name.split("_")[0][2:]


P = ATMOSPHERE_PHRASES


def blob_scorer(coords: dict[int, int], scale: dict[int, float] | None = None):
    """Fake phrase scorer: phrase i scores a vector by its coordinate coords[i]."""
    def fn(v):
        return [(P[i], float(v[c]) * (scale or {}).get(i, 1.0)) for i, c in coords.items()]
    return fn


# mood blob mb lives on coordinate mb*10+1; style blob sb on coordinate sb*10
MOOD_FN = blob_scorer({0: 1, 1: 11, 2: 21}, {0: 1.0, 1: 2.0, 2: 3.0})


def test_mood_candidates_are_top_k_per_phrase(tmp_path):
    embs, desc = _data()
    out = tmp_path / "c.json"
    cands = discover(embs, [], out, descriptors=desc, phrase_fn=MOOD_FN, top_k=9, cohesion_percentile=0)
    assert json.loads(out.read_text()) == cands
    assert [c["id"] for c in cands] == ["mood-1", "mood-2", "mood-3", "sound-1", "sound-2", "sound-3"]
    # phrases are taken by descending top-k mean score: phrase 2 first, phrase 0 last
    assert [c["phrase"] for c in cands[:3]] == [P[2], P[1], P[0]]
    for c, mb in zip(cands[:3], (2, 1, 0)):
        assert sorted(c["members"]) == sorted(f for f in embs if _label(f, "mood") == f"m{mb}")
        assert c["kind"] == "mood"
    assert all(c["members_hash"] == members_hash(c["members"]) for c in cands)
    assert 0 < cands[0]["descriptors"]["major_share"] < 1
    assert len(cands[0]["phrases"]) == 3


def test_top_k_smaller_than_blob_takes_best_scores(tmp_path):
    embs, desc = _data()
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc,
                     phrase_fn=blob_scorer({0: 1, 1: 11}), top_k=4, cohesion_percentile=0)
    moods_c = [c for c in cands if c["kind"] == "mood"]
    moods_c = [c for c in moods_c if c["phrase"] == P[0]]
    assert len(moods_c) == 1 and len(moods_c[0]["members"]) == 4
    # centred score of phrase 0 is (mood[1] - mood[11]) / 2
    ranked = sorted(embs, key=lambda f: (-(embs[f].mood[1] - embs[f].mood[11]), f))[:4]
    assert moods_c[0]["members"] == ranked


def test_drops_overlap_with_existing_mood(tmp_path):
    embs, desc = _data()
    seeds = [f"s{sb}m0_0.mp3" for sb in range(3)]
    cands = discover(embs, [Mood("m", seeds, None)], tmp_path / "c.json", descriptors=desc,
                     phrase_fn=MOOD_FN, top_k=9, cohesion_percentile=0)
    moods_c = [c for c in cands if c["kind"] == "mood"]
    assert [c["phrase"] for c in moods_c] == [P[2], P[1]]


def test_drops_overlap_with_kept_candidate(tmp_path):
    embs, desc = _data()
    # phrases 5 and 6 both pick mood blob 1; the one with the lower mean is dropped
    fn = blob_scorer({0: 1, 5: 11, 6: 11}, {5: 2.0, 6: 1.5})
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=fn, top_k=9, cohesion_percentile=0)
    assert [c["phrase"] for c in cands if c["kind"] == "mood"] == [P[5], P[0]]


def test_drops_overlap_with_soundalike_group(tmp_path):
    embs, desc = _data()
    # phrase 7 picks style blob 0 (a sound-alike group); give mood vectors a style component
    embs = {f: Embedding(e.style, e.mood + e.style, e.middle, e.descriptors)
            for f, e in embs.items()}
    fn = blob_scorer({0: 1, 7: 0}, {7: 5.0})
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=fn, top_k=9, cohesion_percentile=0)
    assert [c["phrase"] for c in cands if c["kind"] == "mood"] == [P[0]]
    assert len([c for c in cands if c["kind"] == "soundalike"]) == 3


def test_at_most_six_mood_candidates(tmp_path):
    rng = np.random.default_rng(1)
    dim, embs, desc = 40, {}, {}
    for j in range(8):
        for k in range(5):
            mood = np.zeros(dim)
            mood[j] = 10.0
            style = np.zeros(dim)
            style[j // 2] = 10.0
            name = f"g{j}_{k}.mp3"
            embs[name] = Embedding(style + rng.normal(0, 0.1, dim), mood + rng.normal(0, 0.1, dim),
                                   np.ones(dim), {})
            desc[name] = {"tempo": 100.0, "mode": "major", "energy": 0.5, "tags": []}
    fn = blob_scorer({j: j for j in range(8)}, {j: 1.0 + j for j in range(8)})
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=fn, top_k=5, cohesion_percentile=0)
    moods_c = [c for c in cands if c["kind"] == "mood"]
    assert [c["id"] for c in moods_c] == [f"mood-{n}" for n in range(1, 7)]
    assert [c["phrase"] for c in moods_c] == [P[j] for j in (7, 6, 5, 4, 3, 2)]


def test_discover_needs_phrase_fn_and_enough_songs(tmp_path):
    embs, desc = _data()
    with pytest.raises(ValueError, match="at least 30 songs"):
        discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=MOOD_FN, top_k=30, cohesion_percentile=0)
    with pytest.raises(TypeError):
        discover(embs, [], tmp_path / "c.json", descriptors=desc)


def test_discover_examples_are_central(tmp_path):
    embs, desc = _data()
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=MOOD_FN, top_k=9, cohesion_percentile=0)
    for c in cands:
        field = "mood" if c["kind"] == "mood" else "style"
        assert len(c["examples"]) == 5
        vecs = {f: getattr(embs[f], field) / np.linalg.norm(getattr(embs[f], field))
                for f in c["members"]}
        cen = np.mean(list(vecs.values()), axis=0)
        cen /= np.linalg.norm(cen)
        ranked = sorted(c["members"], key=lambda f: (-float(vecs[f] @ cen), f))
        assert c["examples"] == ranked[:5]


def test_missing_descriptor_raises(tmp_path):
    embs, desc = _data()
    del desc["s1m1_1.mp3"]
    with pytest.raises(KeyError, match="s1m1_1.mp3"):
        discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=MOOD_FN, top_k=9, cohesion_percentile=0)


def test_phrase_fn_outside_list_raises(tmp_path):
    embs, desc = _data()
    bad = lambda v: [("happy gym workout", 1.0)]
    with pytest.raises(ValueError, match="outside ATMOSPHERE_PHRASES"):
        discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=bad, top_k=9, cohesion_percentile=0)


def test_phrases_are_scenes():
    banned = ("gym", "workout", "happy", "sad")
    assert all(b not in p.split() for p in ATMOSPHERE_PHRASES for b in banned)
    assert 20 <= len(ATMOSPHERE_PHRASES) <= 30


def test_hub_song_is_centred_out_of_other_phrases(tmp_path):
    embs, desc = _data()
    hub = "s0m0_0.mp3"
    e = embs[hub]
    mood = e.mood.copy()
    mood[31] = 50.0
    embs[hub] = Embedding(e.style, mood, e.middle, e.descriptors)
    base = blob_scorer({0: 1, 1: 11, 2: 21}, {0: 1.0, 1: 2.0, 2: 3.0})
    fn = lambda v: [(p, s + float(v[31])) for p, s in base(v)]
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=fn,
                     top_k=9, cohesion_percentile=0)
    assert [c["phrase"] for c in cands if c["kind"] == "mood"] == [P[2], P[1], P[0]]
    assert [c["id"] for c in cands if c["kind"] == "mood" and hub in c["members"]] == ["mood-3"]


def test_incoherent_candidates_fail_the_cohesion_gate(tmp_path, capsys):
    embs, desc = _data()
    # each mood blob spans all three style blobs, so its members sound unlike each other
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=MOOD_FN, top_k=9)
    assert [c["kind"] for c in cands] == ["soundalike"] * 3
    assert "no coherent scene candidates" in capsys.readouterr().out


def test_coherent_candidate_passes_and_records_cohesion(tmp_path):
    embs, desc = _data()
    # phrase 7 picks style blob 0 through a style component in the mood vectors
    embs = {f: Embedding(e.style, e.mood + e.style, e.middle, e.descriptors) for f, e in embs.items()}
    fn = blob_scorer({7: 0, 8: 10})
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=fn, top_k=4,
                     cohesion_percentile=70)
    moods_c = [c for c in cands if c["kind"] == "mood"]
    assert moods_c and all(c["cohesion"] >= c["cohesion_threshold"] for c in moods_c)
