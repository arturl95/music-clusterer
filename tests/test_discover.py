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


def test_discover_writes_both_kinds(tmp_path):
    embs, desc = _data()
    out = tmp_path / "c.json"
    cands = discover(embs, [], out, descriptors=desc)
    assert json.loads(out.read_text()) == cands
    assert [c["id"] for c in cands] == ["mood-1", "mood-2", "mood-3", "sound-1", "sound-2", "sound-3"]
    assert all(c["members_hash"] == members_hash(c["members"]) for c in cands)
    c = cands[0]
    assert c["phrases"] == []
    assert 0 < c["descriptors"]["major_share"] < 1
    assert c["descriptors"]["tags"][0] == "rock"


def test_groups_follow_their_own_field(tmp_path):
    embs, desc = _data()
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc)
    for c in cands:
        axis = "mood" if c["id"].startswith("mood-") else "style"
        assert len(c["members"]) == 9
        assert len({_label(f, axis) for f in c["members"]}) == 1
        # and it cuts across the other field
        other = "style" if axis == "mood" else "mood"
        assert len({_label(f, other) for f in c["members"]}) == 3


def test_discover_drops_overlapping_candidates(tmp_path):
    embs, desc = _data()
    seeds = [f"s{sb}m0_0.mp3" for sb in range(3)]
    cands = discover(embs, [Mood("m", seeds, None)], tmp_path / "c.json", descriptors=desc)
    moods_c = [c for c in cands if c["kind"] == "mood"]
    assert len(moods_c) == 2
    assert all(not set(c["members"]) >= set(seeds) for c in moods_c)
    # sound-alike groups are never dropped
    assert len([c for c in cands if c["kind"] == "soundalike"]) == 3


def test_soundalike_overlapping_mood_is_kept(tmp_path):
    embs, desc = _data()
    seeds = [f"s0m{mb}_0.mp3" for mb in range(3)]
    cands = discover(embs, [Mood("m", seeds, None)], tmp_path / "c.json", descriptors=desc)
    assert len([c for c in cands if c["kind"] == "soundalike"]) == 3


def test_discover_examples_are_central(tmp_path):
    embs, desc = _data()
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc)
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
        discover(embs, [], tmp_path / "c.json", descriptors=desc)


def test_seed_suggestions_for_small_mood(tmp_path):
    embs, desc = _data()
    mood = Mood("m", ["s0m1_0.mp3"], None)
    cands = discover(embs, [mood], tmp_path / "c.json", descriptors=desc)
    s = [c for c in cands if c["kind"] == "seed-suggestion"]
    assert [c["id"] for c in s] == ["seed-1-suggestions"]
    assert "s0m1_0.mp3" not in s[0]["members"]
    assert all(_label(f, "mood") == "m1" for f in s[0]["members"][:8])


def test_phrase_fn(tmp_path):
    embs, desc = _data()
    fn = lambda v: [(p, float(i)) for i, p in enumerate(ATMOSPHERE_PHRASES)]
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=fn)
    assert len(cands[0]["phrases"]) == 5
    assert cands[0]["phrases"][0]["phrase"] == ATMOSPHERE_PHRASES[-1]
    bad = lambda v: [("happy gym workout", 1.0)]
    with pytest.raises(ValueError, match="outside ATMOSPHERE_PHRASES"):
        discover(embs, [], tmp_path / "c.json", descriptors=desc, phrase_fn=bad)


def test_phrases_are_scenes():
    banned = ("gym", "workout", "happy", "sad")
    assert all(b not in p.split() for p in ATMOSPHERE_PHRASES for b in banned)
    assert 20 <= len(ATMOSPHERE_PHRASES) <= 30


def test_seed_suggestions_follow_each_seed(tmp_path):
    # Two seeds from different mood blobs (m0, m2) plus songs that sit halfway
    # between the blobs. A seed centroid would rank the halfway songs first;
    # max cosine to any one seed ranks each seed's own neighbours first.
    embs, desc = _data()
    for k in range(3):
        mood = np.zeros(DIM)
        mood[1] = mood[21] = 10.0
        name = f"between_{k}.mp3"
        embs[name] = Embedding(np.ones(DIM), mood, np.ones(DIM), {})
        desc[name] = {"tempo": 100.0, "mode": "major", "energy": 0.5, "tags": []}
    mood = Mood("m", ["s0m0_0.mp3", "s0m2_0.mp3"], None)
    cands = discover(embs, [mood], tmp_path / "c.json", descriptors=desc)
    [s] = [c for c in cands if c["kind"] == "seed-suggestion"]
    labels = [_label(f, "mood") for f in s["members"]]
    assert set(labels) == {"m0", "m2"}
    assert not any(f.startswith("between") for f in s["members"])
