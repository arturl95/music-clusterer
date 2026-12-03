import json

import numpy as np
import pytest

from mc.discover import ATMOSPHERE_PHRASES, discover
from mc.moods import Mood
from mc.store import Embedding


def _data():
    rng = np.random.default_rng(0)
    dim = 32
    embs, desc = {}, {}
    for b in range(3):
        center = np.zeros(dim)
        center[b * 10] = 10.0
        for i in range(8):
            v = center + rng.normal(0, 0.1, dim)
            name = f"b{b}_{i}.mp3"
            embs[name] = Embedding(v, v, v, {})
            desc[name] = {"tempo": 100.0 + b, "mode": "major" if i % 2 else "minor",
                          "energy": 0.5, "tags": ["rock", f"t{b}"]}
    for i in range(20):
        v = rng.normal(0, 5.0, dim)
        name = f"noise_{i}.mp3"
        embs[name] = Embedding(v, v, v, {})
        desc[name] = {"tempo": 90.0, "mode": "minor", "energy": 0.1, "tags": []}
    return embs, desc


def test_discover_writes_both_kinds(tmp_path):
    embs, desc = _data()
    out = tmp_path / "c.json"
    cands = discover(embs, [], out, descriptors=desc)
    assert json.loads(out.read_text()) == cands
    ids = [c["id"] for c in cands]
    assert ids == ["mood-1", "mood-2", "mood-3", "sound-1", "sound-2", "sound-3"]
    assert {c["kind"] for c in cands} == {"mood", "soundalike"}
    c = cands[0]
    assert c["phrases"] == []
    assert 0 < c["descriptors"]["major_share"] < 1
    assert c["descriptors"]["tags"][0] == "rock"
    assert all(f.startswith("b2_") for f in c["examples"])


def test_discover_drops_overlapping_candidates(tmp_path):
    embs, desc = _data()
    seeds = [f"b0_{i}.mp3" for i in range(3)]
    cands = discover(embs, [Mood("m", seeds, None)], tmp_path / "c.json", descriptors=desc)
    moods_c = [c for c in cands if c["kind"] == "mood"]
    assert len(moods_c) == 2
    assert all(not set(c["members"]) >= set(seeds) for c in moods_c)
    # a sound-alike group overlapping the mood is kept
    assert len([c for c in cands if c["kind"] == "soundalike"]) == 3
    assert any(set(c["members"]) >= set(seeds) for c in cands if c["kind"] == "soundalike")


def test_discover_examples_are_central(tmp_path):
    embs, desc = _data()
    cands = discover(embs, [], tmp_path / "c.json", descriptors=desc)
    for c in cands:
        assert len(c["examples"]) == 5
        vecs = {f: embs[f].mood / np.linalg.norm(embs[f].mood) for f in c["members"]}
        cen = np.mean(list(vecs.values()), axis=0)
        cen /= np.linalg.norm(cen)
        ranked = sorted(c["members"], key=lambda f: -float(vecs[f] @ cen))
        assert c["examples"] == ranked[:5]


def test_missing_descriptor_raises(tmp_path):
    embs, desc = _data()
    del desc["noise_3.mp3"]
    with pytest.raises(KeyError, match="noise_3.mp3"):
        discover(embs, [], tmp_path / "c.json", descriptors=desc)


def test_seed_suggestions_for_small_mood(tmp_path):
    embs, desc = _data()
    mood = Mood("m", ["b1_0.mp3"], None)
    cands = discover(embs, [mood], tmp_path / "c.json", descriptors=desc)
    s = [c for c in cands if c["kind"] == "seed-suggestion"]
    assert [c["id"] for c in s] == ["seed-1-suggestions"]
    assert "b1_0.mp3" not in s[0]["members"]
    assert all(f.startswith("b1_") for f in s[0]["members"][:7])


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
