import dataclasses
from pathlib import Path

import numpy as np

from mc.library import Track
from mc.store import Embedding, Store


def track(mtime=1.0):
    return Track(Path("/x/a.mp3"), "a.mp3", 100, mtime, "A", "T")


def test_store_roundtrip_and_invalidation(tmp_path):
    s = Store(tmp_path / "c.db")
    emb = Embedding(np.arange(4, dtype=np.float32), np.ones(3, dtype=np.float32),
                    np.zeros(5, dtype=np.float32), {"bpm": 120.5})
    s.put(track(), "m1", emb)
    got = s.get(track(), "m1")
    assert np.array_equal(got.style, emb.style)
    assert np.array_equal(got.mood, emb.mood)
    assert np.array_equal(got.middle, emb.middle)
    assert got.descriptors == {"bpm": 120.5}
    assert s.get(dataclasses.replace(track(), mtime=2.0), "m1") is None
    assert s.get(dataclasses.replace(track(), size=101), "m1") is None
    assert s.get(track(), "m2") is None
    assert list(s.all("m1")) == ["a.mp3"]
    assert s.all("m2") == {}
