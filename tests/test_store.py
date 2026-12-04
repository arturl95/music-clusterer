import dataclasses
import unicodedata
from pathlib import Path

import numpy as np
import pytest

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


def test_store_context_manager_closes(tmp_path):
    import sqlite3

    with Store(tmp_path / "c.db") as s:
        s.put(track(), "m1", Embedding(np.ones(2, dtype=np.float32), np.ones(2, dtype=np.float32),
                                       np.ones(2, dtype=np.float32), {}))
    with pytest.raises(sqlite3.ProgrammingError):
        s.all("m1")


def test_store_rejects_non_nfc_key(tmp_path):
    nfd = unicodedata.normalize("NFD", "é.mp3")
    t = Track(Path("/x") / nfd, nfd, 1, 1.0, None, None)
    with Store(tmp_path / "c.db") as s:
        with pytest.raises(ValueError, match="NFC"):
            s.put(t, "m", Embedding(np.ones(2), np.ones(2), np.ones(2), {}))
