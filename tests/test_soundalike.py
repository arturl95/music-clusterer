import numpy as np
import pytest

from mc.soundalike import soundalike_groups


def _data():
    rng = np.random.default_rng(0)
    dim = 32
    embs = {}
    for b in range(3):
        center = np.zeros(dim)
        center[b * 10] = 10.0
        for i in range(8):
            embs[f"b{b}_{i}.mp3"] = center + rng.normal(0, 0.1, dim)
    for i in range(20):
        embs[f"noise_{i}.mp3"] = rng.normal(0, 5.0, dim)
    return embs


def test_groups_disjoint_min5():
    groups = soundalike_groups(_data())
    assert len(groups) == 3
    assert all(len(g) >= 5 for g in groups)
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            assert not set(a) & set(b)
    assert [len(g) for g in groups] == sorted((len(g) for g in groups), reverse=True)


def test_noise_dropped():
    embs = _data()
    groups = soundalike_groups(embs)
    members = {f for g in groups for f in g}
    dropped = set(embs) - members
    # Isolated points are unassigned, and only noise is ever dropped.
    assert len(dropped) >= 10
    assert all(f.startswith("noise_") for f in dropped)
    # Each blob stays whole in one group and no group mixes blobs.
    for b in range(3):
        blob = {f"b{b}_{i}.mp3" for i in range(8)}
        assert sum(blob <= set(g) for g in groups) == 1
    for g in groups:
        assert len({f[:2] for f in g if f.startswith("b")}) == 1


def test_min_size_below_two_raises():
    with pytest.raises(ValueError, match="min_size"):
        soundalike_groups(_data(), min_size=1)


def test_too_few_embeddings_raises():
    with pytest.raises(ValueError, match="at least 5"):
        soundalike_groups({f"{i}.mp3": np.ones(4) for i in range(4)})


def test_zero_vector_raises():
    embs = _data()
    embs["zero.mp3"] = np.zeros(32)
    with pytest.raises(ValueError, match="zero-length"):
        soundalike_groups(embs)


def test_oversized_blob_is_split_to_at_most_40():
    rng = np.random.default_rng(1)
    dim = 16
    embs = {}
    # One dense cloud of 120 songs made of three sub-blobs close to each other.
    for sub in range(3):
        centre = np.zeros(dim)
        centre[0] = 10.0
        centre[1 + sub] = 1.5
        for i in range(40):
            embs[f"big{sub}_{i}.mp3"] = centre + rng.normal(0, 0.05, dim)
    groups = soundalike_groups(embs)
    assert groups and all(5 <= len(g) <= 40 for g in groups)
    flat = [f for g in groups for f in g]
    assert len(flat) == len(set(flat))
    assert len(groups) >= 3


def test_no_group_over_max_size_on_structureless_cloud():
    rng = np.random.default_rng(2)
    embs = {f"s{i}.mp3": rng.normal(0, 1.0, 8) + np.array([20.0] + [0] * 7) for i in range(200)}
    groups = soundalike_groups(embs, max_size=40)
    assert all(len(g) <= 40 for g in groups)


def test_max_size_below_min_size_raises():
    with pytest.raises(ValueError, match="max_size"):
        soundalike_groups(_data(), min_size=5, max_size=4)
