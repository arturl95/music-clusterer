import numpy as np
import pytest

from mc.similarity import cosine_matrix, loo_ranks


def test_cosine_matrix_values():
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    b = np.array([[3.0, 0.0], [1.0, 1.0]])
    got = cosine_matrix(a, b)
    assert got.shape == (2, 2)
    assert np.allclose(got, [[1.0, 1 / np.sqrt(2)], [0.0, 1 / np.sqrt(2)]])


def test_cosine_matrix_rejects_zero_vector():
    with pytest.raises(ValueError, match="zero"):
        cosine_matrix(np.zeros((1, 3)), np.ones((1, 3)))


def test_loo_ranks_perfect():
    rng = np.random.default_rng(0)
    centre = rng.normal(size=32)
    embs = {f"song{i}": rng.normal(size=32) for i in range(200)}
    seeds = [f"seed{i}" for i in range(4)]
    for s in seeds:
        embs[s] = centre + 0.01 * rng.normal(size=32)
    assert loo_ranks(seeds, embs) == [1, 1, 1, 1]


def test_loo_ranks_random():
    rng = np.random.default_rng(42)
    embs = {f"song{i}": rng.normal(size=64) for i in range(500)}
    centre = rng.normal(size=64)
    embs["a"] = centre + 0.01 * rng.normal(size=64)
    embs["b"] = centre + 0.01 * rng.normal(size=64)
    embs["random"] = rng.normal(size=64)
    ranks = loo_ranks(["a", "b", "random"], embs)
    assert ranks[2] > 20


def test_loo_rank_counts_only_non_seed_songs_and_held_out_seed():
    embs = {
        "s1": np.array([1.0, 0.0]),
        "s2": np.array([1.0, 0.01]),
        "s3": np.array([0.0, 1.0]),
        "x": np.array([1.0, 0.5]),
        "y": np.array([-1.0, 0.0]),
    }
    # Held-out s3 vs query mean of s1, s2 (near [1, 0]): x scores higher than s3, y lower.
    assert loo_ranks(["s1", "s2", "s3"], embs)[2] == 2


def test_loo_ranks_needs_two_seeds():
    with pytest.raises(ValueError, match="at least 2"):
        loo_ranks(["a"], {"a": np.ones(3), "b": np.ones(3)})


def test_loo_ranks_missing_seed():
    with pytest.raises(KeyError, match="nope"):
        loo_ranks(["a", "nope"], {"a": np.ones(3), "b": np.ones(3)})
