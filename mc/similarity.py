import numpy as np

# Library calibration shared by the discover cohesion gate and the mood threshold
# floor: this percentile of all library pair cosines.
LIBRARY_PAIR_PERCENTILE = 85.0


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("zero-length vector cannot be normalised")
    return x / norms


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of every row of a against every row of b."""
    return _unit_rows(a) @ _unit_rows(b).T


def pair_percentile(unit: np.ndarray, percentile: float) -> float:
    """The given percentile of the cosines of all distinct pairs of rows of `unit`
    (rows must already be unit length)."""
    if len(unit) < 2:
        raise ValueError(f"pair cosines need at least 2 vectors, got {len(unit)}")
    sims = unit @ unit.T
    return float(np.percentile(sims[np.triu_indices(len(unit), k=1)], percentile))


def loo_ranks(seeds: list[str], embs: dict[str, np.ndarray]) -> list[int]:
    """Leave-one-out rank of each seed, in seed order.

    The held-out seed competes with every non-seed song in embs. Songs are
    scored by their mean cosine similarity to the remaining seeds; rank 1 is
    best and equal scores count in the held-out seed's favour."""
    if len(seeds) < 2:
        raise ValueError(f"leave-one-out needs at least 2 seeds, got {len(seeds)}")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seed listed twice")
    for s in seeds:
        if s not in embs:
            raise KeyError(f"seed has no embedding: {s!r}")
    seed_set = set(seeds)
    others = [f for f in embs if f not in seed_set]
    if not others:
        raise ValueError("no non-seed songs to rank against")
    other_unit = _unit_rows(np.stack([embs[f] for f in others]))
    seed_unit = _unit_rows(np.stack([embs[s] for s in seeds]))
    ranks = []
    for i in range(len(seeds)):
        rest = np.delete(seed_unit, i, axis=0)
        query = rest.mean(axis=0)
        held = float(seed_unit[i] @ query)
        ranks.append(1 + int(np.count_nonzero(other_unit @ query > held)))
    return ranks
