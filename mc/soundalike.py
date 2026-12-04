import numpy as np
from sklearn.cluster import HDBSCAN


def soundalike_groups(embs: dict[str, np.ndarray], min_size: int = 5,
                      max_size: int = 40) -> list[list[str]]:
    """Disjoint density clusters of min_size..max_size songs. Songs HDBSCAN calls noise
    are dropped; a cluster above max_size is split again until its pieces fit."""
    if min_size < 2:
        raise ValueError(f"min_size must be >= 2, got {min_size}")
    if max_size < min_size:
        raise ValueError(f"max_size {max_size} is below min_size {min_size}")
    if len(embs) < min_size:
        raise ValueError(f"need at least {min_size} embeddings, got {len(embs)}")
    names = list(embs)
    x = np.stack([np.asarray(embs[n], dtype=np.float64) for n in names])
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("zero-length embedding cannot be normalised")
    x = x / norms
    groups = _cluster(x, names, min_size, min_samples=None, leaf=False)
    out: list[list[str]] = []
    index = {n: i for i, n in enumerate(names)}
    for g in groups:
        out += _split(g, x, index, min_size, max_size)
    # Guaranteed by construction; a violation is a bug, not data.
    assert all(min_size <= len(g) <= max_size for g in out), "group outside [min_size, max_size]"
    assert len({n for g in out for n in g}) == sum(len(g) for g in out), "groups overlap"
    return sorted(out, key=len, reverse=True)


def _cluster(x: np.ndarray, names: list[str], min_size: int, *, min_samples: int | None,
             leaf: bool) -> list[list[str]]:
    labels = HDBSCAN(
        min_cluster_size=min_size, min_samples=min_samples, metric="euclidean", copy=True,
        cluster_selection_method="leaf" if leaf else "eom",
    ).fit_predict(x)
    return [[n for n, label in zip(names, labels) if label == c] for c in sorted(set(labels) - {-1})]


def _split(group: list[str], x: np.ndarray, index: dict[str, int], min_size: int,
           max_size: int) -> list[list[str]]:
    """Re-cluster a group above max_size on its own (leaf selection) with a growing
    min_samples until every piece fits; songs that fall out of every cluster are dropped."""
    if len(group) <= max_size:
        return [group]
    sub = x[[index[n] for n in group]]
    min_samples = min_size
    while min_samples < len(group):
        parts = _cluster(sub, group, min_size, min_samples=min_samples, leaf=True)
        if parts and parts != [group]:
            out: list[list[str]] = []
            for part in parts:
                out += _split(part, x, index, min_size, max_size)
            return out
        min_samples *= 2
    return []
