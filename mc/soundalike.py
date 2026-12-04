import numpy as np
from sklearn.cluster import HDBSCAN


def soundalike_groups(embs: dict[str, np.ndarray], min_size: int = 5) -> list[list[str]]:
    """Disjoint density clusters of songs; songs HDBSCAN calls noise are dropped."""
    if min_size < 2:
        raise ValueError(f"min_size must be >= 2, got {min_size}")
    if len(embs) < min_size:
        raise ValueError(f"need at least {min_size} embeddings, got {len(embs)}")
    names = list(embs)
    x = np.stack([np.asarray(embs[n], dtype=np.float64) for n in names])
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("zero-length embedding cannot be normalised")
    x = x / norms
    labels = HDBSCAN(min_cluster_size=min_size, metric="euclidean", copy=True).fit_predict(x)
    groups = [
        [n for n, label in zip(names, labels) if label == c]
        for c in sorted(set(labels) - {-1})
    ]
    # HDBSCAN's min_cluster_size guarantees this; a violation is a bug, not data.
    assert all(len(g) >= min_size for g in groups), "HDBSCAN returned a cluster below min_size"
    return sorted(groups, key=len, reverse=True)
