import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Callable

import numpy as np

from mc.moods import Mood, members
from mc.soundalike import soundalike_groups
from mc.store import Embedding

MAX_JACCARD = 0.5
TOP_K = 25
MAX_MOODS = 6
COHESION_PERCENTILE = 85.0
N_EXAMPLES = 5
N_PHRASES = 5
N_TAGS = 5

# Scene-level atmospheres only; never activities or basic emotions.
ATMOSPHERE_PHRASES = [
    "empty highway after midnight",
    "slow dance in a dim apartment",
    "sunrise over still water",
    "rain on a tin roof",
    "neon reflections on wet pavement",
    "last train through a sleeping town",
    "dust drifting through afternoon light",
    "a crowded room just before dawn",
    "wind across an open field",
    "candlelit dinner in an old house",
    "snow falling on a silent street",
    "a long drive through desert heat",
    "waves breaking against a night harbour",
    "cigarette smoke in a corner booth",
    "fog lifting off a mountain lake",
    "rooftop party at golden hour",
    "a quiet library in winter",
    "city lights seen from a moving taxi",
    "summer storm approaching over the hills",
    "dim basement with a flickering lamp",
    "morning coffee in an empty kitchen",
    "carnival lights fading at closing time",
    "forest path under heavy canopy",
    "an abandoned ballroom with broken windows",
    "street market at dusk",
]

PhraseFn = Callable[[np.ndarray], list[tuple[str, float]]]


def _unit_rows(vectors: list[np.ndarray]) -> np.ndarray:
    x = np.stack([np.asarray(v, dtype=np.float64) for v in vectors])
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("zero-length embedding cannot be normalised")
    return x / norms


def _coherence(unit: np.ndarray) -> float:
    n = len(unit)
    if n < 2:
        raise ValueError("coherence needs at least 2 vectors")
    sims = unit @ unit.T
    return float((sims.sum() - n) / (n * (n - 1)))


def _centroid(unit: np.ndarray) -> np.ndarray:
    c = unit.mean(axis=0)
    norm = np.linalg.norm(c)
    if norm == 0:
        raise ValueError("members cancel out; centroid is undefined")
    return c / norm


def members_hash(files: list[str]) -> str:
    return hashlib.sha1("\n".join(sorted(files)).encode("utf-8")).hexdigest()[:12]


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b)


def _aggregate(files: list[str], descriptors: dict[str, dict]) -> dict:
    rows = [descriptors[f] for f in files]
    tags = Counter(t for r in rows for t in r["tags"])
    top = sorted(tags.items(), key=lambda kv: (-kv[1], kv[0]))[:N_TAGS]
    return {
        "tempo": float(np.mean([r["tempo"] for r in rows])),
        "major_share": float(np.mean([1.0 if r["mode"] == "major" else 0.0 for r in rows])),
        "energy": float(np.mean([r["energy"] for r in rows])),
        "tags": [t for t, _ in top],
    }


def _phrases(centroid: np.ndarray, phrase_fn: PhraseFn) -> list[dict]:
    scored = phrase_fn(centroid)
    for phrase, _ in scored:
        if phrase not in ATMOSPHERE_PHRASES:
            raise ValueError(f"phrase_fn returned a phrase outside ATMOSPHERE_PHRASES: {phrase!r}")
    top = sorted(scored, key=lambda t: (-t[1], t[0]))[:N_PHRASES]
    return [{"phrase": p, "score": float(s)} for p, s in top]


def _candidate(cid: str, kind: str, files: list[str], vecs: dict[str, np.ndarray],
               descriptors: dict[str, dict], phrase_fn: PhraseFn, **extra) -> dict:
    unit = _unit_rows([vecs[f] for f in files])
    centroid = _centroid(unit)
    order = sorted(range(len(files)), key=lambda i: (-float(unit[i] @ centroid), files[i]))
    return {
        "id": cid,
        "kind": kind,
        "members": list(files),
        "members_hash": members_hash(files),
        "examples": [files[i] for i in order[:N_EXAMPLES]],
        "coherence": _coherence(unit),
        "descriptors": _aggregate(files, descriptors),
        "phrases": _phrases(centroid, phrase_fn),
        **extra,
    }


def _phrase_matrix(files: list[str], vecs: dict[str, np.ndarray], phrase_fn: PhraseFn
                   ) -> dict[str, np.ndarray]:
    """Standardised score of every phrase for every song (array order = files)."""
    rows = []
    for f in files:
        scored = phrase_fn(vecs[f])
        for phrase, _ in scored:
            if phrase not in ATMOSPHERE_PHRASES:
                raise ValueError(f"phrase_fn returned a phrase outside ATMOSPHERE_PHRASES: {phrase!r}")
        rows.append(dict(scored))
    names = list(rows[0])
    if any(list(r) != names for r in rows):
        raise ValueError("phrase_fn returned different phrases for different songs")
    z = np.array([[r[p] for p in names] for r in rows])
    # Centre each song across phrases: a song with high affinity to every phrase
    # (a hub) must not win all of them, only the phrases it stands out on.
    z = z - z.mean(axis=1, keepdims=True)
    return {p: z[:, i] for i, p in enumerate(names)}


def _pair_percentile(unit: np.ndarray, percentile: float) -> float:
    sims = unit @ unit.T
    return float(np.percentile(sims[np.triu_indices(len(unit), k=1)], percentile))


def _mood_groups(files: list[str], vecs: dict[str, np.ndarray], phrase_fn: PhraseFn,
                 existing: list[set[str]], taken: list[set[str]], top_k: int, max_kept: int,
                 style_unit: dict[str, np.ndarray], min_cohesion: float
                 ) -> list[tuple[str, list[str], float]]:
    """(phrase, members) pairs: the top_k songs per phrase by standardised score, phrases
    taken in descending order of their top-k mean score; a group whose Jaccard with any
    set in `existing`/`taken` or an already-kept group exceeds MAX_JACCARD is dropped."""
    if len(files) < top_k:
        raise ValueError(f"need at least {top_k} songs for mood candidates, got {len(files)}")
    ranked = []
    for phrase, scores in _phrase_matrix(files, vecs, phrase_fn).items():
        order = sorted(range(len(files)), key=lambda i: (-scores[i], files[i]))[:top_k]
        ranked.append((float(scores[order].mean()), phrase, [files[i] for i in order]))
    ranked.sort(key=lambda t: (-t[0], t[1]))
    kept: list[tuple[str, list[str], float]] = []
    for _, phrase, group in ranked:
        g = set(group)
        cohesion = _coherence(np.stack([style_unit[f] for f in group]))
        if cohesion < min_cohesion:
            continue
        others = existing + taken + [set(m) for _, m, _ in kept]
        if all(_jaccard(g, o) <= MAX_JACCARD for o in others):
            kept.append((phrase, group, cohesion))
            if len(kept) == max_kept:
                break
    return kept


def discover(embs: dict[str, Embedding], moods: list[Mood], out: Path, *,
             descriptors: dict[str, dict], phrase_fn: PhraseFn,
             top_k: int = TOP_K, max_moods: int = MAX_MOODS,
             cohesion_percentile: float = COHESION_PERCENTILE) -> list[dict]:
    """Propose mood candidates (the top_k songs per CLAP atmosphere phrase) and
    sound-alike candidates (clusters of style vectors). A mood candidate that overlaps
    an existing mood, a kept mood candidate or a sound-alike group (Jaccard > MAX_JACCARD)
    is dropped, as is one whose mean pairwise style cosine is below the cohesion_percentile of
    all library pair cosines; at most max_moods are kept. Writes the list to `out` and returns it."""
    missing = sorted(set(embs) - set(descriptors))
    if missing:
        raise KeyError(f"no descriptors for {missing[0]!r} ({len(missing)} missing)")
    mood_vecs = {f: e.mood for f, e in embs.items()}
    style_vecs = {f: e.style for f, e in embs.items()}

    existing = [{m for m, _ in members(mood, mood_vecs)} for mood in moods]
    sound_groups = soundalike_groups(style_vecs)
    files = list(embs)
    style_unit = dict(zip(files, _unit_rows([style_vecs[f] for f in files])))
    min_cohesion = _pair_percentile(np.stack([style_unit[f] for f in files]), cohesion_percentile)
    mood_groups = _mood_groups(files, mood_vecs, phrase_fn, existing,
                               [set(g) for g in sound_groups], top_k, max_moods,
                               style_unit, min_cohesion)
    if not mood_groups:
        print("no coherent scene candidates")

    candidates = []
    for n, (phrase, group, cohesion) in enumerate(mood_groups, 1):
        candidates.append(_candidate(f"mood-{n}", "mood", group, mood_vecs, descriptors,
                                     phrase_fn, phrase=phrase, cohesion=cohesion,
                                     cohesion_threshold=min_cohesion))
    for n, group in enumerate(sound_groups, 1):
        candidates.append(_candidate(f"sound-{n}", "soundalike", group, style_vecs, descriptors, phrase_fn))

    Path(out).write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    return candidates
