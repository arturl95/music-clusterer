import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Callable

import numpy as np

from mc.moods import MIN_SEEDS, Mood, members
from mc.soundalike import soundalike_groups
from mc.store import Embedding

MAX_JACCARD = 0.5
N_EXAMPLES = 5
N_PHRASES = 5
N_TAGS = 5
N_SEED_SUGGESTIONS = 10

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


def _phrases(centroid: np.ndarray, phrase_fn: PhraseFn | None) -> list[dict]:
    if phrase_fn is None:
        return []
    scored = phrase_fn(centroid)
    for phrase, _ in scored:
        if phrase not in ATMOSPHERE_PHRASES:
            raise ValueError(f"phrase_fn returned a phrase outside ATMOSPHERE_PHRASES: {phrase!r}")
    top = sorted(scored, key=lambda t: (-t[1], t[0]))[:N_PHRASES]
    return [{"phrase": p, "score": float(s)} for p, s in top]


def _candidate(cid: str, kind: str, files: list[str], vecs: dict[str, np.ndarray],
               descriptors: dict[str, dict], phrase_fn: PhraseFn | None, **extra) -> dict:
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


def discover(embs: dict[str, Embedding], moods: list[Mood], out: Path, *,
             descriptors: dict[str, dict], phrase_fn: PhraseFn | None = None) -> list[dict]:
    """Propose mood candidates (clusters of mood vectors), sound-alike candidates
    (clusters of style vectors) and extra seeds for moods with too few seeds.
    Writes the list to `out` and returns it."""
    missing = sorted(set(embs) - set(descriptors))
    if missing:
        raise KeyError(f"no descriptors for {missing[0]!r} ({len(missing)} missing)")
    mood_vecs = {f: e.mood for f, e in embs.items()}
    style_vecs = {f: e.style for f, e in embs.items()}

    existing = [
        {m for m, _ in members(mood, mood_vecs)}
        for mood in moods if len(mood.seeds) >= MIN_SEEDS
    ]

    def novel(group: list[str]) -> bool:
        return all(_jaccard(set(group), e) <= MAX_JACCARD for e in existing)

    candidates = []
    mood_groups = [g for g in soundalike_groups(mood_vecs) if novel(g)]
    for n, group in enumerate(mood_groups, 1):
        candidates.append(_candidate(f"mood-{n}", "mood", group, mood_vecs, descriptors, phrase_fn))
    sound_groups = soundalike_groups(style_vecs)
    for n, group in enumerate(sound_groups, 1):
        candidates.append(_candidate(f"sound-{n}", "soundalike", group, style_vecs, descriptors, phrase_fn))

    for i, mood in enumerate(moods, 1):
        if len(mood.seeds) >= MIN_SEEDS:
            continue
        if not mood.seeds:
            raise ValueError(f"mood #{i} ({mood.name!r}) has no seeds to extend")
        for s in mood.seeds:
            if s not in mood_vecs:
                raise KeyError(f"seed has no embedding: {s!r}")
        seed_unit = _unit_rows([mood_vecs[s] for s in mood.seeds])
        others = [f for f in mood_vecs if f not in set(mood.seeds)]
        other_unit = _unit_rows([mood_vecs[f] for f in others])
        # Highest cosine to any one seed, as in mc.moods.members.
        sims = (other_unit @ seed_unit.T).max(axis=1)
        order = sorted(range(len(others)), key=lambda k: (-float(sims[k]), others[k]))
        picked = [others[k] for k in order[:N_SEED_SUGGESTIONS]]
        candidates.append(_candidate(
            f"seed-{i}-suggestions", "seed-suggestion", picked, mood_vecs, descriptors,
            phrase_fn, mood=mood.name, seeds=list(mood.seeds),
        ))

    Path(out).write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    return candidates
