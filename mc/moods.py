import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from mc.similarity import LIBRARY_PAIR_PERCENTILE, _unit_rows, pair_percentile

SINGLE_SEED_SIZE = 15
CAP = 40


class OverlapError(Exception):
    def __init__(self, pair: tuple[str, str], detail: str = ""):
        self.pair = pair
        msg = f"moods {pair[0]!r} and {pair[1]!r} cannot be separated"
        super().__init__(f"{msg}: {detail}" if detail else msg)


@dataclass
class Mood:
    name: str | None
    seeds: list[str]
    description: str | None


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def load_moods(path: Path, library_files: set[str]) -> list[Mood]:
    """Load moods; every seed must match exactly one library file after NFC."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if "moods" not in data:
            raise ValueError(f"{path}: mapping form needs a 'moods' key")
        data = data["moods"]
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of moods")
    by_nfc: dict[str, list[str]] = {}
    for f in library_files:
        by_nfc.setdefault(_nfc(f), []).append(f)
    moods = []
    for i, entry in enumerate(data):
        if not isinstance(entry, dict) or not isinstance(entry.get("seeds"), list):
            raise ValueError(f"{path}: mood #{i + 1} needs a 'seeds' list")
        seeds = []
        for raw in entry["seeds"]:
            if not isinstance(raw, str):
                raise ValueError(f"{path}: mood #{i + 1} seed {raw!r} is not a string; quote it in moods.yaml")
            seed = _nfc(raw)
            matches = by_nfc.get(seed, [])
            if not matches:
                raise ValueError(f"seed not in library: {seed!r}")
            if len(matches) > 1:
                raise ValueError(f"seed matches {len(matches)} library files: {seed!r}")
            if seed in seeds:
                raise ValueError(f"seed listed twice in one mood: {seed!r}")
            seeds.append(seed)
        moods.append(Mood(entry.get("name"), seeds, entry.get("description")))
    return moods


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-length embedding")
    return v / n


def _seed_vectors(mood: Mood, embs: dict[str, np.ndarray]) -> np.ndarray:
    if not mood.seeds:
        raise ValueError(f"mood {mood.name!r} has no seeds")
    for s in mood.seeds:
        if s not in embs:
            raise KeyError(f"seed has no embedding: {s!r}")
    return np.stack([_unit(embs[s]) for s in mood.seeds])


def threshold(mood: Mood, embs: dict[str, np.ndarray]) -> float:
    """Leave-one-out: each seed's cosine to its nearest other seed; the lowest of those.
    Needs at least 2 seeds."""
    vecs = _seed_vectors(mood, embs)
    if len(vecs) < 2:
        raise ValueError(f"mood {mood.name!r} has one seed; a threshold needs at least 2")
    sims = vecs @ vecs.T
    np.fill_diagonal(sims, -np.inf)
    return float(sims.max(axis=1).min())


def library_floor(embs: dict[str, np.ndarray]) -> float:
    """The lowest mood threshold allowed: the LIBRARY_PAIR_PERCENTILE of all library
    pair cosines, computed as the discover cohesion gate computes its threshold.
    `embs` holds the vectors mood membership uses (the `mood` field)."""
    return pair_percentile(_unit_rows(np.stack(list(embs.values()))), LIBRARY_PAIR_PERCENTILE)


@dataclass
class Selection:
    """A mood's members and how they were chosen. For a 1-seed mood the threshold
    fields and `passed` are None: it takes the SINGLE_SEED_SIZE nearest songs."""
    songs: list[tuple[str, float]]
    seed_threshold: float | None
    floor: float
    threshold: float | None
    passed: int | None

    def describe(self) -> str:
        if self.threshold is None:
            return f"1 seed, the {len(self.songs)} nearest songs"
        return (f"threshold {self.threshold:.3f} (seeds {self.seed_threshold:.3f}, "
                f"library floor {self.floor:.3f}), passed {self.passed}, kept {len(self.songs)} before overlap resolution")


def select(mood: Mood, embs: dict[str, np.ndarray], *, floor: float, cap: int = CAP) -> Selection:
    """Seeds plus library songs at or above max(threshold(), floor), scored by their
    highest cosine to any one seed (not to the seed centroid, so seeds that sound
    unlike each other each pull in their own neighbours), best first, at most cap.
    `floor` is library_floor() of the same `embs`."""
    vecs = _seed_vectors(mood, embs)
    if len(mood.seeds) > cap:
        raise ValueError(f"mood {mood.name!r} has {len(mood.seeds)} seeds, more than cap {cap}")
    seeds = set(mood.seeds)
    scored = [(name, float((vecs @ _unit(v)).max())) for name, v in embs.items()]
    if len(seeds) == 1:
        # A single seed gives no threshold: take the songs nearest to it, seed included.
        ranked = sorted(scored, key=lambda t: (-t[1], t[0]))
        return Selection(ranked[:min(SINGLE_SEED_SIZE, cap)], None, floor, None, None)
    seed_limit = threshold(mood, embs)
    limit = max(seed_limit, floor)
    chosen = [(n, s) for n, s in scored if n in seeds or s >= limit]
    chosen.sort(key=lambda t: (-t[1], t[0]))
    kept_seeds = [t for t in chosen if t[0] in seeds]
    others = [t for t in chosen if t[0] not in seeds][: cap - len(kept_seeds)]
    songs = sorted(kept_seeds + others, key=lambda t: (-t[1], t[0]))
    return Selection(songs, seed_limit, floor, limit, len(chosen))


def members(mood: Mood, embs: dict[str, np.ndarray], *, floor: float, cap: int = CAP
            ) -> list[tuple[str, float]]:
    """select(...).songs."""
    return select(mood, embs, floor=floor, cap=cap).songs


def resolve_overlaps(
    playlists: dict[str, list[tuple[str, float]]],
    *,
    seeds: dict[str, set[str]],
) -> tuple[dict[str, list[tuple[str, float]]], list[str]]:
    """Give every song in several playlists to the playlist where its score is
    highest. A seed stays in its own mood. Ties and seeds shared by two moods
    raise OverlapError."""
    for mood in playlists:
        if mood not in seeds:
            raise ValueError(f"no seeds entry for mood {mood!r}")
    holders: dict[str, dict[str, float]] = {}
    for mood, items in playlists.items():
        for song, score in items:
            holders.setdefault(song, {})[mood] = score
    winner: dict[str, str] = {}
    log: list[str] = []
    for song, by_mood in holders.items():
        if len(by_mood) == 1:
            continue
        owners = [m for m in by_mood if song in seeds[m]]
        if len(owners) > 1:
            raise OverlapError((owners[0], owners[1]), f"{song!r} is a seed of both")
        if owners:
            win = owners[0]
        else:
            ranked = sorted(by_mood.items(), key=lambda kv: -kv[1])
            if ranked[0][1] == ranked[1][1]:
                raise OverlapError((ranked[0][0], ranked[1][0]), f"{song!r} scores equally in both")
            win = ranked[0][0]
        winner[song] = win
        losers = [m for m in by_mood if m != win]
        log.append(f"{song}: {', '.join(losers)} -> {win}")
    resolved = {
        mood: [(s, sc) for s, sc in items if winner.get(s, mood) == mood]
        for mood, items in playlists.items()
    }
    # Every contested song went to one winner, so the playlists are disjoint.
    all_songs = [s for items in resolved.values() for s, _ in items]
    assert len(all_songs) == len(set(all_songs)), "resolved playlists overlap"
    return resolved, log
