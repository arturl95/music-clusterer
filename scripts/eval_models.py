"""Choose the embedding model by seed leave-one-out.

Embeds the whole library once per candidate model into data/eval-<model>.db
(a resumable Store cache), then prints, per mood and model, the leave-one-out
rank of every seed, the pass rate and the CPU time.

Pass rule: at least 75% of the held-out seeds of the scored moods rank in the
top 20. Candidates for scoring are Aimless night drive and Serene; a candidate
is scored only if every pair of its seeds has a CLAP cosine at or above the
median CLAP cosine of all library song pairs. Seeds that sound less alike than
two random library songs cannot test whether a model finds sound-alikes.
Intimate (2 seeds) and the unnamed single-seed mood are reported, not scored.
The table also shows the hits under the original rule (both candidates scored).

    uv run python scripts/eval_models.py                     # all models, whole library
    uv run python scripts/eval_models.py --models effnet --limit 20   # timed sample
    uv run python scripts/eval_models.py --report-only       # table from the caches
"""

import argparse
import json
import math
import resource
import sqlite3
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from mc import config  # noqa: E402
from mc.audio import decode_windows  # noqa: E402
from mc.embed import EMBEDDERS, get_embedder  # noqa: E402
from mc.library import load_ignore, scan  # noqa: E402
from mc.moods import load_moods  # noqa: E402
from mc.similarity import loo_ranks  # noqa: E402
from mc.store import Embedding, Store  # noqa: E402

TOP = 20
PASS_SHARE = 0.75
SCORED_MOODS = ("Aimless night drive", "Serene")
COMBO = "effnet+clap"
RESULTS = config.DATA_DIR / "eval-results.json"


def db_path(model: str) -> Path:
    return config.DATA_DIR / f"eval-{model}.db"


def _cpu_now() -> float:
    own = time.process_time()
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own + kids.ru_utime + kids.ru_stime


class CpuLog:
    """CPU seconds per embedded song, kept next to the Store cache so totals survive restarts."""

    def __init__(self, db: Path, model: str):
        self.model = model
        self.conn = sqlite3.connect(db)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS eval_cpu (filename TEXT NOT NULL, model TEXT NOT NULL, "
            "cpu_seconds REAL NOT NULL, PRIMARY KEY (filename, model))")
        self.conn.commit()

    def put(self, filename: str, seconds: float) -> None:
        self.conn.execute("INSERT OR REPLACE INTO eval_cpu VALUES (?,?,?)", (filename, self.model, seconds))
        self.conn.commit()

    def totals(self, filenames: set[str]) -> tuple[float, int]:
        rows = self.conn.execute("SELECT filename, cpu_seconds FROM eval_cpu WHERE model=?",
                                 (self.model,)).fetchall()
        kept = [s for f, s in rows if f in filenames]
        return float(sum(kept)), len(kept)


def embed_library(model: str, tracks, limit: int | None, seeds: set[str]) -> list[tuple[str, str]]:
    """Embed every track missing from the cache, seeds first. Returns (filename, error) per failure."""
    store = Store(db_path(model))
    cpu = CpuLog(db_path(model), model)
    uncached = sorted((t for t in tracks if store.get(t, model) is None),
                      key=lambda t: t.filename not in seeds)
    todo = uncached if limit is None else uncached[:limit]
    print(f"[{model}] {len(tracks) - len(uncached)} cached, {len(todo)} to embed", flush=True)
    if not todo:
        store.close()
        return []
    t0 = _cpu_now()
    embedder = get_embedder(model)
    print(f"[{model}] model load {(_cpu_now() - t0):.1f} s CPU", flush=True)
    failures = []
    wall0 = time.time()
    for i, track in enumerate(todo, 1):
        c0 = _cpu_now()
        try:
            windows = decode_windows(track.path, embedder.sr)
            # decode_windows(n=3) centres window 2 at duration/2, exactly like decode_middle.
            emb = embedder.embed(windows, windows[1])
        except Exception as exc:  # reported by name below; the run exits non-zero
            failures.append((track.filename, f"{type(exc).__name__}: {exc}"))
            print(f"[{model}] FAILED {track.filename}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc(file=sys.stderr)
            continue
        store.put(track, model, emb)
        cpu.put(track.filename, _cpu_now() - c0)
        if i % 25 == 0 or i == len(todo):
            wall = time.time() - wall0
            eta = wall / i * (len(todo) - i)
            print(f"[{model}] {i}/{len(todo)}  wall {wall / 60:.1f} min  eta {eta / 60:.1f} min", flush=True)
    store.close()
    return failures


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def vectors(model: str, filenames: set[str]) -> dict[str, dict[str, np.ndarray]]:
    """field -> {filename: vector} for one model, restricted to current library files."""
    if model == COMBO:
        a, b = vectors("effnet", filenames), vectors("clap", filenames)
        common = set(a["mood"]) & set(b["mood"])
        return {field: {f: np.concatenate([_unit(a[field][f]), _unit(b[field][f])]) for f in common}
                for field in ("mood", "style")}
    store = Store(db_path(model))
    embs: dict[str, Embedding] = {f: e for f, e in store.all(model).items() if f in filenames}
    store.close()
    out = {"mood": {f: e.mood for f, e in embs.items()}, "style": {f: e.style for f, e in embs.items()}}
    if model == "effnet":
        out["tags"] = {f: np.asarray(e.descriptors["tag_probs"]) for f, e in embs.items()}
    return out


def seed_pair_gate(moods, names: set[str]) -> tuple[set[str], dict]:
    """Candidate moods whose seed pairs all reach the library-median CLAP cosine."""
    clap = vectors("clap", names)["mood"]
    if len(clap) != len(names):
        raise SystemExit(f"the seed-pair gate needs CLAP embeddings for all {len(names)} songs; "
                         f"{len(clap)} are cached")
    order = sorted(clap)
    x = np.stack([_unit(clap[f]) for f in order])
    sims = x @ x.T
    pairs = sims[np.triu_indices(len(order), 1)]
    median = float(np.median(pairs))
    idx = {f: i for i, f in enumerate(order)}
    passed, info = set(), {"library_median": median, "moods": {}}
    for mood in moods:
        if mood.name not in SCORED_MOODS:
            continue
        cos = [float(sims[idx[a], idx[b]]) for i, a in enumerate(mood.seeds) for b in mood.seeds[i + 1:]]
        pct = [float((pairs < c).mean() * 100) for c in cos]
        info["moods"][mood.name] = {"pair_cosines": cos, "percentiles": pct}
        print(f"seed pairs of {mood.name}: CLAP cosine "
              + ", ".join(f"{c:.3f} ({p:.1f}th pct)" for c, p in zip(cos, pct))
              + f"; library median {median:.3f}", flush=True)
        if min(cos) >= median:
            passed.add(mood.name)
    return passed, info


def evaluate(models: list[str], tracks, moods, gated: set[str]) -> list[dict]:
    names = {t.filename for t in tracks}
    rows = []
    for model in models:
        fields = vectors(model, names)
        missing = len(names) - len(fields["mood"])
        if missing:
            raise SystemExit(f"[{model}] {missing} of {len(names)} library songs have no embedding; "
                             "embed the whole library before reporting")
        if model == COMBO:
            cpu_total = sum(CpuLog(db_path(m), m).totals(names)[0] for m in ("effnet", "clap"))
            cpu_n = min(CpuLog(db_path(m), m).totals(names)[1] for m in ("effnet", "clap"))
        else:
            cpu_total, cpu_n = CpuLog(db_path(model), model).totals(names)
        for field, embs in fields.items():
            per_mood = []
            scored_ranks = []
            original_ranks = []
            for mood in moods:
                label = mood.name or "(unnamed)"
                if len(mood.seeds) < 2:
                    per_mood.append({"mood": label, "seeds": mood.seeds, "ranks": None, "scored": False})
                    continue
                ranks = loo_ranks(mood.seeds, embs)
                if mood.name in SCORED_MOODS:
                    original_ranks += ranks
                scored = mood.name in gated
                if scored:
                    scored_ranks += ranks
                per_mood.append({"mood": label, "seeds": mood.seeds, "ranks": ranks, "scored": scored})
            if not scored_ranks:
                raise SystemExit("no mood passes the seed-pair gate; nothing to score")
            hits = sum(r <= TOP for r in scored_ranks)
            original_hits = sum(r <= TOP for r in original_ranks)
            rows.append({
                "original_hits": original_hits, "original_held_out": len(original_ranks),
                "model": model, "field": field, "songs": len(embs), "moods": per_mood,
                "hits": hits, "held_out": len(scored_ranks),
                "pass_rate": hits / len(scored_ranks),
                "passes": hits >= math.ceil(PASS_SHARE * len(scored_ranks)),
                "cpu_seconds": cpu_total, "cpu_songs": cpu_n,
            })
    return rows


def print_table(rows: list[dict]) -> None:
    moods = [m["mood"] for m in rows[0]["moods"]]
    head = ["model", "field"] + moods + ["top-20 hits (original rule)", "top-20 hits", "pass",
                                         "CPU h", "CPU s/song"]
    print("\n| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        cells = [r["model"], r["field"]]
        for m in r["moods"]:
            ranks = "n/a (1 seed)" if m["ranks"] is None else ", ".join(map(str, m["ranks"]))
            cells.append(ranks if m["scored"] else f"{ranks} (not scored)")
        per_song = r["cpu_seconds"] / r["cpu_songs"] if r["cpu_songs"] else float("nan")
        orig = f"{r['original_hits']}/{r['original_held_out']}"
        cells += [orig, f"{r['hits']}/{r['held_out']} = {r['pass_rate']:.0%}", "PASS" if r["passes"] else "fail",
                  f"{r['cpu_seconds'] / 3600:.2f}", f"{per_song:.1f}"]
        print("| " + " | ".join(cells) + " |")
    print(f"\nPass rule: >= {PASS_SHARE:.0%} of held-out seeds of the scored moods rank in the top {TOP}; "
          f"a mood among {', '.join(SCORED_MOODS)} is scored only if all its seed pairs reach the "
          f"library-median CLAP cosine. CPU columns: songs embedded by this run's caches "
          f"(effnet+clap is the sum of both).")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(EMBEDDERS), help="comma-separated embedders")
    ap.add_argument("--limit", type=int, help="embed at most N uncached songs per model (timing sample)")
    ap.add_argument("--report-only", action="store_true", help="skip embedding, report from caches")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in EMBEDDERS:
            raise SystemExit(f"unknown model {m!r}; known: {sorted(EMBEDDERS)}")

    config.DATA_DIR.mkdir(exist_ok=True)
    result = scan(config.LIBRARY, load_ignore(config.IGNORE_FILE))
    print(f"library: {len(result.tracks)} songs, {len(result.ignored)} ignored, "
          f"{len(result.dataless)} dataless not on the ignore list", flush=True)
    for name in result.dataless:
        print(f"  dataless, not ignored: {name}", flush=True)
    moods = load_moods(config.MOODS_FILE, {t.filename for t in result.tracks})
    absent = set(SCORED_MOODS) - {m.name for m in moods}
    if absent:
        raise SystemExit(f"scored moods missing from {config.MOODS_FILE}: {sorted(absent)}")

    failures: dict[str, list[tuple[str, str]]] = {}
    if not args.report_only:
        for m in models:
            failures[m] = embed_library(m, result.tracks, args.limit,
                                        {s for mood in moods for s in mood.seeds})

    complete = []
    for m in models:
        store = Store(db_path(m))
        have = store.all(m)
        store.close()
        if not all(s in have for mood in moods for s in mood.seeds):
            raise SystemExit(f"[{m}] seeds are not all embedded; embed first (omit --report-only)")
        complete.append(m)
    if "effnet" in complete and "clap" in complete:
        complete.append(COMBO)
    rows = []
    if complete:
        if "clap" not in complete:
            raise SystemExit("the seed-pair gate needs a complete CLAP cache; include clap in --models")
        gated, gate_info = seed_pair_gate(moods, {t.filename for t in result.tracks})
        rows = evaluate(complete, result.tracks, moods, gated)
    if rows:
        print_table(rows)
        RESULTS.write_text(json.dumps({"seed_pair_gate": gate_info, "rows": rows}, indent=2,
                                      ensure_ascii=False), encoding="utf-8")
        print(f"results written to {RESULTS}")

    failed = [(m, f, e) for m, fs in failures.items() for f, e in fs]
    if failed:
        print(f"\n{len(failed)} songs failed to embed:")
        for m, f, e in failed:
            print(f"  [{m}] {f}: {e}")
    if result.dataless or failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
