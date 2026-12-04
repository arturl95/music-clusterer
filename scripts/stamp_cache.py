"""Stamp an existing embedding cache with the current pipeline, after proving it.

Re-embeds N random library songs from scratch and compares every field with the
cached row (cosine >= 0.9999 for style, mood and middle; identical tempo and key).
Stamps only if all N match; otherwise exits 1 and leaves the cache unstamped.

    uv run python scripts/stamp_cache.py [--n 20] [--seed 1]
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mc import config  # noqa: E402
from mc.analyze import N_WINDOWS, WINDOW_SECONDS, pipeline_stamp  # noqa: E402
from mc.audio import decode_windows  # noqa: E402
from mc.embed import DEFAULT_MODEL, get_embedder  # noqa: E402
from mc.library import load_ignore, scan  # noqa: E402
from mc.store import Store  # noqa: E402

MIN_COSINE = 0.9999


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    print(f"random seed {args.seed}, {args.n} songs")
    tracks = scan(config.LIBRARY, load_ignore(config.IGNORE_FILE)).tracks
    pick = random.Random(args.seed).sample(tracks, args.n)
    embedder = get_embedder(DEFAULT_MODEL)
    bad = 0
    with Store(config.EMBEDDINGS_DB) as store:
        for t in pick:
            old = store.get(t, DEFAULT_MODEL)
            if old is None:
                raise SystemExit(f"{t.filename}: not in the cache")
            w = decode_windows(t.path, embedder.sr, N_WINDOWS, WINDOW_SECONDS)
            new = embedder.embed(w, w[1])
            cos = [cosine(getattr(new, f), getattr(old, f)) for f in ("style", "mood", "middle")]
            same = (new.descriptors["tempo"] == old.descriptors["tempo"]
                    and new.descriptors["key"] == old.descriptors["key"]
                    and new.descriptors["mode"] == old.descriptors["mode"])
            ok = min(cos) >= MIN_COSINE and same
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} cos={min(cos):.7f} tempo={old.descriptors['tempo']:.3f} "
                  f"key={old.descriptors['key']} {t.filename}", flush=True)
        if bad:
            print(f"{bad} of {args.n} songs differ; cache NOT stamped")
            return 1
        stamp = pipeline_stamp(embedder)
        store.set_stamp(stamp)
        print(f"all {args.n} match; stamped: {stamp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
