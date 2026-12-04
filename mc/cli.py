import argparse
import json
import subprocess
import sys
import unicodedata

from mc import config, library
from mc import playlists as pl
from mc.analyze import analyze, pipeline_stamp
from mc.discover import discover
from mc.embed import DEFAULT_MODEL, EMBEDDERS, descriptor_dict, get_embedder, phrase_fn_for
from mc.moods import load_moods
from mc.review import render_review
from mc.store import Store


def cmd_scan(args) -> int:
    ignore = library.load_ignore(config.IGNORE_FILE)
    result = library.scan(config.LIBRARY, ignore)
    print(
        f"tracks={len(result.tracks)} ignored={len(result.ignored)} "
        f"dataless={len(result.dataless)} missing_tags={len(result.missing_tags)}"
    )
    for name in result.missing_tags:
        print(f"missing tags: {name}")
    for name in result.stale_ignore:
        print(f"ignore.txt entry matches no library file: {name}")
    if result.dataless:
        print("dataless files not in ignore.txt:")
        for name in result.dataless:
            print(f"  {name}")
        return 1
    return 0


def cmd_analyze(args) -> int:
    ignore = library.load_ignore(config.IGNORE_FILE)
    config.DATA_DIR.mkdir(exist_ok=True)
    embedder = get_embedder(DEFAULT_MODEL)

    def progress(i: int, n: int, name: str) -> None:
        print(f"[{i}/{n}] {name}", flush=True)

    with Store(config.EMBEDDINGS_DB, pipeline_stamp(embedder)) as store:
        report = analyze(config.LIBRARY, store, embedder, ignore, progress)
    print(f"model={embedder.name} new={report.new} cached={report.cached} failed={len(report.failed)} "
          f"dataless={len(report.scan.dataless)} missing_tags={len(report.scan.missing_tags)}")
    for name in report.scan.missing_tags:
        print(f"missing tags: {name}")
    for name in report.scan.stale_ignore:
        print(f"ignore.txt entry matches no library file: {name}")
    for name, err in report.failed.items():
        print(f"failed: {name}: {err}")
    for name in report.scan.dataless:
        print(f"dataless, not in ignore.txt: {name}")
    return 1 if report.failed or report.scan.dataless else 0


def _load_embeddings():
    """Return ({filename: Embedding}, moods) for the current library.
    Every library song must have a current embedding; otherwise run `mc analyze`."""
    ignore = library.load_ignore(config.IGNORE_FILE)
    result = library.scan(config.LIBRARY, ignore)
    if result.dataless:
        raise RuntimeError(f"{len(result.dataless)} dataless files are not in ignore.txt, e.g. {result.dataless[0]!r}")
    embs = {}
    with Store(config.EMBEDDINGS_DB, pipeline_stamp(EMBEDDERS[DEFAULT_MODEL])) as store:
        for track in result.tracks:
            emb = store.get(track, DEFAULT_MODEL)
            if emb is None:
                raise RuntimeError(f"no current {DEFAULT_MODEL!r} embedding for {track.filename!r}; run `mc analyze`")
            embs[track.filename] = emb
    bad = [f for f in embs if f != unicodedata.normalize("NFC", f)]
    if bad:
        raise ValueError(f"embedding keys must be NFC: {bad[0]!r}")
    return embs, load_moods(config.MOODS_FILE, set(embs))


def _load_analysis(embedder=None):
    """Return (embs, descriptors, moods) from the analysed library."""
    embedder = embedder or get_embedder(DEFAULT_MODEL)
    embs, moods = _load_embeddings()
    descriptors = {f: descriptor_dict(e, embedder) for f, e in embs.items()}
    return embs, descriptors, moods


def cmd_discover(args) -> int:
    embedder = get_embedder(DEFAULT_MODEL)
    embs, descriptors, moods = _load_analysis(embedder)
    phrase_fn = phrase_fn_for(embedder, {f: e.mood for f, e in embs.items()})
    config.DATA_DIR.mkdir(exist_ok=True)
    cands = discover(embs, moods, config.DATA_DIR / "candidates.json",
                     descriptors=descriptors, phrase_fn=phrase_fn)
    print(f"names.json needed for {len(cands)} candidates")
    return 0


def cmd_review(args) -> int:
    embs, moods = _load_embeddings()
    lists, _, selections = pl.mood_playlists(embs, moods)
    seeded = [(name, lists[name], selections[name].describe()) for name in lists]
    out = config.DATA_DIR / "review.html"
    render_review(config.DATA_DIR / "candidates.json", config.NAMES_FILE, out, seeded=seeded)
    subprocess.run(["open", str(out)], check=True)
    return 0


def cmd_build(args) -> int:
    embs, moods = _load_embeddings()
    playlists, log, selections = pl.build_playlists(
        embs, moods, pl.load_names(config.NAMES_FILE),
        json.loads((config.DATA_DIR / "candidates.json").read_text(encoding="utf-8")))
    for name, sel in selections.items():
        print(f"mood {name}: {sel.describe()}")
    phone_map = pl.phone_paths(config.MATCHES_TSV)
    phone, missing_report = {}, []
    for name, files in playlists.items():
        text, missing = pl.write_phone(name, files, phone_map)
        phone[pl.safe_filename(name)] = text
        missing_report += [f"{name}: {m}" for m in missing]
    for line in log:
        print(f"note: {line}")
    for line in missing_report:
        print(f"no phone path: {line}")
    for name, files in playlists.items():
        print(f"{name}: {len(files)} songs")
    pl.write_all_local(playlists, config.PLAYLISTS_DIR)
    if args.no_push:
        print("phone push skipped (--no-push)")
        return 0
    pl.push(phone)
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mc")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scan", help="scan the library and report problems").set_defaults(func=cmd_scan)
    sub.add_parser("analyze", help="embed every library song (incremental)").set_defaults(func=cmd_analyze)
    sub.add_parser("discover", help="propose mood and sound-alike candidates").set_defaults(func=cmd_discover)
    sub.add_parser("review", help="render and open the candidate review page").set_defaults(func=cmd_review)
    build = sub.add_parser("build", help="write playlists locally and push them to the phone")
    build.add_argument("--no-push", action="store_true", help="write the local playlists only; skip the adb push")
    build.set_defaults(func=cmd_build)
    args = parser.parse_args(argv)
    sys.exit(args.func(args))
