import argparse
import subprocess
import sys

from mc import config, library
from mc import playlists as pl
from mc.discover import discover
from mc.moods import load_moods
from mc.review import render_review


def cmd_scan(args) -> int:
    ignore = library.load_ignore(config.IGNORE_FILE)
    result = library.scan(config.LIBRARY, ignore)
    print(
        f"tracks={len(result.tracks)} ignored={len(result.ignored)} "
        f"dataless={len(result.dataless)} missing_tags={len(result.missing_tags)}"
    )
    for name in result.missing_tags:
        print(f"missing tags: {name}")
    if result.dataless:
        print("dataless files not in ignore.txt:")
        for name in result.dataless:
            print(f"  {name}")
        return 1
    return 0


def _load_analysis():
    """Return (embs, descriptors, moods) from the analysed library."""
    raise NotImplementedError("needs mc analyze")


def cmd_discover(args) -> int:
    embs, descriptors, moods = _load_analysis()
    config.DATA_DIR.mkdir(exist_ok=True)
    cands = discover(embs, moods, config.DATA_DIR / "candidates.json", descriptors=descriptors)
    print(f"names.json needed for {len(cands)} candidates")
    return 0


def cmd_review(args) -> int:
    out = config.DATA_DIR / "review.html"
    render_review(config.DATA_DIR / "candidates.json", config.DATA_DIR / "names.json", out)
    subprocess.run(["open", str(out)], check=True)
    return 0


def cmd_build(args) -> int:
    embs, _descriptors, _moods = _load_analysis()
    moods = load_moods(config.MOODS_FILE, set(embs))
    playlists, log = pl.build_playlists(embs, moods, pl.load_names(config.NAMES_FILE))
    phone_map = pl.phone_paths(config.MATCHES_TSV)
    phone, missing_report = {}, []
    for name, files in playlists.items():
        text, missing = pl.write_phone(name, files, phone_map)
        phone[pl.safe_filename(name)] = text
        missing_report += [f"{name}: {m}" for m in missing]
    for line in log:
        print(f"reassigned: {line}")
    for line in missing_report:
        print(f"no phone path: {line}")
    for name, files in playlists.items():
        print(f"{name}: {len(files)} songs")
    pl.write_all_local(playlists, config.PLAYLISTS_DIR)
    pl.push(phone)
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mc")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scan", help="scan the library and report problems").set_defaults(func=cmd_scan)
    sub.add_parser("discover", help="propose mood and sound-alike candidates").set_defaults(func=cmd_discover)
    sub.add_parser("review", help="render and open the candidate review page").set_defaults(func=cmd_review)
    sub.add_parser("build", help="write playlists locally and push them to the phone").set_defaults(func=cmd_build)
    args = parser.parse_args(argv)
    sys.exit(args.func(args))
