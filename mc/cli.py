import argparse
import subprocess
import sys

from mc import config, library
from mc.discover import discover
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mc")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scan", help="scan the library and report problems").set_defaults(func=cmd_scan)
    sub.add_parser("discover", help="propose mood and sound-alike candidates").set_defaults(func=cmd_discover)
    sub.add_parser("review", help="render and open the candidate review page").set_defaults(func=cmd_review)
    args = parser.parse_args(argv)
    sys.exit(args.func(args))
