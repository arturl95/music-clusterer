import argparse
import sys

from mc import config, library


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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mc")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scan", help="scan the library and report problems").set_defaults(func=cmd_scan)
    args = parser.parse_args(argv)
    sys.exit(args.func(args))
