#!/usr/bin/env python3
"""Music Clusterer CLI.

Usage:
    python main.py scan        # Scan music dir and parse filenames
    python main.py analyze     # Run LLM analysis on unanalyzed tracks
    python main.py playlists   # Generate M3U playlists from analyzed tracks
    python main.py all         # Run scan + analyze + playlists
    python main.py stats       # Show database stats
"""

import sys

from database import init_db, get_all_tracks
from scanner import scan_music_dir
from analyzer import run_analysis
from cluster import generate_all_playlists


def cmd_stats() -> None:
    tracks = get_all_tracks()
    total = len(tracks)
    analyzed = sum(1 for t in tracks if t.analyzed_at and not t.error)
    errors = sum(1 for t in tracks if t.error)
    unanalyzed = total - analyzed - errors
    
    print(f"Database stats:")
    print(f"  Total tracks:     {total}")
    print(f"  Analyzed:         {analyzed}")
    print(f"  Unanalyzed:       {unanalyzed}")
    print(f"  Errors:           {errors}")
    
    if analyzed > 0:
        from collections import Counter
        langs = Counter(t.language for t in tracks if t.language)
        genres = Counter(t.genre for t in tracks if t.genre)
        print(f"\nTop languages:")
        for lang, count in langs.most_common(5):
            print(f"  {lang}: {count}")
        print(f"\nTop genres:")
        for genre, count in genres.most_common(5):
            print(f"  {genre}: {count}")


def main() -> None:
    init_db()
    
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "scan":
        count = scan_music_dir()
        print(f"Added {count} new tracks to the database.")
    
    elif command == "analyze":
        run_analysis()
    
    elif command == "playlists":
        paths = generate_all_playlists()
        print(f"\nCreated {len(paths)} playlists.")
    
    elif command == "all":
        count = scan_music_dir()
        print(f"Added {count} new tracks.")
        run_analysis()
        paths = generate_all_playlists()
        print(f"\nCreated {len(paths)} playlists.")
    
    elif command == "retry":
        from analyzer import retry_failed
        retry_failed()

    elif command == "stats":
        cmd_stats()
    
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
