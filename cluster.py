"""Generate M3U playlists from analyzed track metadata."""

import os
import re
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Set

from config import PLAYLISTS_DIR, MUSIC_DIR, MIN_PLAYLIST_SIZE, MAX_PLAYLIST_SIZE
from database import Track, get_all_tracks


def sanitize_filename(name: str) -> str:
    """Make a string safe for use as a filename."""
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    name = name.strip("._ ")
    return name or "unknown"


def make_m3u(tracks: List[Track], playlist_name: str) -> Path:
    """Write an M3U playlist file with relative paths."""
    PLAYLISTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLAYLISTS_DIR / f"{sanitize_filename(playlist_name)}.m3u"
    
    with open(path, "w", encoding="utf-8") as f:
        f.write("#EXTM3U\n")
        for t in tracks:
            # Compute path relative to MUSIC_DIR
            try:
                rel = Path(t.filepath).relative_to(MUSIC_DIR)
            except ValueError:
                rel = Path(t.filepath).name
            
            # EXTINF line with artist - title if available
            display = f"{t.parsed_artist or 'Unknown'} - {t.parsed_title or t.filename}"
            f.write(f"#EXTINF:-1,{display}\n")
            f.write(f"{rel}\n")
    
    return path


def cluster_by_language(tracks: List[Track]) -> Dict[str, List[Track]]:
    groups = defaultdict(list)
    for t in tracks:
        lang = (t.language or "Unknown").strip()
        if lang:
            groups[lang].append(t)
    return dict(groups)


def cluster_by_genre(tracks: List[Track]) -> Dict[str, List[Track]]:
    groups = defaultdict(list)
    for t in tracks:
        genre = (t.genre or "Unknown").strip()
        if genre:
            groups[genre].append(t)
    return dict(groups)


def cluster_by_era(tracks: List[Track]) -> Dict[str, List[Track]]:
    groups = defaultdict(list)
    for t in tracks:
        era = (t.era or "Unknown").strip()
        if era:
            groups[era].append(t)
    return dict(groups)


def cluster_by_mood(tracks: List[Track]) -> Dict[str, List[Track]]:
    groups = defaultdict(list)
    for t in tracks:
        mood = (t.mood or "Unknown").strip()
        if mood:
            groups[mood].append(t)
    return dict(groups)


def cluster_by_energy(tracks: List[Track]) -> Dict[str, List[Track]]:
    groups = defaultdict(list)
    for t in tracks:
        energy = (t.energy or "Unknown").strip()
        if energy:
            groups[energy].append(t)
    return dict(groups)


def cluster_by_decade(tracks: List[Track]) -> Dict[str, List[Track]]:
    groups = defaultdict(list)
    for t in tracks:
        if t.year:
            decade = f"{(t.year // 10) * 10}s"
            groups[decade].append(t)
        else:
            groups["Unknown"].append(t)
    return dict(groups)


def generate_all_playlists() -> List[Path]:
    tracks = [t for t in get_all_tracks() if t.analyzed_at and not t.error]
    print(f"Generating playlists from {len(tracks)} analyzed tracks...")
    
    created: List[Path] = []
    
    clusterers = {
        "Language": cluster_by_language,
        "Genre": cluster_by_genre,
        "Era": cluster_by_era,
        "Mood": cluster_by_mood,
        "Energy": cluster_by_energy,
        "Decade": cluster_by_decade,
    }
    
    for category, func in clusterers.items():
        groups = func(tracks)
        for key, group_tracks in sorted(groups.items()):
            if len(group_tracks) < MIN_PLAYLIST_SIZE:
                continue
            if len(group_tracks) > MAX_PLAYLIST_SIZE:
                # Optional: could split into sub-playlists
                pass
            name = f"{category} - {key}"
            path = make_m3u(group_tracks, name)
            created.append(path)
            print(f"  {name}: {len(group_tracks)} tracks -> {path.name}")
    
    return created


if __name__ == "__main__":
    paths = generate_all_playlists()
    print(f"\nCreated {len(paths)} playlists in {PLAYLISTS_DIR}")
