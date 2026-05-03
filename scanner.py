"""Scan music directory and parse filenames."""

import os
import re
from pathlib import Path
from typing import Optional, Tuple

from config import MUSIC_DIR, AUDIO_EXTENSIONS
from database import Track, insert_or_update_track, track_exists


def clean_brackets(name: str) -> str:
    """Remove common bracketed suffixes like [Official Video], (HD), etc."""
    # Remove content in [] and () at the end, but be careful with nested brackets
    # First pass: remove known junk patterns
    patterns = [
        r"\s*\[Official.*?\]",
        r"\s*\[OFFICIAL.*?\]",
        r"\s*\[Music Video\]",
        r"\s*\[HD\]",
        r"\s*\[HQ\]",
        r"\s*\[Lyric.*?\]",
        r"\s*\[Audio\]",
        r"\s*\[Prod.*?\]",
        r"\s*\(Official.*?\)",
        r"\s*\(OFFICIAL.*?\)",
        r"\s*\(Music Video\)",
        r"\s*\(HD\)",
        r"\s*\(HQ\)",
        r"\s*\(Lyric.*?\)",
        r"\s*\(Audio\)",
        r"\s*\(Prod.*?\)",
        r"\s*\(Out Now\)",
        r"\s*\(Slowed \+ Reverb\)",
        r"\s*\(Slowed\)",
        r"\s*\(Reverb\)",
        r"\s*\(Original Mix\)",
        r"\s*\(Remix\)",
        r"\s*\(Bootleg\)",
        r"\s*\(Feat\..*?\)",
        r"\s*\(feat\..*?\)",
        r"\s*\(Ft\..*?\)",
        r"\s*\(ft\..*?\)",
        r"\s*\(\d{4}\)",  # year in parens
    ]
    for pat in patterns:
        name = re.sub(pat, "", name, flags=re.IGNORECASE)
    return name.strip()


def remove_track_prefix(name: str) -> str:
    """Remove leading track numbers like '01.', '1.', '01 - ' etc."""
    name = re.sub(r"^\d+\s*[.\-]\s*", "", name)
    return name.strip()


def parse_filename(filename: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Parse a filename into (artist, title).
    Returns (None, None) if unparseable.
    """
    # Strip extension
    name = Path(filename).stem
    
    # Remove track prefix
    name = remove_track_prefix(name)
    
    # Remove common suffixes in brackets/parentheses
    name = clean_brackets(name)
    
    # Try to split on various dash patterns
    artist = None
    title = None
    for dash in (" - ", " – ", " — ", "-\t", "\t- ", " -", "- "):
        if dash in name:
            parts = name.split(dash, 1)
            artist = parts[0].strip()
            title = parts[1].strip()
            break
    
    if artist and title:
        # Clean up artist/title brackets that split missed
        artist = clean_brackets(artist)
        title = clean_brackets(title)
        
        # Some filenames are "Title - Artist" (less common)
        # Heuristic: if the left side looks like a title (contains parentheses
        # with remix/bootleg/mix) and right side looks like artist (simple name)
        title_indicators = ["remix", "bootleg", "mix", "edit", "cover", "version", "original"]
        left_lower = artist.lower()
        right_lower = title.lower()
        left_has_title_marker = any(ind in left_lower for ind in title_indicators)
        right_has_title_marker = any(ind in right_lower for ind in title_indicators)
        
        # Simple heuristic: if left has title marker and right doesn't, maybe reversed
        if left_has_title_marker and not right_has_title_marker:
            artist, title = title, artist
        
        return artist, title
    
    # No dash found: maybe just a title
    return None, name.strip()


def scan_music_dir() -> int:
    """Scan MUSIC_DIR, parse filenames, insert into DB. Returns count of new tracks."""
    new_count = 0
    
    for entry in os.scandir(MUSIC_DIR):
        if not entry.is_file():
            continue
        ext = Path(entry.name).suffix.lower()
        if ext not in AUDIO_EXTENSIONS:
            continue
        
        filepath = entry.path
        if track_exists(filepath):
            continue
        
        artist, title = parse_filename(entry.name)
        track = Track(
            id=None,
            filepath=filepath,
            filename=entry.name,
            parsed_artist=artist,
            parsed_title=title,
            genre=None,
            subgenre=None,
            language=None,
            era=None,
            year=None,
            mood=None,
            mood_tags=None,
            themes=None,
            energy=None,
            lyrics_excerpt=None,
            embedding_vector=None,
            analyzed_at=None,
            error=None,
        )
        insert_or_update_track(track)
        new_count += 1
    
    return new_count


if __name__ == "__main__":
    print(f"Scanning {MUSIC_DIR} ...")
    count = scan_music_dir()
    print(f"Added {count} new tracks.")
