"""SQLite database layer for track metadata."""

import sqlite3
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List

from config import DB_PATH


@dataclass
class Track:
    id: Optional[int]
    filepath: str          # Absolute path to file
    filename: str          # Just the basename
    parsed_artist: Optional[str]
    parsed_title: Optional[str]
    genre: Optional[str]
    subgenre: Optional[str]
    language: Optional[str]
    era: Optional[str]     # e.g. "1990s", "2010s"
    year: Optional[int]
    mood: Optional[str]
    mood_tags: Optional[str]  # Comma-separated tags
    themes: Optional[str]
    energy: Optional[str]  # low/medium/high
    lyrics_excerpt: Optional[str]
    embedding_vector: Optional[str]  # JSON array
    analyzed_at: Optional[str]
    error: Optional[str]


SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filepath TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    parsed_artist TEXT,
    parsed_title TEXT,
    genre TEXT,
    subgenre TEXT,
    language TEXT,
    era TEXT,
    year INTEGER,
    mood TEXT,
    mood_tags TEXT,
    themes TEXT,
    energy TEXT,
    lyrics_excerpt TEXT,
    embedding_vector TEXT,
    analyzed_at TEXT,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_tracks_filepath ON tracks(filepath);
CREATE INDEX IF NOT EXISTS idx_tracks_language ON tracks(language);
CREATE INDEX IF NOT EXISTS idx_tracks_genre ON tracks(genre);
CREATE INDEX IF NOT EXISTS idx_tracks_era ON tracks(era);
CREATE INDEX IF NOT EXISTS idx_tracks_mood ON tracks(mood);
"""


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def row_to_track(row: sqlite3.Row) -> Track:
    return Track(
        id=row["id"],
        filepath=row["filepath"],
        filename=row["filename"],
        parsed_artist=row["parsed_artist"],
        parsed_title=row["parsed_title"],
        genre=row["genre"],
        subgenre=row["subgenre"],
        language=row["language"],
        era=row["era"],
        year=row["year"],
        mood=row["mood"],
        mood_tags=row["mood_tags"],
        themes=row["themes"],
        energy=row["energy"],
        lyrics_excerpt=row["lyrics_excerpt"],
        embedding_vector=row["embedding_vector"],
        analyzed_at=row["analyzed_at"],
        error=row["error"],
    )


def insert_or_update_track(track: Track) -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO tracks (
            filepath, filename, parsed_artist, parsed_title,
            genre, subgenre, language, era, year, mood, mood_tags,
            themes, energy, lyrics_excerpt, embedding_vector,
            analyzed_at, error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(filepath) DO UPDATE SET
            filename=excluded.filename,
            parsed_artist=excluded.parsed_artist,
            parsed_title=excluded.parsed_title,
            genre=excluded.genre,
            subgenre=excluded.subgenre,
            language=excluded.language,
            era=excluded.era,
            year=excluded.year,
            mood=excluded.mood,
            mood_tags=excluded.mood_tags,
            themes=excluded.themes,
            energy=excluded.energy,
            lyrics_excerpt=excluded.lyrics_excerpt,
            embedding_vector=excluded.embedding_vector,
            analyzed_at=excluded.analyzed_at,
            error=excluded.error
        """,
        (
            track.filepath, track.filename, track.parsed_artist, track.parsed_title,
            track.genre, track.subgenre, track.language, track.era, track.year,
            track.mood, track.mood_tags, track.themes, track.energy,
            track.lyrics_excerpt, track.embedding_vector, track.analyzed_at,
            track.error,
        ),
    )
    conn.commit()
    conn.close()


def get_unanalyzed_tracks(limit: Optional[int] = None) -> List[Track]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    sql = "SELECT * FROM tracks WHERE analyzed_at IS NULL AND error IS NULL"
    params = ()
    if limit:
        sql += " LIMIT ?"
        params = (limit,)
    cursor.execute(sql, params)
    rows = cursor.fetchall()
    conn.close()
    return [row_to_track(r) for r in rows]


def get_all_tracks() -> List[Track]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM tracks")
    rows = cursor.fetchall()
    conn.close()
    return [row_to_track(r) for r in rows]


def get_tracks_by_field(field: str, value: str) -> List[Track]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(f"SELECT * FROM tracks WHERE {field} = ?", (value,))
    rows = cursor.fetchall()
    conn.close()
    return [row_to_track(r) for r in rows]


def track_exists(filepath: str) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM tracks WHERE filepath = ?", (filepath,))
    result = cursor.fetchone()
    conn.close()
    return result is not None
