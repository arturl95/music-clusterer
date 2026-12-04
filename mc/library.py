import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from mutagen import File as MutagenFile
from mutagen import MutagenError

AUDIO_EXTENSIONS = {".mp3", ".m4a", ".flac", ".wma", ".ogg", ".opus", ".wav", ".aac"}
SF_DATALESS = 0x40000000


@dataclass(frozen=True)
class Track:
    path: Path
    filename: str
    size: int
    mtime: float
    artist: str | None
    title: str | None


@dataclass
class ScanResult:
    tracks: list[Track]
    ignored: list[str]
    dataless: list[str]
    missing_tags: list[str]
    stale_ignore: list[str] = field(default_factory=list)  # ignore.txt entries with no file in the library


def is_dataless(path: Path) -> bool:
    return bool(os.stat(path).st_flags & SF_DATALESS)


def load_ignore(path: Path) -> set[str]:
    return {
        unicodedata.normalize("NFC", line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def _first(value) -> str | None:
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _read_tags(path: Path) -> tuple[str | None, str | None]:
    try:
        audio = MutagenFile(path, easy=True)
    except MutagenError:
        # Unreadable tags are reported as missing; whether the audio itself is
        # usable is decided (and reported as a failure) when it is decoded.
        return None, None
    if audio is None or audio.tags is None:
        return None, None
    return _first(audio.tags.get("artist")), _first(audio.tags.get("title"))


def scan(library: Path, ignore: set[str]) -> ScanResult:
    """Scan the top level of library. Dataless files are never opened."""
    result = ScanResult([], [], [], [])
    seen: set[str] = set()
    for path in sorted(library.iterdir()):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        name = unicodedata.normalize("NFC", path.name)
        seen.add(name)
        if name in ignore:
            result.ignored.append(name)
            continue
        if is_dataless(path):
            result.dataless.append(name)
            continue
        st = os.stat(path)
        artist, title = _read_tags(path)
        if artist is None or title is None:
            result.missing_tags.append(name)
        result.tracks.append(Track(path, name, st.st_size, st.st_mtime, artist, title))
    result.stale_ignore = sorted(ignore - seen)
    return result
