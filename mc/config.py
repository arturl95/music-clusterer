import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LIBRARY = Path.home() / "Library/CloudStorage/OneDrive-LusSolutionsOÜ/Desktop/Artur/MP3"
DATA_DIR = REPO / "data"
IGNORE_FILE = REPO / "ignore.txt"


def _dotenv() -> dict[str, str]:
    path = REPO / ".env"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path}: malformed line: {line!r}")
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def env(name: str) -> str:
    if name in os.environ:
        return os.environ[name]
    values = _dotenv()
    if name in values:
        return values[name]
    raise KeyError(f"Environment variable {name} is not set (checked os.environ and {REPO / '.env'})")


MOODS_FILE = REPO / "moods.yaml"
NAMES_FILE = DATA_DIR / "names.json"
PLAYLISTS_DIR = LIBRARY / "Playlists"
MATCHES_TSV = Path.home() / "Desktop/MP3-recovery/matches.tsv"
PHONE_PLAYLISTS_DIR = "/sdcard/Music/Playlists"
