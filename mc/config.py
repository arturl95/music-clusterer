from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LIBRARY = Path.home() / "Desktop/MP3"
DATA_DIR = REPO / "data"
IGNORE_FILE = REPO / "ignore.txt"
EMBEDDINGS_DB = DATA_DIR / "embeddings.db"


MOODS_FILE = REPO / "moods.yaml"
NAMES_FILE = DATA_DIR / "names.json"
PLAYLISTS_DIR = LIBRARY / "Playlists"
MATCHES_TSV = Path.home() / "Desktop/MP3-recovery/matches.tsv"
PHONE_PLAYLISTS_DIR = "/sdcard/Music/Playlists"
