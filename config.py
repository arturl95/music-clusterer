"""Configuration for music-clusterer."""

import os
from pathlib import Path

# Load .env file if present
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    with open(_env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key not in os.environ:
                os.environ[key] = val

# Base paths
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
PLAYLISTS_DIR = PROJECT_ROOT / "playlists"
MUSIC_DIR = Path(os.getenv("MUSIC_DIR", str(PROJECT_ROOT.parent / "Music")))

# Database
DB_PATH = DATA_DIR / "tracks.db"

# LLM Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "vertex")  # "openai", "anthropic", or "vertex"

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Anthropic
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")

# Google Vertex AI
VERTEX_API_KEY = os.getenv("VERTEX_API_KEY", "")
VERTEX_PROJECT = os.getenv("VERTEX_PROJECT", "project-859e214f-0adb-46ad-ad9")
VERTEX_LOCATION = os.getenv("VERTEX_LOCATION", "global")
VERTEX_MODEL = os.getenv("VERTEX_MODEL", "gemini-2.5-flash")
VERTEX_ENABLE_SEARCH = os.getenv("VERTEX_ENABLE_SEARCH", "true").lower() in ("true", "1", "yes")

# Analysis settings
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "10"))  # Tracks per LLM call
REQUESTS_PER_MINUTE = int(os.getenv("RPM", "30"))  # Rate limit

# Clustering
MIN_PLAYLIST_SIZE = int(os.getenv("MIN_PLAYLIST_SIZE", "3"))
MAX_PLAYLIST_SIZE = int(os.getenv("MAX_PLAYLIST_SIZE", "500"))

# Supported extensions
AUDIO_EXTENSIONS = {".mp3", ".m4a", ".flac", ".wav", ".ogg", ".wma"}
