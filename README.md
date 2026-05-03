# Music Clusterer

Auto-analyze a music library by filename, extract metadata (genre, language, era, mood), and generate M3U playlists clustered by those categories.

## What It Does

1. **Scans** a directory of audio files
2. **Parses** filenames into artist/title (best-effort heuristic)
3. **Analyzes** tracks with an LLM (OpenAI, Anthropic, or Google Vertex AI with optional Google Search grounding)
4. **Clusters** tracks into playlists by language, genre, era, mood, energy, and decade
5. **Exports** everything as standard `.m3u` playlist files

## Features

- **Resumable**: SQLite database saves progress after every batch; safe to interrupt and restart
- **Google Search grounding**: Vertex AI integration can search the web for accurate metadata on obscure tracks
- **Batch processing**: Processes tracks in configurable batches to optimize API cost and latency
- **Universal output**: M3U playlists work with VLC, iTunes, Finder, and virtually any music player

## Quick Start

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

Copy `.env.example` to `.env` and fill in your API key:

```bash
cp .env.example .env
```

Example `.env` for Google Vertex AI (recommended):
```env
LLM_PROVIDER=vertex
VERTEX_API_KEY=your-key-here
VERTEX_PROJECT=your-gcp-project
VERTEX_LOCATION=global
VERTEX_MODEL=gemini-2.5-flash
VERTEX_ENABLE_SEARCH=true
BATCH_SIZE=10
RPM=15
```

Example `.env` for OpenAI:
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
BATCH_SIZE=10
RPM=30
```

Set your music directory:
```bash
export MUSIC_DIR="/path/to/your/music"
```

### 3. Run

```bash
# Full pipeline: scan → analyze → generate playlists
python main.py all

# Or run steps individually:
python main.py scan       # Scan directory and parse filenames
python main.py analyze    # Run LLM analysis on unanalyzed tracks
python main.py playlists  # Generate M3U playlists from analyzed tracks

# Check progress:
python main.py stats

# Retry failed tracks:
python main.py retry
```

Playlists are written to the `playlists/` directory.

## Project Structure

```
.
├── config.py           # Configuration (env vars, paths, tunables)
├── database.py         # SQLite schema and CRUD operations
├── scanner.py          # Directory scan + filename parser
├── analyzer.py         # LLM batch analysis (OpenAI / Anthropic / Vertex AI)
├── cluster.py          # M3U playlist generator
├── main.py             # CLI entry point
├── requirements.txt    # Python dependencies
└── .env.example        # Example environment configuration
```

## Supported Audio Formats

`.mp3`, `.m4a`, `.flac`, `.wav`, `.ogg`, `.wma`

## Cost Estimate

With **Google Vertex AI Gemini 2.5 Flash** + Google Search grounding:
- ~1,000 tracks ≈ **$2–5 USD** total
- Depends on batch size and how many search queries the model triggers

With **OpenAI gpt-4o-mini**:
- ~1,000 tracks ≈ **$3–8 USD** total

## Tech Stack

- Python 3.12+
- SQLite (resumable persistence)
- `requests` (Vertex AI REST API)
- `openai` SDK (optional)
- `tqdm` (progress indication)
- `mutagen` (optional future ID3 support)

## License

MIT
