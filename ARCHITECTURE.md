# Architecture

This document explains how Music Clusterer works under the hood.

## Overview

Music Clusterer is a three-stage pipeline:

```
Scan → Analyze → Cluster
```

Each stage is independent, idempotent, and resumable. All state is stored in a local SQLite database so the tool survives crashes, network outages, and CTRL+C.

## Stage 1: Scan

**File**: `scanner.py`

### Directory Walking

`os.scandir()` walks the configured `MUSIC_DIR`. Any file with a supported audio extension (`.mp3`, `.m4a`, `.flac`, `.wav`, `.ogg`, `.wma`) is considered a track.

### Filename Parsing

Filenames are the only input signal (no audio fingerprinting, no ID3 tags). A heuristic parser attempts to split each filename into `(artist, title)`:

1. **Strip extension**: `song.mp3` → `song`
2. **Remove track numbers**: `01. Artist - Title` → `Artist - Title`
3. **Clean suffixes**: Removes common bracketed/parenthetical noise:
   - `[Official Video]`, `[HD]`, `(Lyrics)`, `(Remix)`, `(Prod. ...)`, etc.
4. **Split on dash variants**: Tries ` - `, ` – `, ` — `, ` -`, `- `
5. **Reverse heuristic**: If the left side contains words like "remix", "bootleg", "mix", "edit", "cover", it swaps artist/title
6. **Fallback**: If no dash is found, the entire cleaned name becomes the title and artist is `None`

The parser is intentionally simple. It handles ~80% of common naming conventions. The remaining 20% (missing dashes, reversed order, garbage filenames) are passed to the LLM as raw filenames so it can infer context directly.

### Database Insertion

Each discovered track is inserted into SQLite with `ON CONFLICT(filepath) DO UPDATE`. Re-scanning the same directory is a no-op for existing tracks.

**Schema** (`database.py`):

```
tracks
  id INTEGER PRIMARY KEY
  filepath TEXT UNIQUE
  filename TEXT
  parsed_artist TEXT
  parsed_title TEXT
  genre TEXT
  subgenre TEXT
  language TEXT
  era TEXT
  year INTEGER
  mood TEXT
  mood_tags TEXT
  themes TEXT
  energy TEXT
  lyrics_excerpt TEXT
  embedding_vector TEXT
  analyzed_at TEXT
  error TEXT
```

## Stage 2: Analyze

**File**: `analyzer.py`

### Batch Retrieval

`get_unanalyzed_tracks(limit=BATCH_SIZE)` pulls tracks where `analyzed_at IS NULL AND error IS NULL`, ordered by database row ID (effectively filename order).

### LLM Prompt Design

The prompt is static and sent as the system instruction. The user prompt is a numbered list:

```
1. Artist: XXX | Title: YYY | Filename: ZZZ
2. Filename: ZZZ
...
```

The LLM is instructed to return **only** a JSON array with one object per track, containing:
- `genre`, `subgenre`, `language`, `era`, `year`
- `mood`, `mood_tags`, `themes`, `energy`
- `lyrics_excerpt`, `confidence`

### Provider Abstraction

Three providers are supported:

#### OpenAI
- Uses `chat.completions.create()` with `response_format={"type": "json_object"}`
- Model default: `gpt-4o-mini`

#### Anthropic
- Placeholder interface; not yet implemented

#### Google Vertex AI (recommended)
- Calls the Vertex AI REST API directly with `requests`
- Endpoint format: `.../projects/{PROJECT}/locations/{LOCATION}/publishers/google/models/{MODEL}:generateContent`
- Authentication: `x-goog-api-key` header
- **Google Search grounding**: Enabled via `"tools": [{"enterpriseWebSearch": {}}]` in the request payload
- Model default: `gemini-2.5-flash`

**Important**: Vertex AI does **not** support `responseMimeType: application/json` when the Search tool is enabled. The response comes back as plain text (often wrapped in markdown code blocks). A robust `extract_json_from_text()` function handles:
- Markdown fences (` ```json ... ``` `)
- Raw arrays/objects
- Trailing commas and single-quote fixes (last-resort normalization)

### Rate Limiting

`REQUESTS_PER_MINUTE` controls a simple `time.sleep(60.0 / RPM)` between batches. This is cooperative rate limiting, not a hard API cap.

### Error Handling

If a batch fails (network error, JSON parse failure, API error):
- Every track in the batch gets `error = str(exception)` and `analyzed_at = now()`
- The next loop iteration skips them
- `main.py retry` clears `error` and `analyzed_at` for all failed tracks and re-runs analysis

This design ensures a single bad apple (e.g., a garbled filename that breaks JSON parsing) doesn't stall the entire pipeline.

## Stage 3: Cluster

**File**: `cluster.py`

### Grouping

Tracks with `analyzed_at IS NOT NULL AND error IS NULL` are grouped by:
- **Language** → `Language - English.m3u`
- **Genre** → `Genre - Hip Hop.m3u`
- **Era** → `Era - 2010s.m3u`
- **Mood** → `Mood - Energetic.m3u`
- **Energy** → `Energy - high.m3u`
- **Decade** (computed from `year`) → `Decade - 2000s.m3u`

Groups smaller than `MIN_PLAYLIST_SIZE` (default 3) are skipped.

### M3U Format

Standard M3U with `#EXTINF` lines:

```m3u
#EXTM3U
#EXTINF:-1,Artist - Title
relative/path/to/file.mp3
```

Paths are computed relative to `MUSIC_DIR` using `Path.relative_to()`. This means if you move the `playlists/` folder next to your music folder, the playlists remain valid.

## Design Decisions

### Why SQLite instead of JSON-per-track?

- **Atomic updates**: A crash mid-batch doesn't corrupt anything
- **Easy querying**: `SELECT * FROM tracks WHERE language = 'Spanish'` is trivial
- **Resumable**: `get_unanalyzed_tracks()` gives exactly what still needs work

### Why filename-only instead of audio analysis?

- **Cost**: Zero compute cost vs. running audio feature extractors
- **Speed**: No need to read/decode audio files
- **Accuracy trade-off**: For well-known songs, LLMs + Google Search are remarkably accurate. For obscure tracks, the metadata is coarse but still useful for clustering.

### Why M3U instead of Spotify/Apple Music playlists?

M3U is the lowest common denominator. Every player supports it, and there are no API credentials or rate limits for playlist creation.

## Future Improvements

- **Audio-aware features**: Add Librosa/ESSENTIA analysis for tempo, key, spectral features, then cluster by acoustic similarity
- **Embeddings**: Generate text embeddings from `genre + mood + themes` and run k-means for "similar songs" playlists
- **ID3 fallback**: Read existing tags from files before falling back to LLM inference
- **Lyrics integration**: Genius API or lyrics scraping for richer theme/mood extraction
- **Deduplication**: Detect exact or near-duplicate files before analysis
