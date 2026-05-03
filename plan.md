# Music Clusterer — Implementation Plan

## Goal
Analyze ~1,371 music files by filename, extract metadata (genre, language, era, mood, themes), and auto-generate M3U playlists clustered by those categories.

## Architecture (Implemented)

```
music-clusterer/
├── config.py           # Paths, API keys, tunables
├── database.py         # SQLite schema + CRUD (resumable)
├── scanner.py          # Directory scan + filename parser
├── analyzer.py         # LLM batch analysis (OpenAI/Anthropic)
├── cluster.py          # M3U playlist generator
├── main.py             # CLI entry point
├── data/
│   └── tracks.db       # SQLite database
├── playlists/          # Generated .m3u files
├── requirements.txt
└── .env.example
```

## Pipeline

1. **Scan** (`python main.py scan`)
   - Walk `~/Desktop/Artur/MP3`
   - Parse `Artist - Title` from filename heuristics
   - Insert into SQLite (idempotent — won't duplicate)

2. **Analyze** (`python main.py analyze`)
   - Pull unanalyzed tracks in batches of 10
   - Send to LLM (GPT-4o-mini by default) with structured JSON prompt
   - Extract: genre, subgenre, language, era, year, mood, mood_tags, themes, energy, lyrics_excerpt
   - Save after every batch (crash-safe)

3. **Playlists** (`python main.py playlists`)
   - Group analyzed tracks by: Language, Genre, Era, Mood, Energy, Decade
   - Generate `.m3u` files with `#EXTINF` entries
   - Skip groups smaller than 3 tracks

4. **All-in-one** (`python main.py all`)
   - Scan → Analyze → Playlists

## Status

| Component | Status |
|-----------|--------|
| Project structure | ✅ Done |
| Database (SQLite) | ✅ Done |
| Scanner + parser | ✅ Done |
| LLM analyzer | ✅ Done (needs API key) |
| Clustering + M3U | ✅ Done |
| CLI | ✅ Done |
| Full test run | ⏳ Blocked on API key |

## Next Steps

1. **Provide an OpenAI API key** (or Anthropic key) — export `OPENAI_API_KEY` or add to `.env`
2. **Run a test batch** (~10 tracks) to validate LLM output quality
3. **Tune the prompt** if genre/language detection is off
4. **Run full analysis** on all 1,371 tracks (~$3–8 with gpt-4o-mini)
5. **Review generated playlists** and adjust clustering rules

## Cost Estimate

- **gpt-4o-mini**: ~$0.002–0.003 per track → **$3–5 total** for 1,371 tracks
- **gpt-4o**: ~$0.01–0.02 per track → **$15–25 total**
- Default is `gpt-4o-mini` for cost efficiency; override with `OPENAI_MODEL=gpt-4o`

## Design Decisions Made

- **SQLite over JSON-per-track**: Atomic updates, easy querying, resumable after crashes.
- **Filename-only (no audio)**: Keeps cost low and complexity minimal. LLM accuracy is good for known songs.
- **M3U playlists**: Universal format; works with VLC, iTunes, Finder, etc.
- **Relative paths in M3U**: Playlists reference files relative to the music dir, so they work if moved together.
