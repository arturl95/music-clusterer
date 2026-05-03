"""LLM-based track metadata enrichment.

Supports:
  - OpenAI (chat completions + json mode)
  - Anthropic (not yet implemented)
  - Google Vertex AI with Gemini + Enterprise Web Search grounding
"""

import os
import json
import re
import time
from datetime import datetime, timezone
from typing import List, Dict, Any

import requests

from config import (
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    VERTEX_API_KEY,
    VERTEX_PROJECT,
    VERTEX_LOCATION,
    VERTEX_MODEL,
    VERTEX_ENABLE_SEARCH,
    BATCH_SIZE,
    REQUESTS_PER_MINUTE,
)
from database import Track, insert_or_update_track


SYSTEM_PROMPT = """You are a music metadata analyst. Given song filenames (and parsed artist/title if available), infer metadata for each track.

Respond with ONLY a JSON array where each element corresponds to the input track in order. Each element must be an object with these fields:
- genre: primary genre (e.g. "Hip Hop", "Rock", "Pop", "Reggaeton", "Electronic", "Jazz", "Classical", "Country", "R&B", "Metal", "Folk", "Latin")
- subgenre: more specific style (e.g. "East Coast Hip Hop", "Psychedelic Rock", "Deep House", "Trap")
- language: primary language of vocals (ISO 639-1 code or full name, e.g. "English", "Spanish", "Russian", "Estonian", "German", "French", "Instrumental" if no vocals)
- era: decade or era (e.g. "1990s", "2000s", "2010s", "2020s", "Classic")
- year: estimated release year as integer, or null if unknown
- mood: overall mood (e.g. "Energetic", "Melancholic", "Chill", "Aggressive", "Romantic", "Nostalgic", "Party")
- mood_tags: comma-separated list of 3-5 descriptive tags (e.g. "upbeat, summer, danceable, carefree")
- themes: comma-separated list of 2-4 lyrical/themes (e.g. "love, heartbreak, nightlife" or "social commentary, struggle, ambition")
- energy: "low", "medium", or "high"
- lyrics_excerpt: one iconic line or chorus if you know the song, else null
- confidence: "high", "medium", or "low" based on how well-known the song is

Rules:
- If the filename is garbled/unreadable, do your best with any recognizable fragments.
- For instrumental/electronic tracks with no vocals, set language to "Instrumental".
- Be concise. No extra text outside the JSON array.
"""


def build_user_prompt(tracks: List[Track]) -> str:
    lines = []
    for i, t in enumerate(tracks):
        if t.parsed_artist and t.parsed_title:
            lines.append(f"{i+1}. Artist: {t.parsed_artist} | Title: {t.parsed_title} | Filename: {t.filename}")
        else:
            lines.append(f"{i+1}. Filename: {t.filename}")
    return "\n".join(lines)


def extract_json_from_text(text: str) -> Any:
    """Extract JSON array or object from markdown code blocks or raw text."""
    text = text.strip()
    # Try markdown code block
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        text = match.group(1).strip()
    # Try finding array directly
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try finding first [ ... ] array
    match = re.search(r"(\[.*\])", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    # Try finding first { ... } object
    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    # Try fixing common LLM issues: trailing commas, single quotes
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    cleaned = cleaned.replace("'", '"')
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    raise ValueError(f"Could not extract JSON from response: {text[:500]}")


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

def call_openai(tracks: List[Track]) -> List[Dict[str, Any]]:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    user_prompt = build_user_prompt(tracks)

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    content = response.choices[0].message.content
    parsed = extract_json_from_text(content)
    if isinstance(parsed, list):
        return parsed
    for key in ("tracks", "songs", "results", "metadata"):
        if key in parsed and isinstance(parsed[key], list):
            return parsed[key]
    if parsed and all(str(k).isdigit() for k in parsed.keys()):
        return [parsed[str(i)] for i in range(len(parsed))]
    raise ValueError(f"Unexpected response shape: {type(parsed)}")


# ---------------------------------------------------------------------------
# Anthropic (placeholder)
# ---------------------------------------------------------------------------

def call_anthropic(tracks: List[Track]) -> List[Dict[str, Any]]:
    raise NotImplementedError("Anthropic support not yet implemented. Set LLM_PROVIDER=openai or vertex.")


# ---------------------------------------------------------------------------
# Google Vertex AI (Gemini + optional Enterprise Web Search)
# ---------------------------------------------------------------------------

def _vertex_endpoint() -> str:
    if VERTEX_LOCATION == "global":
        return (
            f"https://aiplatform.googleapis.com/v1/projects/{VERTEX_PROJECT}"
            f"/locations/global/publishers/google/models/{VERTEX_MODEL}:generateContent"
        )
    return (
        f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/projects/{VERTEX_PROJECT}"
        f"/locations/{VERTEX_LOCATION}/publishers/google/models/{VERTEX_MODEL}:generateContent"
    )


def call_vertex(tracks: List[Track]) -> List[Dict[str, Any]]:
    if not VERTEX_API_KEY:
        raise RuntimeError("VERTEX_API_KEY not set.")

    user_prompt = build_user_prompt(tracks)
    full_prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}\n\nRespond with ONLY a JSON array. No markdown, no extra text."

    payload: Dict[str, Any] = {
        "contents": [
            {"role": "user", "parts": [{"text": full_prompt}]}
        ],
        "generationConfig": {
            "temperature": 0.2,
        },
    }

    if VERTEX_ENABLE_SEARCH:
        payload["tools"] = [{"enterpriseWebSearch": {}}]

    resp = requests.post(
        _vertex_endpoint(),
        headers={
            "x-goog-api-key": VERTEX_API_KEY,
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=180,
    )

    if not resp.ok:
        raise RuntimeError(f"Vertex AI error {resp.status_code}: {resp.text[:500]}")

    data = resp.json()
    if "error" in data:
        raise RuntimeError(f"Vertex AI error: {data['error']}")

    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("No candidates in Vertex AI response.")

    text = candidates[0]["content"]["parts"][0]["text"]
    parsed = extract_json_from_text(text)

    if isinstance(parsed, list):
        return parsed
    if parsed and all(str(k).isdigit() for k in parsed.keys()):
        return [parsed[str(i)] for i in range(len(parsed))]
    raise ValueError(f"Unexpected response shape: {type(parsed)}")


# ---------------------------------------------------------------------------
# Unified analysis
# ---------------------------------------------------------------------------

def analyze_tracks(tracks: List[Track]) -> None:
    """Analyze a batch of tracks with the configured LLM."""
    if not tracks:
        return

    if LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY not set.")
        results = call_openai(tracks)
    elif LLM_PROVIDER == "anthropic":
        if not ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY not set.")
        results = call_anthropic(tracks)
    elif LLM_PROVIDER == "vertex":
        if not VERTEX_API_KEY:
            raise RuntimeError("VERTEX_API_KEY not set.")
        results = call_vertex(tracks)
    else:
        raise RuntimeError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")

    if len(results) != len(tracks):
        raise ValueError(f"LLM returned {len(results)} results for {len(tracks)} tracks.")

    now = datetime.now(timezone.utc).isoformat()
    for track, meta in zip(tracks, results):
        track.genre = meta.get("genre") or meta.get("Genre")
        track.subgenre = meta.get("subgenre") or meta.get("Subgenre")
        track.language = meta.get("language") or meta.get("Language")
        track.era = meta.get("era") or meta.get("Era")
        track.year = meta.get("year") or meta.get("Year")
        if track.year is not None:
            try:
                track.year = int(track.year)
            except (ValueError, TypeError):
                track.year = None
        track.mood = meta.get("mood") or meta.get("Mood")
        track.mood_tags = meta.get("mood_tags") or meta.get("MoodTags") or meta.get("mood tags")
        track.themes = meta.get("themes") or meta.get("Themes")
        track.energy = meta.get("energy") or meta.get("Energy")
        track.lyrics_excerpt = meta.get("lyrics_excerpt") or meta.get("LyricsExcerpt") or meta.get("lyrics excerpt")
        track.analyzed_at = now
        track.error = None
        insert_or_update_track(track)


def run_analysis() -> None:
    """Main analysis loop: fetch unanalyzed tracks in batches."""
    from database import get_unanalyzed_tracks

    delay_between_batches = 60.0 / REQUESTS_PER_MINUTE

    while True:
        batch = get_unanalyzed_tracks(limit=BATCH_SIZE)
        if not batch:
            print("No more unanalyzed tracks.")
            break

        print(f"Analyzing batch of {len(batch)} tracks...")
        try:
            analyze_tracks(batch)
            print("  -> OK")
        except Exception as e:
            print(f"  -> ERROR: {e}")
            now = datetime.now(timezone.utc).isoformat()
            for t in batch:
                t.error = str(e)
                t.analyzed_at = now
                insert_or_update_track(t)

        time.sleep(delay_between_batches)


def retry_failed() -> None:
    """Clear errors and re-run analysis on previously failed tracks."""
    from database import get_all_tracks

    failed = [t for t in get_all_tracks() if t.error]
    if not failed:
        print("No failed tracks to retry.")
        return

    print(f"Retrying {len(failed)} failed tracks...")
    for t in failed:
        t.error = None
        t.analyzed_at = None
        insert_or_update_track(t)

    run_analysis()


if __name__ == "__main__":
    run_analysis()
