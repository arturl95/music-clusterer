# Music clusterer v2 — playlists from how songs sound

## Deferred — must be done before this is usable

- **Library restore must finish first.** The MP3 library is being restored from a phone copy. Analysis runs only after the restore is verified (≈1,363 real audio files; 25 songs are lost and stay as dataless OneDrive placeholders).
- **Last.fm API key** (free, `LASTFM_API_KEY`). Without it, there are no recommendations. It has to be created on a Last.fm account.
- **Phone playback check.** Confirm the phone's music player opens the generated playlists (format, relative paths, Unicode filenames) before calling the phone output done.
- **Old project leftovers.** `MP3/Playlists/music-clusterer` (v1) is now only dead OneDrive placeholders. Remove it once v2 lives in its new location.

## Intent

Version 1 asked an LLM to guess genre, mood and era from each **filename**, then made one playlist per label value across six dimensions. The result was 108 playlists. They were often near-duplicates (Era vs Decade, Mood "Energetic" vs Energy "high"), and the labels were unreliable for obscure tracks, YouTube rips and non-English music.

Version 2 groups songs by **what they sound like**, based on the audio itself. It makes two kinds of playlists:

1. **Sound-alike playlists**: tight groups of songs that sound similar. They are found automatically.
2. **Mood playlists**: higher-level atmospheres or scenes, not activities or basic feelings. Examples of the intended level:
   - *Intimate*: seeds are "Balmain Jeans" and Caje Nicome ("Sascha Braemer" was also named; the builder confirms the exact tracks from the library).
   - *Aimless night drive*: Bob Bradley "Another Change", Vanic x Tove Styrke "Borderline", Vanic x Machineheart "Circles".
   - *Serene*: Vangelis "La petite fille de la mer", Ian Storm & Ron van den Beuken "Clocks".
   - "Bambola" was named as having its own distinct vibe (not yet assigned to a mood).

   Labels like "Gym", "Happy", "Sad" or "Workout" are **not** wanted.

For every playlist, the tool also suggests **new songs not in the library** that fit it.

## Goals

- Similarity comes from audio analysis, not from names or LLM guesses.
- Few playlists, each clearly distinct. Small playlists (around 5 songs) are fine.
- The tool proposes new mood candidates by itself. They are named like scenes ("4 a.m., city still awake"), shown with example songs, and become playlists only once approved.
- Moods are defined by seed songs, so adding a mood later means a name plus 2–5 seed songs.
- Recommendations are checked against the audio of the playlist, not just "fans also play".
- Re-runs are incremental: only new or changed audio files get analysed.

## Non-goals

- No genre, era, language or decade playlists.
- No streaming-service integration (Spotify or similar).
- No automatic downloading of recommended songs. Downloading is a separate, manual request.
- No GUI app. A CLI plus a generated local HTML review page is enough.

## Anti-goals (a failure even if it runs)

- Two mood playlists with more than 50% overlap (Jaccard on track sets). Sound-alike playlists overlap 0% with each other.
- Mood names at the activity or basic-emotion level.
- Any playlist membership decided from filename or LLM knowledge instead of audio.
- Recommendations that don't pass the audio-fit check.
- Silent skipping. Every file the tool cannot analyse (dataless placeholder, decode error, missing tags) appears in a printed report and makes the run exit non-zero unless it is on an explicit ignore list.
- Sending library audio to any cloud service. Audio analysis runs locally. Only song names plus computed descriptors go into the naming step, and only 30-second public previews of *candidate recommendations* are downloaded.

## Constraints

- Machine: macOS, `uname -m` = x86_64 (it may be Intel or Rosetta; check). Assume no GPU acceleration. The full-library analysis should finish in a few hours at most on CPU, and incremental runs should take minutes.
- Library: one flat folder `~/Music/MP3` of about 1,400 files: mostly mp3, plus a few wma, flac and m4a.
  - Names follow `Artist - Title.ext`, and some contain Cyrillic or CJK characters.
  - Some are YouTube rips with talking or silent intros.
  - The folder holds real local files outside OneDrive. Inside the OneDrive mount the File Provider evicted files to dataless placeholders while they were being analysed, so the library was moved out of it. The 25 lost songs are not in the folder.
- Phone: Galaxy S23 Ultra. The same files live in `/sdcard/Music` (1,328) and `/sdcard/Download/Music` (18), with identical filenames, and adb access works.
- Code lives in `~/Desktop/projektid/music-clusterer` (GitHub `arturl95/music-clusterer`, outside OneDrive). v2 replaces v1's code. v1 stays in git history.
- Python. No fallbacks: errors fail loudly.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Local audio embeddings for every song. Sound-alike playlists come from clustering the embeddings. Mood playlists come from seed songs (nearest neighbours) plus auto-discovered candidates that a person approves. Recommendations come from Last.fm similar tracks, filtered by embedding the Deezer 30 s preview. | It only works from what can be heard, and it can't name a mood by itself, so naming needs a language model plus human approval. |
| B | Collaborative data (Last.fm / ListenBrainz co-listening) instead of audio | Thin or empty for obscure tracks, cumbia and YouTube rips. It groups by audience, not by sound, so "intimate" doesn't work. |
| C | An audio-capable LLM (Gemini) listens to each song and writes descriptors, which are then grouped | This is back to grouping by words: inconsistent labels bring the duplicates back. It also has a cost per run. |

A was chosen because it is the only approach that groups by actual sound. B is used only as a candidate source for recommendations, and those candidates are audio-checked.

## Design

### 1. Analyse (local, incremental)
- Scan the library folder.
  - Skip and **report** dataless placeholders (`stat` flags; never read their content).
  - Decode everything else with ffmpeg.
- Read artist and title from the tags with mutagen. Files whose tags lack artist or title are listed in the report. They are still analysed for sound, but excluded from Last.fm lookups until fixed.
- Take several windows per song (for example 3 × 30 s around 25%, 50% and 75% of the duration) so intros and outros don't dominate.
- Compute per song:
  - a **style/sound embedding**,
  - a **mood/atmosphere representation**,
  - basic descriptors: tempo, key/mode, loudness/energy and mood/theme tag probabilities.
- Cache the results in SQLite, keyed by path + size + mtime.

### 2. Sound-alike playlists
- Cluster the style embeddings with a density-based method, so loose songs stay unassigned instead of being forced into a group.
- Minimum size 5. Each song is in at most one sound-alike playlist.
- Name each one from its descriptors and members (short and concrete, via the naming step below), and show it in review before writing it.

### 3. Mood playlists
- **Seeded moods** (`moods.yaml`: name, description, 2–5 seed songs). Members are the library songs whose similarity to the seed set is at least a threshold calibrated from the seeds themselves (for example, the lowest leave-one-out seed similarity), with a cap of about 40.
- **Discovered moods.**
  - Cluster on the mood representation.
  - Score each candidate group for coherence, and drop the weak ones.
  - Drop any candidate that overlaps an existing or approved mood by more than 50%.
  - **Naming step, without an API key or paid API calls:** `discover` writes `candidates.json` for each surviving group, holding only the member song names, the aggregate descriptors and the top-matching atmosphere phrases. The names are written by Claude Code on the existing subscription, in the working session, into `names.json`: a scene-level name plus one line, never an activity or basic-emotion label. Then `review` renders the HTML page from `candidates.json` and `names.json`. If `names.json` is missing for any candidate, `review` fails.
- **Review.** A generated local HTML page shows each candidate with 5 example songs and its descriptors. Approved ones go into `moods.yaml` as seeded moods, with their seeds. Nothing becomes a playlist without being in `moods.yaml`.
- Overlap between mood playlists and sound-alike playlists is allowed.

### 4. Recommendations (per playlist)
1. Ask Last.fm `track.getSimilar` for each member song and aggregate the candidates by how many members point to them.
2. Drop candidates already in the library (normalised artist + title).
3. For the top candidates, fetch the Deezer 30 s preview (public search API) and embed it the same way.
4. Keep a candidate only if its fit to the playlist passes the same threshold the playlist's own members pass.
5. Output 10–15 per playlist in the review page and in `recommendations.md`, with artist, title, fit score and preview link.
6. Report candidates that have no preview as "unchecked" in a separate list. They are never mixed into the checked list.

### 5. Output
- Write `.m3u8` (UTF-8) into `MP3/Playlists/`, with paths relative to that folder (`../Artist - Title.mp3`).
- Write phone copies with paths that are valid on the phone, using the exact phone path per file from the restore's matches list, and push them with adb.
- Every run fully regenerates the playlists the tool owns, and never touches other files in `Playlists/`.

### 6. Commands
- `analyze`: incremental embedding.
- `discover`: candidate moods → `candidates.json` (names are then written into `names.json`, see the naming step).
- `review`: renders the HTML review page from `candidates.json` + `names.json`.
- `build`: sound-alike and mood playlists, written locally and to the phone.
- `recommend`: recommendations and the review page.

## Validation (how we know it works)

- **Seed leave-one-out.** For each seeded mood, hide one seed and check that it ranks in the top 20 of the library by similarity to the remaining seeds. This is run on the three starting moods and is used to choose between candidate embedding models.
- **Overlap.** Sound-alike playlists overlap 0%. Mood playlists overlap ≤50% pairwise. This is checked on every build.
- **Recommendation fit.** Every recommendation listed as checked has a preview embedding and a fit score at or above the threshold.
- **Human listening.** The final word on whether the playlists sound right belongs to the person who listens to them.

## Resolved details

- **Starting seeds** (exact filenames in the library):
  - *Intimate*:
    - `Kid Cudi - Balmain Jeans (feat. Raphael Saadiq) (Satellite Flight).mp3`
    - `Nicone & Sascha Braemer Ft. Narra - Caje (Album Edit).mp3`
  - *Aimless night drive*:
    - `Another Chance - Bob Bradley _ Matt Sanchez _ Sarah Wassall (Lyrics in description).mp3`
    - `Vanic x Tove Styrke - Borderline.mp3`
    - `Vanic X Machineheart - Circles.mp3`
  - *Serene*:
    - `Vangelis - La petite fille de la mer.mp3`
    - `Ian Storm & Ron van den Beuken - Clocks.mp3`
  - *Unnamed 4th mood* (single seed `Betta Lemme - Bambola (Merk  Kremont Remix).mp3`):
    - Discovery proposes its name and extra seeds, and it is approved like the other candidates.
  - A seed in `moods.yaml` that matches no file, or more than one, is an error.
- **Seed count and thresholds.**
  - A mood has at least 1 seed. With 2 or more seeds its members are the songs at or above the nearest-seed threshold; a 1-seed mood takes the 15 songs nearest its seed. Every mood is capped at 40.
  - The membership threshold is calibrated on the library song set itself, not the seeds only. For example, the similarity of the k-th nearest neighbour across the library, or a percentile of seed-to-library similarities. The builder picks and documents the rule, and it must hold for 3 to 5 seeds.
- **Overlap between seeded moods.** When two moods exceed 50% overlap after membership:
  - Each contested song goes to the mood it is closer to, so overlap only falls.
  - If the moods' own seeds are so close that the result still exceeds 50%, `build` fails and names the pair, which is a signal to merge or re-seed.
  - Every reassignment is printed.
- **Recommendation fit vs. preview clips.** Library songs and previews are compared using the same representation: one 30 s window embedded identically. For library songs this is the middle window. The builder measures the shift between the middle window and the full 3-window embedding on library songs, and documents the preview threshold derived from it. Fewer than 10 checked recommendations for a playlist is acceptable and is shown as the real count.
- **Embedding-model acceptance.**
  - A model passes when at least 75% of the held-out seeds rank in the top 20.
  - This is evaluated on the three seeded moods. Intimate counts once its third seed is approved; until then it is evaluated with 2 seeds and reported separately.
  - If no candidate passes, stop and report the numbers. Do not ship a weaker model quietly.
- **Phone paths.**
  - Use `/Users/artur/Desktop/MP3-recovery/matches.tsv`, which is TSV with the columns `filename` and `phone_path`. It gives exactly one phone path per file.
  - Files with no phone path, such as songs added after the restore, are listed in the report and left out of the phone copy of that playlist only.
  - The 25 lost songs are never in any playlist.
- **Ignore list.** `ignore.txt` in the repo holds one library filename per line. It starts with the 25 lost songs from `/Users/artur/Desktop/MP3-recovery/missing.tsv`. A file listed there is reported as ignored and does not fail the run; anything else that can't be analysed does.
- **Last.fm lookups.**
  - A member song whose artist and title Last.fm doesn't know is reported per song. It is not a failure.
  - If fewer than 3 members of a playlist resolve, that playlist's recommendations read "not enough data" rather than a thin list.
- **Deezer.** The public search and preview endpoints are used without a key. If they are unreachable or rate-limited past retry, the run fails loudly.
- **Runtime.** Python via `uv`. ONNX or any other runtime is fine for the models, as long as it runs on this Mac.

## Left to the builder

- The choice of embedding model(s). Candidates include Essentia's Discogs-EffNet / MAEST for style, the MTG-Jamendo mood/theme heads, and CLAP (music checkpoint) for the atmosphere and text phrase matching. Choose using the leave-one-out test above and the CPU-time constraint.
- The clustering algorithm and its parameters, the exact windows, and the thresholds, within the rules above.
- The exact contents of `candidates.json`.
- How the review page looks: a plain local HTML file opened in the browser.
