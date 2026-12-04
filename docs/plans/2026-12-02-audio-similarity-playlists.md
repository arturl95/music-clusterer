# Music clusterer v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the filename-guessing v1 with a CLI that groups the MP3 library into sound-alike and mood playlists from local audio embeddings, and recommends audio-checked new songs.

**Architecture:**
- A `uv` Python package `mc` with one CLI.
- `analyze` decodes 3 windows per song with ffmpeg, embeds them with the model chosen in Task 3, and caches the result in SQLite.
- `build` makes:
  - sound-alike playlists by density clustering, disjoint;
  - mood playlists from the seeds in `moods.yaml`.
- `discover` → `candidates.json`. Claude Code writes `names.json`, then `review` renders an HTML page.
- `recommend` uses Last.fm `track.getSimilar` and keeps only candidates whose Deezer 30 s preview passes the playlist's fit threshold.

**Tech Stack:**
- Python 3.11 via `uv`
- ffmpeg, mutagen, numpy, scikit-learn (HDBSCAN), PyYAML, requests, pytest
- Embedding runtime chosen in Task 3: Essentia/ONNX models and/or CLAP via torch CPU

**Spec:** `docs/specs/2026-12-02-audio-similarity-playlists-design.md`

## Deferred — must be done before this is usable

- **Library restore verified.** Expect ≈1,363 real files and 25 placeholders. Tasks 3, 4 and 10 need the real audio.
- **`LASTFM_API_KEY` in `.env`.** Task 9 needs it.
- **Phone player check.** The phone's music app must open a pushed `.m3u8`. This is checked in Task 10.
- **Old v1 placeholders.** Remove the `MP3/Playlists/music-clusterer` dead placeholders in Task 10.

## Global Constraints

- Library: `~/Music/MP3`. It is read-only for the tool, except `Playlists/*.m3u8` that the tool owns.
- Never read the content of a dataless file. Detect it with `os.stat(p).st_flags & 0x40000000` (SF_DATALESS).
- No fallbacks. Any unanalysable file that is not in `ignore.txt` makes the command exit 1, after printing a report.
- Library audio never leaves the machine. Only 30 s Deezer previews of candidates are downloaded.
- Sound-alike playlists: minimum 5 songs, disjoint (0% overlap).
- Mood playlists:
  - a mood has at least 1 seed; with 2 or more seeds, members are the songs at or above the nearest-seed threshold, and a 1-seed mood takes the 15 songs nearest its seed;
  - cap of 40 members;
  - pairwise Jaccard ≤ 0.5 after resolution, otherwise fail and name the pair.
- Model acceptance: at least 75% of held-out seeds rank in the top 20.
- Recommendations: 10–15 per playlist. Report the real count when fewer pass. If fewer than 3 members resolve on Last.fm, write "not enough data".
- Names: scene-level, never activity or basic-emotion labels ("Gym", "Happy", "Sad", "Workout").
- Committed text states decisions and technical reasons only.
- Secrets only live in `.env`, and `.env` is gitignored.

## Review Focus

1. **Unicode filenames.** macOS returns NFD names, while `moods.yaml` and `matches.tsv` hold NFC. Seed lookup and phone mapping must normalise to NFC (`test_seed_lookup_nfd_filename`, Task 5; `test_phone_path_nfc`, Task 8).
2. **Short tracks** (under 90 s, e.g. a 1:50 single, or under 30 s). Windows must clamp inside the duration and not fail (`test_windows_short_track`, Task 2).
3. **`.wma`/`.flac`/`.m4a` and tag-less files.** They decode through ffmpeg. Missing artist or title is reported, and the song is still embedded (`test_scan_missing_tags_reported`, Task 1).
4. **Songs added after the restore, which have no phone path.** They are reported and left out of only the phone copy (`test_phone_missing_path_reported`, Task 8).
5. **Filenames with double spaces, brackets, `&` or `x`/`X`.** Seed matching is exact after NFC, never fuzzy, and an ambiguous match is an error (`test_seed_lookup_exact_double_space`, Task 5).

---

### Task 1: Scaffold, remove v1, library scan

**Files:**
- Delete: `analyzer.py cluster.py config.py database.py main.py scanner.py plan.md ARCHITECTURE.md requirements.txt`
- Create: `pyproject.toml`, `mc/__init__.py`, `mc/cli.py`, `mc/config.py`, `mc/library.py`, `ignore.txt`, `.gitignore` (`.env`, `data/`, `.venv/`)
- Test: `tests/test_library.py`

**Interfaces:**
- Produces:
  - `Track(path: Path, filename: str, size: int, mtime: float, artist: str|None, title: str|None)`, a frozen dataclass.
  - `ScanResult(tracks: list[Track], ignored: list[str], dataless: list[str], missing_tags: list[str])`.
  - `scan(library: Path, ignore: set[str]) -> ScanResult`.
  - `load_ignore(path: Path) -> set[str]` (NFC).
  - `config.LIBRARY`, `config.DATA_DIR = repo/data`, `config.env(name) -> str` (raises `KeyError` with a clear message if the variable is unset).
  - `cli.main()` exposed through the console script `mc`.

- [ ] **Step 1: Write the failing tests.** Use tmp dirs; monkeypatch an `is_dataless(path) -> bool` helper.
  - `test_scan_top_level_audio_only`: it finds only files with these extensions: mp3, m4a, flac, wma, ogg, opus, wav, aac. It ignores subfolders.
  - `test_scan_dataless_not_ignored_fails`: a dataless file not in ignore → `cli` exits 1 and stdout names the file.
  - `test_scan_dataless_ignored_ok`: a dataless file in ignore → listed in `ignored`, exit 0.
  - `test_scan_missing_tags_reported`: an mp3 without ID3 → `missing_tags` contains it, and it is still in `tracks`.
- [ ] **Step 2: Run** `uv run pytest tests/test_library.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `scan`. Read tags with mutagen (`TPE1`/`TIT2`, or the easy tags for other formats). Seed `ignore.txt` with the `filename` column of `/Users/artur/Desktop/MP3-recovery/missing.tsv`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `git commit -m "feat: v2 scaffold and library scan; drop filename-guessing v1"`.

### Task 2: Audio windows and cache

**Files:** Create `mc/audio.py`, `mc/store.py`. Test: `tests/test_audio.py`, `tests/test_store.py`.

**Interfaces:**
- Produces:
  - `decode_windows(path: Path, sr: int, n: int = 3, seconds: float = 30.0) -> list[np.ndarray]`: mono float32, centred at 25%, 50% and 75% of the duration (ffprobe).
  - `decode_middle(path: Path, sr: int, seconds: float = 30.0) -> np.ndarray`.
  - `Store(db: Path)` with these methods:
    - `get(track: Track, model: str) -> Embedding|None`;
    - `put(track, model, emb: Embedding)`;
    - `all(model) -> dict[str, Embedding]`, keyed by filename.
  - `Embedding(style: np.ndarray, mood: np.ndarray, middle: np.ndarray, descriptors: dict)`.
  - The cache key is `(filename, size, mtime, model)`.

- [ ] **Step 1: Write the failing tests.** Generate fixtures with ffmpeg `sine`.
  - `test_windows_count_and_length`: a 180 s file → 3 arrays of `30*sr` samples.
  - `test_windows_short_track`: a 20 s file → 3 arrays, each ≤ 20 s, no exception. A 0.5 s file → `ValueError` naming the file.
  - `test_decode_error_names_file`: a corrupt file → `RuntimeError` containing the filename and ffmpeg's stderr.
  - `test_store_roundtrip_and_invalidation`: put then get returns equal arrays. A changed mtime → `get` returns None.
- [ ] **Step 2: Run** `uv run pytest tests/test_audio.py tests/test_store.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use ffmpeg via subprocess (`-ss`, `-t`, `-ac 1`, `-ar sr`, `-f f32le`). For the store, use SQLite with numpy `tobytes` blobs plus JSON descriptors.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** with `"feat: windowed decoding and embedding cache"`.

### Task 3: Choose the embedding model (eval against the seeds)

*Requires the restored library.*

**Files:**
- Create: `mc/embed.py`, `mc/similarity.py`, `scripts/eval_models.py`, `moods.yaml`
- Test: `tests/test_similarity.py`
- Output: `docs/model-choice.md`, committed

**Interfaces:**
- Produces:
  - `Embedder` protocol: `name: str`, `sr: int`, `embed(windows: list[np.ndarray], middle: np.ndarray) -> Embedding`.
  - `get_embedder(name: str) -> Embedder`.
  - `DEFAULT_MODEL: str`, set at the end of this task.
  - `cosine_matrix(a, b) -> np.ndarray`.
  - `loo_ranks(seeds: list[str], embs: dict[str, np.ndarray]) -> list[int]`: the rank of each held-out seed among all non-seed library songs plus that seed, by mean similarity to the remaining seeds.
- `moods.yaml` initial content: the seeds from the spec's "Resolved details" section, with `name` and `seeds` per mood. Include the Bambola mood as `name: null`.

- [ ] **Step 1: Write the failing tests.**
  - `test_loo_ranks_perfect`: on synthetic vectors where the seeds form a tight cluster, every rank is 1.
  - `test_loo_ranks_random`: a random seed gives a rank > 20 on 500 random vectors (fixed rng).
- [ ] **Step 2: Run, then implement `similarity.py`, then run again.** Expected: FAIL, then PASS.
- [ ] **Step 3: Implement 2–3 candidate embedders** in `embed.py`:
  - one style model (Essentia Discogs-EffNet or MAEST, ONNX/TF);
  - CLAP music checkpoint;
  - optionally a concatenation of the two.
  Each fills `style`, `mood`, `middle` (embedding of the middle window alone) and `descriptors` (tempo, key/mode, RMS energy; plus mood/theme tag probabilities if the model has a head). Install only what runs on this machine (`uname -m` = x86_64; check whether it is Rosetta).
- [ ] **Step 4: Run** `uv run python scripts/eval_models.py`. It embeds the whole library once per candidate into `data/eval-<model>.db`, then prints per mood and model: the ranks, the pass rate, and the total CPU time.
  - Expected: the table is printed.
  - The pass rule is that at least 75% of the held-out seeds across Night drive and Serene rank in the top 20. Intimate (2 seeds) and Bambola (1 seed) are reported, not scored.
- [ ] **Step 5: Decide.** Pick the passing model with the best pass rate, using lower CPU time as the tie-break, and set `DEFAULT_MODEL`. If no model passes: write the numbers into `docs/model-choice.md`, commit, and STOP. Report to the controller; don't continue.
- [ ] **Step 6: Commit** `mc/embed.py mc/similarity.py scripts/ moods.yaml docs/model-choice.md` with `"feat: embedding model chosen by seed leave-one-out"`.

### Task 4: `mc analyze`

**Files:** Modify `mc/cli.py`. Create `mc/analyze.py`. Test: `tests/test_analyze.py`.

**Interfaces:**
- Consumes: `scan`, `decode_windows`, `decode_middle`, `Store`, `get_embedder`.
- Produces: `analyze(library, store, embedder, ignore) -> AnalyzeReport(new: int, cached: int, failed: dict[str, str])`. The CLI prints the report and exits 1 if `failed` is non-empty or if the scan has dataless files that are not ignored.

- [ ] **Step 1: Write the failing tests.** Use a fake embedder.
  - `test_analyze_incremental`: the second run gives `new == 0`, with `cached` equal to the count.
  - `test_analyze_decode_failure_exit_1`.
- [ ] **Step 2: Run, implement, run.** Expected: FAIL, then PASS.
- [ ] **Step 3: Real run.** Run `uv run mc analyze`. Expected: `failed == {}`, ≈1,363 analysed, exit 0. Paste the summary into the task report.
- [ ] **Step 4: Commit** with `"feat: incremental analyze command"`.

### Task 5: Mood membership

**Files:** Create `mc/moods.py`. Test: `tests/test_moods.py`.

**Interfaces:**
- Produces:
  - `Mood(name: str|None, seeds: list[str], description: str|None)`.
  - `load_moods(path, library_files: set[str]) -> list[Mood]`. It NFC-normalises the names. An unknown seed or a duplicate match raises `ValueError` naming the seed.
  - `members(mood, embs: dict[str, np.ndarray], cap=40) -> list[tuple[str, float]]`.
  - `threshold(mood, embs) -> float`.
  - `resolve_overlaps(playlists: dict[str, list[tuple[str, float]]], max_jaccard=0.5) -> tuple[dict, list[str]]`. It returns the resolved playlists plus reassignment log lines. It raises `OverlapError(pair)` if any pair is still > 0.5 after every contested song has gone to its closer mood.
- The threshold rule: with 2 or more seeds, the threshold is the lowest cosine any seed has to its nearest other seed (leave-one-out). A mood with 1 seed takes its 15 nearest songs by cosine. Members are scored by their highest cosine to any one seed, and capped at 40. The rule is documented in the `threshold` docstring and tested with 1, 2, 3 and 5 seeds.

- [ ] **Step 1: Write the failing tests.**
  - `test_seed_lookup_nfd_filename`: an NFD library filename matches an NFC yaml seed.
  - `test_seed_lookup_exact_double_space`: "A  B.mp3" ≠ "A B.mp3"; an unknown seed raises `ValueError`.
  - `test_mood_requires_three_seeds_for_build`: `members` on a 2-seed mood raises `ValueError`.
  - `test_members_capped_and_sorted`: at most 40 members, sorted by similarity descending, seeds included.
  - `test_resolve_overlaps_reassigns`: two moods sharing 6 of 10 songs → each contested song goes to its higher-similarity mood, and the log has one line per song.
  - `test_resolve_overlaps_raises`: identical seed sets → `OverlapError` naming both moods.
- [ ] **Step 2: Run, implement, run.** Expected: FAIL, then PASS.
- [ ] **Step 3: Commit** with `"feat: seeded mood membership with overlap resolution"`.

### Task 6: Sound-alike playlists

**Files:** Create `mc/soundalike.py`. Test: `tests/test_soundalike.py`.

**Interfaces:**
- Produces: `soundalike_groups(embs: dict[str, np.ndarray], min_size=5) -> list[list[str]]`. The groups are disjoint, unassigned songs are dropped, and the groups are sorted by size descending.
- Method: L2-normalise, optionally reduce with PCA, then run `sklearn.cluster.HDBSCAN(min_cluster_size=5, metric="euclidean")`.

- [ ] **Step 1: Write the failing tests.**
  - `test_groups_disjoint_min5`: on 3 synthetic blobs of 8 plus 20 noise points, there are 3 groups, each ≥ 5, with an empty pairwise intersection.
  - `test_noise_dropped`.
- [ ] **Step 2: Run, implement, run.** Expected: FAIL, then PASS.
- [ ] **Step 3: Real-library sanity check.** Print the group count, sizes and the unassigned count. Report them; there is no fixed expected value.
- [ ] **Step 4: Commit** with `"feat: disjoint sound-alike groups"`.

### Task 7: Discover, naming hand-off, review page

**Files:** Create `mc/discover.py`, `mc/review.py`. Test: `tests/test_discover.py`, `tests/test_review.py`.

**Interfaces:**
- Produces:
  - `discover(embs, moods, out: Path) -> list[dict]`. Mood candidates come from the CLAP atmosphere-phrase scores, standardised against the library (see `phrase_fn_for`): for each phrase the candidate is the 25 songs with the highest standardised score. Phrases are processed in descending order of their top-25 mean score. A candidate is dropped when its Jaccard exceeds 0.5 against an existing mood's members, an already-kept candidate or any sound-alike group; at most 6 are kept. Sound-alike candidates are disjoint style-vector clusters of 5 to 40 songs. Each candidate gets coherence (mean intra-group cosine) and `data/candidates.json` is written. Each candidate has `id`, `kind` ("mood" or "soundalike"), `members` (filenames), `examples` (5 most central), `descriptors` (aggregate tempo, mode, energy, top tags) and `phrases` (the top CLAP text matches from `ATMOSPHERE_PHRASES`); a mood candidate also has `phrase`, the phrase that produced it, shown on the review page as "heard as".
  - Candidate kinds are `"mood"` and `"soundalike"` only.
  - `render_review(candidates: Path, names: Path, out: Path)`. It raises `ValueError` listing every candidate id that is missing from `names.json`.
  - `names.json` maps `{id: {"name": str, "line": str}}`.
- CLI:
  - `mc discover`: writes `candidates.json`, then prints "names.json needed for N candidates".
  - `mc review`: renders `data/review.html` and opens it.
- Naming happens outside the code. The controlling Claude Code session reads `candidates.json` and writes `data/names.json`, following the spec's naming rules. No API client is added.

- [ ] **Step 1: Write the failing tests.**
  - `test_discover_drops_overlapping_candidates`.
  - `test_discover_examples_are_central`: the 5 examples are the members closest to the centroid.
  - `test_review_fails_on_missing_name`: `ValueError` lists the missing ids.
  - `test_review_renders_examples`: the HTML contains each example filename, HTML-escaped.
- [ ] **Step 2: Run, implement, run.** Expected: FAIL, then PASS.
- [ ] **Step 3: Commit** with `"feat: mood discovery, naming hand-off and review page"`.

### Task 8: `mc build` — write playlists locally and to the phone

**Files:** Create `mc/playlists.py`. Test: `tests/test_playlists.py`.

**Interfaces:**
- Consumes: `members`, `resolve_overlaps`, `soundalike_groups`, `names.json` (names for the sound-alike groups).
- Produces:
  - `write_local(name: str, files: list[str], dir: Path)`. It writes `<name>.m3u8` in UTF-8 with `#EXTM3U` plus `../<filename>` lines. The tool-owned files are tracked in `Playlists/.mc-owned` and only those are deleted on regeneration.
  - `phone_paths(matches_tsv: Path) -> dict[str, str]`, keyed by NFC filename.
  - `write_phone(name, files, phone_map) -> tuple[str, list[str]]`. It returns the m3u8 text, using absolute phone paths, plus the filenames that have no phone path.
  - `push(files: dict[str, str])`: `adb push` into `/sdcard/Music/Playlists/`. It raises if adb fails.
- `mc build` runs the whole flow: it loads the moods (all must have at least 1 seed and a name), builds the playlists, prints the reassignment log, the missing phone paths and the per-playlist counts, then writes and pushes.

- [ ] **Step 1: Write the failing tests.**
  - `test_local_m3u8_relative_utf8`: a Cyrillic filename round-trips, and the lines are `../…`.
  - `test_regeneration_keeps_foreign_files`: a non-owned file in `Playlists/` survives.
  - `test_phone_path_nfc`: an NFD key matches an NFC tsv entry.
  - `test_phone_missing_path_reported`.
- [ ] **Step 2: Run, implement, run.** Expected: FAIL, then PASS.
- [ ] **Step 3: Commit** with `"feat: build writes local and phone playlists"`.

### Task 9: `mc recommend`

**Files:** Create `mc/recommend.py`. Test: `tests/test_recommend.py`, with HTTP mocked through `responses` or monkeypatch.

**Interfaces:**
- Consumes: `config.env("LASTFM_API_KEY")`, `Store`, `get_embedder`, `decode_middle` (used on the downloaded preview mp3).
- Produces: `recommend(playlist: list[str], tracks: dict[str, Track], embs, embedder, threshold: float) -> RecResult(checked: list[Rec], unchecked: list[Rec], unresolved: list[str], status: str)`. Here `Rec(artist, title, votes: int, fit: float|None, preview_url: str|None)`, and `status` is `"ok"` or `"not enough data"`.
- The fit is the cosine between the preview's middle embedding and the centroid of the playlist members' `middle` embeddings. The threshold is derived from the same middle representation, and the shift measurement goes into `docs/model-choice.md`.
- In-library check: normalised `artist|title` (casefold, NFC, strip "feat." parts and brackets) against the tags of the library tracks.
- Output: `data/recommendations.md`, plus a section in `review.html` (a re-render).

- [ ] **Step 1: Write the failing tests.**
  - `test_votes_aggregate_and_library_excluded`.
  - `test_not_enough_data_below_three_resolved`.
  - `test_unchecked_when_no_preview`: never in `checked`.
  - `test_fit_filter_uses_threshold`.
  - `test_deezer_failure_raises`: after 3 retries it raises with the URL.
  - `test_missing_api_key_message`.
- [ ] **Step 2: Run, implement, run.** Expected: FAIL, then PASS.
- [ ] **Step 3: Commit** with `"feat: audio-checked recommendations"`.

### Task 10: End-to-end run and the deferred checks (controller)

- [ ] **Step 1:** `uv run mc analyze`. Expected: exit 0.
- [ ] **Step 2:** `uv run mc discover`. The controller writes `data/names.json` and runs `uv run mc review`. The review page goes to the user. The approved moods and seeds go into `moods.yaml`; sound-alike names go into `names.json`.
- [ ] **Step 3:** `uv run mc build`.
  - Expected: exit 0, 0% sound-alike overlap, and mood Jaccard ≤ 0.5. The counts are printed.
  - Then check on the phone that one pushed `.m3u8` opens in its music player and plays. Use adb to list `/sdcard/Music/Playlists`, and ask the user only if the check needs eyes on the screen.
- [ ] **Step 4:** `uv run mc recommend`. Expected: `recommendations.md` with checked lists per playlist.
- [ ] **Step 5:**
  - Remove the dead v1 placeholders at `MP3/Playlists/music-clusterer`, but only the dataless ones. Verify with stat first.
  - Update `README.md` (what it does, the commands, the naming step).
  - Commit, then push with `git -c credential.helper= -c credential.helper='!gh auth git-credential' push https://github.com/arturl95/music-clusterer.git main`.
