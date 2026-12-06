# Music Clusterer

Builds playlists from how songs sound. Every song in the library is embedded locally with the CLAP music model; playlists come from those embeddings, not from filenames or tags. No library audio leaves the machine.

Two kinds of playlists:

- **Sound-alike groups.** Found automatically by density clustering (HDBSCAN) of the style vectors. Each group has 5 to 40 songs, and groups are disjoint: a song is in at most one. Songs that fit no dense group are left out; a group above 40 songs is split again.
- **Mood playlists.** Defined by seed songs in `moods.yaml`. Members are the songs whose highest cosine to any seed passes the threshold, capped at 40. With 2 or more seeds the threshold is the larger of the seed-derived threshold (lowest nearest-other-seed cosine) and the library floor (85th percentile of all library pair cosines); a 1-seed mood takes the 15 songs nearest its seed. Moods may overlap sound-alike groups, but mood pairs are reassigned so a contested song goes to the mood where it scores highest (a seed stays in its own mood); a pair that cannot be separated fails the build.

Recommending songs that are not in the library is out of scope for this version.

## Requirements

- macOS, Python 3.11, [uv](https://docs.astral.sh/uv/), ffmpeg and ffprobe on `PATH`
- `adb` on `PATH` and the phone connected, for the phone push in `mc build`
- Library: flat folder `~/Desktop/MP3` (`.mp3`, `.wma`, `.flac`, `.m4a`, ...). Playlists are written to `~/Desktop/MP3/Playlists`.

```bash
uv sync
```

## CLAP model

`mc analyze` needs the exported CLAP music model in `data/models/clap_music/` (git-ignored): `audio.onnx`, `text.onnx`, `tokenizer.json`. Export it once from the original LAION checkpoint:

```bash
# download music_audioset_epoch_15_esc_90.14.pt from the CHECKPOINT_URL in the script
uv run --script scripts/export_clap_onnx.py --checkpoint PATH/music_audioset_epoch_15_esc_90.14.pt
```

The script verifies the checkpoint's SHA-256, exports to ONNX in its own environment (it needs torch, which the project does not), and fails unless the ONNX graphs reproduce `laion_clap`'s own embeddings. Why CLAP was chosen: `docs/model-choice.md`.

## Commands, in order

Run with `uv run mc <command>`.

1. **`mc scan`** (optional). Reports tracks, ignored files, dataless OneDrive placeholders and files with missing tags. Exits 1 if a dataless file is not in `ignore.txt`.
2. **`mc analyze`**. Decodes 3 windows per song, embeds them and caches the result in `data/embeddings.db`. Incremental: only new or changed files are analysed. Prints per-file failures and exits 1 if any file failed or any dataless file is not listed in `ignore.txt`.
3. **`mc discover`**. Proposes mood candidates and sound-alike groups and writes `data/candidates.json`. See "Mood suggestions" below.
4. **Naming.** Write `data/names.json`, exactly one entry per candidate id in `candidates.json` (a missing or extra id fails `review`), each with string `name` and `line`:

   ```json
   {
     "mood-1": {"name": "Rooftop at golden hour", "line": "Reggaeton and tropical pop.", "members_hash": "ef83f21cf119"},
     "sound-1": {"name": "Corner of the block", "line": "Hard-hitting 2000s rap.", "members_hash": "0a4fdec..."}
   }
   ```

   An entry may also carry `"skip": true` (a sound-alike group: `mc build` leaves it out) or `"adopt": true` (a mood candidate: `mc build` writes it as a playlist from its `candidates.json` members, capped at 40). Both are matched by `members_hash`; if the hash no longer matches a current sound-alike group (skip) or mood candidate (adopt), for example after re-running `discover`, `build` fails and names the entry. Adopted songs that are already in a seeded mood are removed from the adopted playlist (the count is printed); a song may still be in an adopted mood and a sound-alike group. `review` shows each entry's skipped or adopted status.

   `members_hash` is copied from the candidate in `candidates.json` (first 12 hex characters of the SHA-1 of the sorted member filenames). It ties a name to an exact member list: if the library or the clustering changes, the hash changes and `review` and `build` fail until the name is redone. Names are scene-level, not activity or basic-emotion labels.
5. **`mc review`**. Renders `data/review.html` and opens it: first your seeded moods with their members, then the candidates from `candidates.json` and `names.json`. Fails if any candidate has no name or its `members_hash` differs. Approve moods here, then add them to `moods.yaml`.
6. **`mc build`**. Builds all playlists, prints each mood's threshold, how many songs passed it and how many were kept, reassignments, songs with no phone path and per-playlist counts, writes `.m3u8` files into `~/Desktop/MP3/Playlists` and pushes the phone copies with adb. It reads `candidates.json` for adopted moods. It fails if a sound-alike group has no name in `names.json`, a mood has no name or seeds, or two moods cannot be separated. Without flags it also pushes to the phone, so the phone must be connected; with no device it fails. `mc build --no-push` writes the local playlists only, prints "phone push skipped (--no-push)" and exits 0.

### Playlist files

- Local: `~/Desktop/MP3/Playlists/<name>.m3u8`, UTF-8, lines `../<filename>`. The tool records the files it wrote in `.mc-owned`, regenerates only those on each run, and refuses to overwrite a file it does not own.
- Phone: absolute phone paths taken from `~/Desktop/MP3-recovery/matches.tsv` (columns `filename`, `phone_path`), pushed with adb into `/sdcard/Music/Playlists`. A `.mc-owned` manifest there records the tool's playlists: owned playlists no longer built are removed, and a same-named file not in the manifest fails the push before anything on the phone changes. Songs with no phone path are reported and left out of the phone copy only.

## moods.yaml

A list of moods. Each seed is the exact library filename (matched after Unicode NFC normalisation; no match or more than one match is an error; quote the string).

```yaml
- name: Aimless night drive
  description: Optional free text.
  seeds:
    - "Vanic x Tove Styrke - Borderline.mp3"
    - "Vanic X Machineheart - Circles.mp3"
- name: Sunset terrace
  seeds:
    - "Betta Lemme - Bambola (Merk  Kremont Remix).mp3"
```

- A mood needs 1 or more seeds and a unique `name`.
- With 2 or more seeds: members are the seeds plus library songs whose highest cosine to any seed is at or above the lowest leave-one-out seed-to-nearest-seed cosine, best first, at most 40.
- With 1 seed: the 15 songs nearest that seed, seed included.

## Mood suggestions

`mc discover` scores every song against a fixed list of atmosphere phrases (`ATMOSPHERE_PHRASES` in `mc/discover.py`) using CLAP's text tower. Scores are standardised per phrase and centred per song, so a song that is close to every phrase does not win them all. For each phrase, the 25 top-scoring songs form a candidate group.

A candidate is kept only if:

- its **cohesion** passes the gate: the mean pairwise style cosine of its members is at least the 85th percentile of all song-pair style cosines in the library, so a phrase that merely collects unrelated songs is dropped;
- its Jaccard overlap with every existing mood, sound-alike group and already kept candidate is at most 0.5.

At most 6 mood candidates are kept, strongest phrase first. Each candidate carries 5 example songs, aggregate descriptors and the top matching phrases for the naming and review steps. Nothing becomes a playlist until it is in `moods.yaml`.

## Other files

- `ignore.txt`: library filenames that are expected to be unanalysable (one per line); they are reported but do not fail a run.
- `scripts/eval_models.py`: compares embedding models by held-out seed rank (see `docs/model-choice.md`).
- `docs/specs`, `docs/plans`: design and implementation plan.

## Tests

```bash
uv run pytest
```
