# Embedding model choice

**Status: not decided.** `mc.embed.DEFAULT_MODEL` is `"UNDECIDED"`. The
leave-one-out evaluation has not run on the full library; see "Open items".

## Open items (must be done before a model is chosen)

1. **The library is not readable.** During the EffNet run, 1,351 of the 1,363
   library files turned into OneDrive dataless placeholders (`st_flags &
   0x40000000`, `st_blocks == 0`). At the start of the run, `mc.library.scan`
   found none outside `ignore.txt`. Files are never read while dataless, so the
   evaluation stopped. The library has to be made local again (and kept local)
   before any model can be evaluated.
2. **The CLAP path must use the original LAION music checkpoint.** The Hugging
   Face conversion `laion/larger_clap_music`
   (rev `a0b4534a14f58e20944452dff00a22a06ce629d1`) is unusable:
   - Its text tower is collapsed. Unrelated phrases get cosine 0.999 with each
     other, and `logit_scale` is about 1.0.
   - Its audio embeddings do not match the original checkpoint. Cosine to
     `music_audioset_epoch_15_esc_90.14.pt` (from `lukewys/laion_clap`) is
     0.01–0.11 on the same 10 s of the same song.

   The original checkpoint behaves as expected. The phrase "calm ambient piano
   music" scores 0.38 on Vangelis, "energetic electronic dance music" scores
   0.37 on the Bambola remix, and "hip hop with rap vocals" scores 0.29 on
   Balmain Jeans. `scripts/export_clap_onnx.py` still targets the HF
   conversion. It now refuses to export a collapsed text tower. It has to be
   pointed at the original checkpoint, through the `laion_clap` model code,
   before the CLAP candidate can be evaluated.
3. **Run `uv run python scripts/eval_models.py`** for `effnet` and `clap`
   (the `effnet+clap` concatenation is computed from the two caches). Then fill
   in the table below and set `DEFAULT_MODEL`.

## Pass rule

At least 75% of the held-out seeds across *Aimless night drive* (3 seeds) and
*Serene* (2 seeds) must rank in the top 20. With 5 held-out seeds, that means 4.
A held-out seed competes against every non-seed library song. Each song is
scored by its mean cosine similarity to the remaining seeds
(`mc.similarity.loo_ranks`). *Intimate* (2 seeds) and the unnamed Bambola mood
(1 seed) are reported, not scored. The decision uses the `mood` field, because
mood membership and discovery work on that field.

## Candidates

| Name | What it is | Runtime on this Mac |
|---|---|---|
| `effnet` | Essentia Discogs-EffNet (`discogs-effnet-bsdynamic-1.onnx`) with the MTG-Jamendo mood/theme head (`mtg_jamendo_moodtheme-discogs-effnet-1.pb`) | ONNX Runtime for EffNet, essentia-tensorflow for the head |
| `clap` | LAION CLAP music checkpoint, audio and text towers exported to ONNX | ONNX Runtime + `tokenizers` |
| `effnet+clap` | Concatenation of the unit `effnet` and `clap` vectors | both |

### Which `Embedding` field is in which space

| Model | `style` | `mood` | `middle` | `descriptors["tag_probs"]` |
|---|---|---|---|---|
| `effnet` | mean EffNet embedding (1280-d) over all patches of the 3 windows | mean 512-d hidden layer of the mood/theme head over the same patches | EffNet embedding (1280-d) of the middle window only, so it is in the **style** space | 56 MTG-Jamendo mood/theme probabilities |
| `clap` | unit mean of the CLAP audio embeddings (512-d) of 10 s chunks of the 3 windows | the same vector as `style` | unit mean CLAP audio embedding of the middle window's chunks (CLAP audio space) | `[]` (no tag head) |

- `descriptors` also holds `tempo` (Essentia `PercivalBpmEstimator`), `key`
  and `mode` (`KeyExtractor`, EDMA profile) and `energy` (RMS over the 3
  windows), all computed at the model's sample rate.
- `mc.embed.descriptor_dict` returns `{"tempo", "mode", "energy", "tags"}`.
  `tags` holds the 5 most probable mood/theme names, or `[]` for CLAP.
- `mc.embed.phrase_fn_for` returns a scorer only for `clap`. It takes a
  centroid of `mood` vectors (CLAP audio space) and scores
  `mc.discover.ATMOSPHERE_PHRASES` by cosine to their CLAP text embeddings.

## Platform

- `uname -m` = `x86_64`, and `sysctl sysctl.proc_translated` does not exist
  (the key exists only on Apple Silicon). This is a native Intel Core
  i5-8210Y: 2 cores, 4 threads, 1.6 GHz, macOS 14.6.1.
- `essentia-tensorflow==2.1b6.dev1389` is the newest release with a
  `cp311 macosx_14_0_x86_64` wheel, and it runs with numpy 2.4. It is pinned
  for that reason.
- `onnxruntime==1.23.2` is the newest release with a macOS x86_64 wheel.
- PyTorch for Intel macOS stops at 2.2.2, which needs numpy < 2. PyTorch is
  therefore used only in the separate export environment of
  `scripts/export_clap_onnx.py` (PEP 723 inline dependencies), never in the
  project environment.

## Measurements so far

CPU time is process time plus the ffmpeg child processes.

- **EffNet through Essentia's TensorFlow graph** (`discogs-effnet-bs64-1.pb`):
  30.4 s CPU per song (8 songs). That projects to about 11.5 h for the
  library. The graph runs fixed batches of 64 patches, so 3 windows of
  29 patches cost 3 full batches.
- **EffNet through ONNX** (`discogs-effnet-bsdynamic-1.onnx`, one batch of all
  87 patches): 4.1 s CPU per song (mean over 523 songs). That projects to
  1.6 h CPU for 1,363 songs, at about 3.2 s wall per song. The output matches
  the TensorFlow graph to cosine 0.9999998 (max abs diff 2e-6). This needs
  Essentia's `FrameCutter` default (`startFromZero=False`); with `True`, the
  cosine is 0.985.
- **CLAP** (HF conversion, 9 chunks of 10 s per song): 16.2 s CPU for one
  song, measured while another embedding run was active. That projects to
  about 6 h CPU for the library, which is over the few-hours budget. This
  number is from the unusable checkpoint and has to be measured again with
  the original checkpoint, on a timed sample, before a full run.

### Partial EffNet leave-one-out (indicative only)

These ranks come from 523 cached songs, the alphabetical start of the library,
not from all 1,363. They were also embedded while files were turning dataless,
so some vectors may come from partial reads. They do not count toward the
decision.

| Field | Intimate | Aimless night drive | Serene |
|---|---|---|---|
| `mood` | 396, 407 | 52, 13, 43 | 521, 309 |
| `style` | 165, 330 | 26, 5, 10 | 432, 90 |
| `tags` | 275, 496 | 267, 37, 130 | 514, 221 |

Even on less than half of the library, no EffNet field gets 4 of the 5 scored
seeds into the top 20.

### Songs that failed to embed (EffNet run)

All of these were dataless or being evicted when they were read.

- `ffmpeg decoded no samples`: 2pac-Changes.mp3; 5'nizaa - Strela (dnb kind of
  zero remix).mp3; 50 Cent - Disco Inferno.mp3; 9 Грамм, Грубый Ниоткуда _Не
  за горами те дни_.mp3; Bakermat - One Day (Vandaag).mp3; Beebilõust -
  Pimelinn.mp3; Chamillionaire - Ridin' Dirty With Lyrics.mp3; Don Omar - Salio
  El Sol.mp3; Flo Rida - Low [HD].mp3; Gucci Mane - My Kitchen.mp3; I am Rock -
  Rock.mp3
- Window too short for one EffNet patch (truncated read): Dombıra - (Türkçe
  altyazı).mp3; Flo Rida - Can't Believe It ft. Pitbull [Official Audio].mp3
