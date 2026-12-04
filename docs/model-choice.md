# Embedding model choice

**Decision: `mc.embed.DEFAULT_MODEL = "clap"`** (LAION CLAP music checkpoint,
ONNX).

Why CLAP:
- **Intimate:** clearly the best `mood` field (129, 153 vs 239 or worse).
- **Aimless night drive:** it ties for the best scored result (2/3) with the
  EffNet+CLAP concatenation, at 3.86 instead of 5.51 CPU hours.
- **Text tower:** CLAP has one, which the atmosphere-phrase step needs.

**Departure from the tie-break.** EffNet `style` also reaches 2/3 under the
amended rule, at lower CPU (1.64 h against 3.86 h for the library), and a
tie-break on cost alone would pick EffNet. CLAP is chosen anyway for two
technical reasons: it leads clearly on Intimate (ranks 129 and 153, against 434
and 864 for EffNet `style`), and it is the only candidate with a text tower, which
the atmosphere-phrase naming of moods needs.

Even under the amended rule below, CLAP reaches 2/3 = 67%, which is below the
75% bar. The 75% bar stays as stated; CLAP is chosen as the best available
candidate, not as a pass.

## Amended pass rule

1. A seed pair only tests whether a model finds sound-alikes if its two seeds
   actually sound alike. So a candidate mood (Aimless night drive, Serene) is
   scored only if every pair of its seeds has a CLAP cosine at or above the
   median CLAP cosine of all library song pairs (0.433).
2. **Aimless night drive is scored.** Its seed pairs sit at the 95.7th–100th
   percentile.
3. **Serene is not scored.** Its two seeds have CLAP cosine 0.315, the 23rd
   percentile of all library pairs, so they sound less alike than two random
   library songs. Serene is reported, not scored, until it has seeds that pass
   the gate.
4. **Intimate and the single-seed Bambola mood stay reported, not scored**, as
   before.

`scripts/eval_models.py` applies this rule and also prints the hits under the
original rule. Under the amended rule:

| Model | Field | Seeds in top 20 |
|---|---|---|
| `clap` | `mood` | 2/3 = 67% (ranks 54, 1, 5) |
| `effnet` | `style` | 2/3 |
| `effnet` | `mood` | 0/3 |
| `effnet` | `tags` | 0/3 |
| `effnet+clap` | `mood`, `style` | 2/3 |

The `mood` field decides. Under the amended rule, no candidate's `mood` field
beats CLAP's; the concatenation ties it at higher CPU cost.

## Mood membership scoring

`mc.moods.members` and the seed suggestions in `mc.discover` score a song by its
highest cosine to any one seed, not by its cosine to the seed centroid. The
reason is that seeds can sound unlike each other, as Serene shows. A centroid
then points between the seeds and prefers songs that resemble neither. Taking
the maximum lets each seed pull in its own neighbours.

`mc.moods.threshold` follows the same leave-one-out logic. For each seed it
takes the cosine to its nearest other seed, and the threshold is the lowest of
those values.

## Original rule (unchanged numbers, full library)


| Model | Field | Intimate (not scored) | Aimless night drive | Serene | Scored seeds in top 20 | CPU h (library) | CPU s/song |
|---|---|---|---|---|---|---|---|
| `effnet` | `mood` | 988, 1078 | 147, 31, 101 | 1359, 806 | 0/5 = 0% | 1.64 | 4.3 |
| `effnet` | `style` | 434, 864 | 55, 10, 15 | 1095, 238 | 2/5 = 40% | 1.64 | 4.3 |
| `effnet` | `tags` (56 probabilities) | 696, 1280 | 686, 117, 331 | 1335, 591 | 0/5 = 0% | 1.64 | 4.3 |
| `clap` | `mood` (= `style`) | 129, 153 | 54, 1, 5 | 883, 189 | 2/5 = 40% | 3.86 | 10.2 |
| `effnet+clap` | `mood` | 239, 287 | 49, 1, 6 | 1265, 332 | 2/5 = 40% | 5.51 | 14.5 |
| `effnet+clap` | `style` | 277, 403 | 41, 1, 7 | 955, 180 | 2/5 = 40% | 5.51 | 14.5 |

- Ranks are 1-based among the non-seed library songs plus the held-out seed.
- The unnamed Bambola mood has a single seed and cannot be ranked.
- The pass mark is 4 of 5, so every candidate fails.

### Why Serene cannot pass as seeded

With two seeds, leave-one-out asks whether the two seeds are each other's near
neighbours. They are not, in either model:

| Model | Cosine of the two Serene seeds | Percentile among all library song pairs |
|---|---|---|
| `clap` | 0.315 (library median 0.433) | 23rd |
| `effnet` (`mood`) | 0.716 (library median 0.920) | 0.6th |

For comparison, the Aimless night drive seed pairs sit at the 96th–100th
percentile in CLAP, and the Intimate pair at the 86th. Under CLAP, the Vangelis
piece and the Ian Storm & Ron van den Beuken trance track sound less alike than
two random library songs. With Serene seeded by those two tracks, at most 3 of
the 5 scored seeds can reach the top 20, which is 60%. That is below the 75%
bar for any audio model.

### How the candidates compare

| Model and field | Aimless night drive ranks | Intimate ranks |
|---|---|---|
| CLAP | 54, 1, 5 | 129, 153 |
| EffNet `style` | 55, 10, 15 | 434 or worse |
| EffNet `mood` | 147, 31, 101 | 434 or worse |

CLAP is the strongest candidate on every mood. EffNet's mood/theme head is the
weakest representation.

## Pass rule

At least 75% of the held-out seeds across *Aimless night drive* (3 seeds) and
*Serene* (2 seeds) must rank in the top 20. A held-out seed competes against
every non-seed library song. Each song is scored by its mean cosine to the
remaining seeds (`mc.similarity.loo_ranks`). *Intimate* (2 seeds) and the
unnamed Bambola mood (1 seed) are reported, not scored. The `mood` field
decides, because mood membership and discovery work on it.

## Candidates

| Name | What it is | Runtime on this Mac |
|---|---|---|
| `effnet` | Essentia Discogs-EffNet (`discogs-effnet-bsdynamic-1.onnx`) with the MTG-Jamendo mood/theme head (`mtg_jamendo_moodtheme-discogs-effnet-1.pb`) | ONNX Runtime for the body, essentia-tensorflow for the head |
| `clap` | LAION CLAP music checkpoint `music_audioset_epoch_15_esc_90.14.pt` (HTSAT-base + RoBERTa), audio and text towers exported to ONNX by `scripts/export_clap_onnx.py` | ONNX Runtime + `tokenizers` |
| `effnet+clap` | Concatenation of the unit `effnet` and `clap` vectors, built from the two caches | both |

### CLAP checkpoint

- The Hugging Face conversion `laion/larger_clap_music` is not used.
  - Its text tower maps unrelated phrases to the same vector (cosine 0.999).
  - Its audio vectors have cosine 0.01–0.11 to the original checkpoint's on identical input.
- The export pins the original checkpoint by sha256.
- The export checks its own output and fails if:
  - the ONNX graphs do not reproduce laion_clap's own `get_audio_embedding_from_data` and `get_text_embedding` (measured cosine distance: 0.0 for both);
  - unrelated test phrases reach cosine 0.9 or more to each other (measured range: 0.20–0.57).
- The audio graph has a fixed batch size of 1. HTSAT casts the batch size to a
  Python int inside `window_reverse`, so a traced graph only reproduces its
  trace batch.
- The text tower separates sensibly on real songs (10 s at 60 s):

  | Song | Phrase | Cosine | Next best |
  |---|---|---|---|
  | Vangelis | "calm ambient piano music" | 0.38 | 0.11 |
  | Bambola remix | "energetic electronic dance music" | 0.37 | 0.12 |
  | Balmain Jeans | "hip hop with rap vocals" | 0.29 | below 0 |

### Which `Embedding` field is in which space

| Model | `style` | `mood` | `middle` | `descriptors["tag_probs"]` |
|---|---|---|---|---|
| `effnet` | mean EffNet embedding (1280-d) over all patches of the 3 windows | mean 512-d hidden layer of the mood/theme head over the same patches | EffNet embedding (1280-d) of the middle window only (**style** space) | 56 MTG-Jamendo mood/theme probabilities |
| `clap` | unit mean of the CLAP audio embeddings (512-d) of the 10 s chunks of the 3 windows | same vector as `style` | unit mean CLAP audio embedding of the middle window's chunks (CLAP audio space) | `[]` (no tag head) |

- `descriptors` also holds `tempo` (Essentia `PercivalBpmEstimator`), `key`
  and `mode` (`KeyExtractor`, EDMA profile) and `energy` (RMS over the 3
  windows), at the model's sample rate.
- `mc.embed.descriptor_dict` returns `{"tempo", "mode", "energy", "tags"}`.
  `tags` holds the 5 most probable mood/theme names, or `[]` for CLAP.
- `mc.embed.phrase_fn_for(embedder, library)` returns a scorer only for
  `clap`. It scores `mc.discover.ATMOSPHERE_PHRASES` by the cosine between
  their CLAP text embeddings and a centroid of `mood` vectors (CLAP audio
  space). Each phrase's cosine is standardised against its cosines to every
  library song (`library` = the CLAP `mood` vectors).
  - **Why:** raw text-audio cosines carry a per-phrase offset. Unstandardised,
    "rooftop party at golden hour" tops all four seeded moods.
  - **Standardised top phrase per mood:**
    - Serene: "a long drive through desert heat" (z 3.9), then "forest path
      under heavy canopy" and "sunrise over still water".
    - Aimless night drive: "an abandoned ballroom with broken windows" (z 1.4),
      then "neon reflections on wet pavement".

## Platform and CPU

- **Platform.** `uname -m` = `x86_64`. `sysctl sysctl.proc_translated` does
  not exist; that key exists only on Apple Silicon. This is a native Intel
  Core i5-8210Y (2 cores, 1.6 GHz) on macOS 14.6.1.
- **Packages.** `essentia-tensorflow==2.1b6.dev1389` and
  `onnxruntime==1.23.2` are the newest releases with Intel-macOS cp311
  wheels. PyTorch for Intel macOS stops at 2.2.2, which needs numpy < 2, so
  PyTorch runs only in the export script's own environment.
- **EffNet CPU.**
  - Essentia's fixed batch-64 TensorFlow graph: 30 s CPU per song.
  - ONNX graph, one batch: 4.3 s CPU per song, 1.64 h CPU for the library, about 1 h wall.
  - Both give the same output (cosine 0.9999998).
- **CLAP CPU.** 9 chunks of 10 s per song, run at batch 1.
  - Clean 20-song sample: 10.7 s CPU and 6.3 s wall per song.
  - Full library: 3.86 h CPU, 10.2 s per song.
- **Durations.** Song length comes from packet timestamps, not from container
  metadata. VBR mp3s without a Xing header overstate their length (one file
  claims 369 s and holds 189 s), which placed windows past the end of the
  audio.
