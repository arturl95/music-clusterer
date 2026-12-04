"""Audio embedders. Every embedder turns the decoded windows of one song into an
Embedding (see docs/model-choice.md for which field lives in which space).

Model files live in data/models (git-ignored):
- effnet: Essentia Discogs-EffNet + MTG-Jamendo mood/theme head, downloaded
  from essentia.upf.edu (see MODEL_URLS).
- clap: LAION CLAP music checkpoint (music_audioset_epoch_15_esc_90.14.pt),
  exported to ONNX by scripts/export_clap_onnx.py.
"""

import json
from typing import Callable, Protocol

import numpy as np

from mc.config import DATA_DIR
from mc.store import Embedding

MODELS_DIR = DATA_DIR / "models"
N_TAGS = 5

EFFNET_ONNX = "discogs-effnet-bsdynamic-1.onnx"
MOODTHEME_GRAPH = "mtg_jamendo_moodtheme-discogs-effnet-1.pb"
MOODTHEME_META = "mtg_jamendo_moodtheme-discogs-effnet-1.json"
MODEL_URLS = {
    EFFNET_ONNX: "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx",
    MOODTHEME_GRAPH: "https://essentia.upf.edu/models/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.pb",
    MOODTHEME_META: "https://essentia.upf.edu/models/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.json",
}
CLAP_DIR = MODELS_DIR / "clap_music"

DEFAULT_MODEL = "clap"


class Embedder(Protocol):
    name: str
    sr: int
    tag_names: list[str]

    def embed(self, windows: list[np.ndarray], middle: np.ndarray) -> Embedding: ...


def _require(path):
    if not path.exists():
        raise FileNotFoundError(f"model file missing: {path}")
    return path


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-length embedding")
    return v / n


def _essentia():
    import essentia

    essentia.log.warningActive = False
    essentia.log.infoActive = False
    import essentia.standard as es

    return es


def audio_descriptors(windows: list[np.ndarray], sr: int) -> dict:
    """Tempo (BPM), key, mode and RMS energy over all windows together."""
    es = _essentia()
    audio = np.ascontiguousarray(np.concatenate(windows), dtype=np.float32)
    tempo = float(es.PercivalBpmEstimator(sampleRate=sr)(audio))
    key, scale, _strength = es.KeyExtractor(sampleRate=sr, profileType="edma")(audio)
    if scale not in ("major", "minor"):
        raise ValueError(f"unexpected key scale {scale!r}")
    energy = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return {"tempo": tempo, "key": key, "mode": scale, "energy": energy}


# Discogs-EffNet front end, as in Essentia's TensorflowPredictEffnetDiscogs:
# 512-sample frames, hop 256, 96-band log-mel, patches of 128 frames, hop 62.
EFFNET_FRAME = 512
EFFNET_HOP = 256
EFFNET_PATCH = 128
EFFNET_PATCH_HOP = 62


class EffnetEmbedder:
    """Discogs-EffNet (style) with the MTG-Jamendo mood/theme head (mood).

    The EffNet body runs as ONNX on one batch of all patches (about 7x less CPU
    than Essentia's fixed batch-64 TensorFlow graph, same output to 1e-6 cosine);
    the small mood/theme head runs in TensorFlow because its 512-d hidden layer
    is only exposed by the TensorFlow graph."""

    name = "effnet"
    sr = 16000

    def __init__(self):
        import onnxruntime as ort

        es = _essentia()
        head = str(_require(MODELS_DIR / MOODTHEME_GRAPH))
        meta = json.loads(_require(MODELS_DIR / MOODTHEME_META).read_text(encoding="utf-8"))
        self.tag_names: list[str] = list(meta["classes"])
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self._effnet = ort.InferenceSession(str(_require(MODELS_DIR / EFFNET_ONNX)), opts,
                                            providers=["CPUExecutionProvider"])
        self._mel = es.TensorflowInputMusiCNN()
        self._es = es
        self._probs = es.TensorflowPredict2D(graphFilename=head, output="model/Sigmoid")
        self._hidden = es.TensorflowPredict2D(graphFilename=head, output="model/dense/BiasAdd")

    def mel_patches(self, audio: np.ndarray) -> np.ndarray:
        """(n_patches, 128, 96) log-mel patches of one window."""
        cutter = self._es.FrameCutter(frameSize=EFFNET_FRAME, hopSize=EFFNET_HOP)
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        frames = []
        while True:
            frame = cutter(audio)
            if not len(frame):
                break
            frames.append(self._mel(frame))
        if len(frames) < EFFNET_PATCH:
            raise ValueError(f"window too short for one EffNet patch ({len(frames)} frames, need {EFFNET_PATCH})")
        mel = np.asarray(frames, dtype=np.float32)
        n = 1 + (len(mel) - EFFNET_PATCH) // EFFNET_PATCH_HOP
        return np.stack([mel[i * EFFNET_PATCH_HOP:i * EFFNET_PATCH_HOP + EFFNET_PATCH] for i in range(n)])

    def embed(self, windows: list[np.ndarray], middle: np.ndarray) -> Embedding:
        per_window = [self.mel_patches(w) for w in windows]
        mid_idx = next((i for i, w in enumerate(windows) if np.array_equal(w, middle)), None)
        batches = per_window if mid_idx is not None else per_window + [self.mel_patches(middle)]
        _act, emb = self._effnet.run(None, {"melspectrogram": np.concatenate(batches)})
        bounds = np.cumsum([0] + [len(b) for b in batches])
        parts = [emb[bounds[i]:bounds[i + 1]] for i in range(len(batches))]
        patches = np.concatenate(parts[:len(windows)])
        middle_patches = parts[mid_idx if mid_idx is not None else len(windows)]
        probs = np.asarray(self._probs(patches)).mean(axis=0)
        descriptors = audio_descriptors(windows, self.sr)
        descriptors["tag_probs"] = [float(p) for p in probs]
        return Embedding(
            style=patches.mean(axis=0).astype(np.float32),
            mood=np.asarray(self._hidden(patches)).mean(axis=0).astype(np.float32),
            middle=middle_patches.mean(axis=0).astype(np.float32),
            descriptors=descriptors,
        )


# --- CLAP input: 10 s mono chunks at 48 kHz, prepared as laion_clap's
# get_audio_embedding_from_data does (int16 quantisation, "repeatpad" filling).
# The log-mel front end is inside the exported ONNX graph. ---
CLAP_SR = 48000
CLAP_CHUNK = 10 * CLAP_SR
CLAP_TEXT_LEN = 77


def clap_input(chunk: np.ndarray) -> np.ndarray:
    """(480000,) float32 model input for one chunk of at most 10 s at 48 kHz."""
    x = np.asarray(chunk, dtype=np.float32)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"expected a non-empty mono chunk, got shape {x.shape}")
    if x.size > CLAP_CHUNK:
        raise ValueError(f"chunk longer than 10 s: {x.size} samples")
    x = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    x = (x / 32767.0).astype(np.float32)
    if x.size < CLAP_CHUNK:
        x = np.tile(x, CLAP_CHUNK // x.size)
        x = np.pad(x, (0, CLAP_CHUNK - x.size))
    return x


def clap_tokens(tokenizer, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """RoBERTa ids and attention mask, padded/truncated to 77 tokens like laion_clap."""
    pad = tokenizer.token_to_id("<pad>")
    if pad is None:
        raise ValueError("tokenizer has no <pad> token")
    ids = np.full((len(texts), CLAP_TEXT_LEN), pad, dtype=np.int64)
    mask = np.zeros((len(texts), CLAP_TEXT_LEN), dtype=np.int64)
    for i, enc in enumerate(tokenizer.encode_batch(texts)):
        toks = enc.ids
        if len(toks) > CLAP_TEXT_LEN:
            raise ValueError(f"text longer than {CLAP_TEXT_LEN} tokens: {texts[i]!r}")
        ids[i, :len(toks)] = toks
        mask[i, :len(toks)] = 1
    return ids, mask


def _chunks(window: np.ndarray) -> list[np.ndarray]:
    return [window[i:i + CLAP_CHUNK] for i in range(0, len(window), CLAP_CHUNK)]


class ClapEmbedder:
    """LAION CLAP music checkpoint. One joint audio-text space: style, mood and
    middle are all CLAP audio embeddings, so text phrases can be scored against them."""

    name = "clap"
    sr = CLAP_SR
    tag_names: list[str] = []

    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self._audio = ort.InferenceSession(str(_require(CLAP_DIR / "audio.onnx")), opts,
                                           providers=["CPUExecutionProvider"])
        self._text = ort.InferenceSession(str(_require(CLAP_DIR / "text.onnx")), opts,
                                          providers=["CPUExecutionProvider"])
        self._tokenizer = Tokenizer.from_file(str(_require(CLAP_DIR / "tokenizer.json")))

    def audio_vectors(self, chunks: list[np.ndarray]) -> np.ndarray:
        """Unit CLAP audio embedding per chunk, shape (n, 512)."""
        # The exported audio graph has a fixed batch size of 1.
        return np.stack([_unit(self._audio.run(None, {"waveform": clap_input(c)[None, :]})[0][0])
                         for c in chunks])

    def text_vectors(self, texts: list[str]) -> np.ndarray:
        """Unit CLAP text embedding per text, shape (n, 512)."""
        ids, mask = clap_tokens(self._tokenizer, texts)
        (out,) = self._text.run(None, {"input_ids": ids, "attention_mask": mask})
        return np.stack([_unit(v) for v in out])

    def embed(self, windows: list[np.ndarray], middle: np.ndarray) -> Embedding:
        per_window = [_chunks(w) for w in windows]
        flat = [c for cs in per_window for c in cs]
        vecs = self.audio_vectors(flat)
        bounds = np.cumsum([0] + [len(cs) for cs in per_window])
        win_vecs = [vecs[bounds[i]:bounds[i + 1]] for i in range(len(windows))]
        reuse = next((v for w, v in zip(windows, win_vecs) if np.array_equal(w, middle)), None)
        middle_vecs = reuse if reuse is not None else self.audio_vectors(_chunks(middle))
        song = _unit(vecs.mean(axis=0)).astype(np.float32)
        descriptors = audio_descriptors(windows, self.sr)
        descriptors["tag_probs"] = []
        return Embedding(style=song, mood=song.copy(),
                         middle=_unit(middle_vecs.mean(axis=0)).astype(np.float32),
                         descriptors=descriptors)


EMBEDDERS: dict[str, Callable[[], Embedder]] = {
    "effnet": EffnetEmbedder,
    "clap": ClapEmbedder,
}


def get_embedder(name: str) -> Embedder:
    if name not in EMBEDDERS:
        raise KeyError(f"unknown embedding model {name!r}; known: {sorted(EMBEDDERS)}")
    return EMBEDDERS[name]()


def descriptor_dict(emb: Embedding, embedder: Embedder) -> dict:
    """{"tempo", "mode", "energy", "tags"}; tags are the top mood/theme tags of
    the model's head, [] for a model without one."""
    d = emb.descriptors
    probs = d["tag_probs"]
    if len(probs) != len(embedder.tag_names):
        raise ValueError(f"{len(probs)} tag probabilities but model {embedder.name!r} "
                         f"has {len(embedder.tag_names)} tags")
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], embedder.tag_names[i]))
    return {
        "tempo": float(d["tempo"]),
        "mode": d["mode"],
        "energy": float(d["energy"]),
        "tags": [embedder.tag_names[i] for i in order[:N_TAGS]],
    }


def phrase_fn_for(embedder: Embedder, library: dict[str, np.ndarray]
                  ) -> Callable[[np.ndarray], list[tuple[str, float]]]:
    """Score mc.discover.ATMOSPHERE_PHRASES against a centroid of CLAP audio
    vectors (the `mood` field of a CLAP embedding). Raises for any other model:
    phrase scoring needs CLAP's text tower.

    `library` holds the CLAP `mood` vector of every library song. Each phrase's
    cosine is standardised against its cosines to those songs: raw CLAP
    text-audio cosines carry a per-phrase offset, so without this the same few
    phrases top every group."""
    if not isinstance(embedder, ClapEmbedder):
        raise ValueError(f"phrase scoring needs the CLAP model (it has a text tower); "
                         f"got {embedder.name!r}")
    from mc.discover import ATMOSPHERE_PHRASES

    if len(library) < 2:
        raise ValueError(f"phrase scoring needs the library's CLAP vectors, got {len(library)}")
    phrases = list(ATMOSPHERE_PHRASES)
    text = embedder.text_vectors(phrases)
    lib = np.stack([_unit(v) for v in library.values()])
    if lib.shape[1] != text.shape[1]:
        raise ValueError(f"library vectors have {lib.shape[1]} dims, CLAP text has {text.shape[1]}")
    lib_sims = lib @ text.T
    mean, std = lib_sims.mean(axis=0), lib_sims.std(axis=0)
    if (std == 0).any():
        raise ValueError("a phrase has identical cosine to every library song")

    def score(centroid: np.ndarray) -> list[tuple[str, float]]:
        c = np.asarray(centroid, dtype=np.float64)
        if c.shape != (text.shape[1],):
            raise ValueError(f"centroid shape {c.shape} is not a CLAP audio vector ({text.shape[1]},)")
        z = (text @ _unit(c) - mean) / std
        return [(p, float(v)) for p, v in zip(phrases, z)]

    return score
