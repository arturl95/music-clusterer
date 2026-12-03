# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#     "torch==2.2.2",
#     "transformers==4.46.3",
#     "numpy<2",
#     "onnx==1.23.2",
#     "mutagen",
#     "onnxruntime==1.23.2",
# ]
# ///
"""Export the LAION CLAP music checkpoint to ONNX for mc.embed.ClapEmbedder.

torch wheels for Intel macOS stop at 2.2.2, which needs numpy<2, so the export
runs in its own environment:  uv run --script scripts/export_clap_onnx.py

Writes data/models/larger_clap_music/{audio.onnx, text.onnx, tokenizer.json,
export.json} and fails unless the ONNX outputs and mc.embed.clap_features match
the PyTorch model and transformers' ClapFeatureExtractor.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import ClapFeatureExtractor, ClapModel, ClapProcessor

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from mc.embed import CLAP_DIR, clap_features  # noqa: E402

CHECKPOINT = "laion/larger_clap_music"
REVISION = "a0b4534a14f58e20944452dff00a22a06ce629d1"
FEATURE_TOL = 1e-3   # dB
EMBED_TOL = 1e-4     # cosine distance
MAX_PHRASE_COS = 0.9


class AudioTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_features):
        return self.model.get_audio_features(input_features=input_features)


class TextTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return float(np.max(1.0 - np.sum(a * b, axis=-1)))


def main() -> None:
    CLAP_DIR.mkdir(parents=True, exist_ok=True)
    # Eager attention: the SDPA text path does not export to a matching ONNX graph.
    model = ClapModel.from_pretrained(CHECKPOINT, revision=REVISION, attn_implementation="eager").eval()
    processor = ClapProcessor.from_pretrained(CHECKPOINT, revision=REVISION)
    fe: ClapFeatureExtractor = processor.feature_extractor
    if fe.truncation != "rand_trunc" or fe.padding != "repeatpad":
        raise SystemExit(f"unexpected feature extractor settings: {fe.truncation}, {fe.padding}")

    rng = np.random.default_rng(0)
    full = rng.normal(scale=0.1, size=480000).astype(np.float32)
    short = rng.normal(scale=0.1, size=123457).astype(np.float32)
    ref = fe([full, short], sampling_rate=48000, return_tensors="np")["input_features"]
    mine = np.stack([clap_features(full), clap_features(short)])
    feat_err = float(np.max(np.abs(ref - mine)))
    if feat_err > FEATURE_TOL:
        raise SystemExit(f"mc.embed.clap_features differs from ClapFeatureExtractor by {feat_err} dB")

    audio_path = CLAP_DIR / "audio.onnx"
    text_path = CLAP_DIR / "text.onnx"
    tok = processor.tokenizer(["rain on a tin roof", "an empty highway after midnight"],
                              padding=True, return_tensors="pt")
    # References are computed before export; tracing must not be able to touch them.
    with torch.no_grad():
        torch_audio = AudioTower(model)(torch.from_numpy(ref)).numpy()
        torch_text = TextTower(model)(tok["input_ids"], tok["attention_mask"]).numpy()
    # Two unrelated phrases must not map to the same text vector.
    phrase_cos = 1.0 - _cos_dist(torch_text[:1], torch_text[1:2])
    if phrase_cos > MAX_PHRASE_COS:
        raise SystemExit(f"{CHECKPOINT} text tower is collapsed: unrelated phrases have cosine {phrase_cos:.3f}")
    with torch.no_grad():
        torch.onnx.export(
            AudioTower(model), (torch.from_numpy(ref),), str(audio_path),
            input_names=["input_features"], output_names=["audio_embeds"],
            dynamic_axes={"input_features": {0: "batch"}, "audio_embeds": {0: "batch"}},
            opset_version=17,
        )
        torch.onnx.export(
            TextTower(model), (tok["input_ids"], tok["attention_mask"]), str(text_path),
            input_names=["input_ids", "attention_mask"], output_names=["text_embeds"],
            dynamic_axes={"input_ids": {0: "batch", 1: "tokens"},
                          "attention_mask": {0: "batch", 1: "tokens"},
                          "text_embeds": {0: "batch"}},
            opset_version=17,
        )

    audio_sess = ort.InferenceSession(str(audio_path), providers=["CPUExecutionProvider"])
    text_sess = ort.InferenceSession(str(text_path), providers=["CPUExecutionProvider"])
    (onnx_audio,) = audio_sess.run(None, {"input_features": mine})
    (onnx_text,) = text_sess.run(None, {"input_ids": tok["input_ids"].numpy(),
                                        "attention_mask": tok["attention_mask"].numpy()})
    # The runtime batch differs from the traced batch of 2; check 1 and 3 as well.
    (onnx_one,) = audio_sess.run(None, {"input_features": mine[:1]})
    (onnx_three,) = audio_sess.run(None, {"input_features": np.concatenate([mine, mine[:1]])})
    audio_err = max(_cos_dist(torch_audio, onnx_audio), _cos_dist(torch_audio[:1], onnx_one),
                    _cos_dist(np.concatenate([torch_audio, torch_audio[:1]]), onnx_three))
    text_err = _cos_dist(torch_text, onnx_text)
    if audio_err > EMBED_TOL or text_err > EMBED_TOL:
        raise SystemExit(f"ONNX output differs from PyTorch: audio {audio_err}, text {text_err}")

    processor.tokenizer.backend_tokenizer.save(str(CLAP_DIR / "tokenizer.json"))
    report = {
        "checkpoint": CHECKPOINT,
        "revision": REVISION,
        "torch": torch.__version__,
        "max_feature_error_db": feat_err,
        "max_audio_cosine_distance": audio_err,
        "max_text_cosine_distance": text_err,
        "sha256": {p.name: _sha256(p) for p in (audio_path, text_path, CLAP_DIR / "tokenizer.json")},
    }
    (CLAP_DIR / "export.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
