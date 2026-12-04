# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#     "torch==2.2.2",
#     "torchvision==0.17.2",
#     "laion-clap==1.1.7",
#     "transformers==4.46.3",
#     "numba==0.60.0",
#     "llvmlite==0.43.0",
#     "numpy<2",
#     "onnx==1.23.2",
#     "onnxruntime==1.23.2",
#     "tokenizers==0.20.3",
#     "mutagen",
# ]
# ///
"""Export the original LAION CLAP music checkpoint to ONNX for mc.embed.ClapEmbedder.

    uv run --script scripts/export_clap_onnx.py --checkpoint PATH/music_audioset_epoch_15_esc_90.14.pt

The checkpoint comes from CHECKPOINT_URL and is verified against CHECKPOINT_SHA256.
torch wheels for Intel macOS stop at 2.2.2 (numpy<2), so the export runs in its
own environment; the project only needs onnxruntime and tokenizers.

The Hugging Face conversion laion/larger_clap_music is not used: its text tower
maps unrelated phrases to the same vector and its audio vectors do not match
this checkpoint.

Writes data/models/clap_music/{audio.onnx, text.onnx, tokenizer.json, export.json}.
Fails unless the ONNX graphs reproduce laion_clap's own get_audio_embedding_from_data
and get_text_embedding, and unless unrelated phrases get distinct text vectors.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from mc.embed import CLAP_CHUNK, CLAP_DIR, clap_input, clap_tokens  # noqa: E402

CHECKPOINT_URL = ("https://huggingface.co/lukewys/laion_clap/resolve/"
                  "b3708341862f581175dba5c356a4ebf74a9b6651/music_audioset_epoch_15_esc_90.14.pt")
CHECKPOINT_SHA256 = "fae3e9c087f2909c28a09dc31c8dfcdacbc42ba44c70e972b58c1bd1caf6dedd"
EMBED_TOL = 1e-4      # cosine distance
MAX_PHRASE_COS = 0.9  # unrelated phrases must be further apart than this
PHRASES = ["rain on a tin roof", "an empty highway after midnight",
           "calm ambient piano music", "aggressive heavy metal with distorted guitars"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return float(np.max(1.0 - np.sum(a * b, axis=-1)))


def _load(checkpoint: Path):
    import laion_clap
    import laion_clap.clap_module.model as clap_model
    from transformers import RobertaModel

    class EagerRoberta(RobertaModel):
        """RoBERTa with eager attention: the SDPA path does not export to a matching graph."""

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return RobertaModel.from_pretrained(*args, attn_implementation="eager", **kwargs)

    clap_model.RobertaModel = EagerRoberta
    module = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
    module.load_ckpt(str(checkpoint), verbose=False)
    module.model.eval()
    return module


class AudioTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, waveform):
        out = self.model.encode_audio({"waveform": waveform}, device=waveform.device)["embedding"]
        return torch.nn.functional.normalize(self.model.audio_projection(out), dim=-1)


class TextTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model.get_text_embedding({"input_ids": input_ids, "attention_mask": attention_mask})


def main() -> None:
    from transformers import RobertaTokenizerFast

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True, help=f"downloaded from {CHECKPOINT_URL}")
    args = ap.parse_args()
    digest = _sha256(args.checkpoint)
    if digest != CHECKPOINT_SHA256:
        raise SystemExit(f"{args.checkpoint}: sha256 {digest}, expected {CHECKPOINT_SHA256}")

    module = _load(args.checkpoint)
    model = module.model
    CLAP_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = CLAP_DIR / "tokenizer.json"
    RobertaTokenizerFast.from_pretrained("roberta-base").backend_tokenizer.save(str(tok_path))
    tokenizer = Tokenizer.from_file(str(tok_path))

    # Reference outputs from laion_clap's own API, computed before any export.
    rng = np.random.default_rng(0)
    full = rng.normal(scale=0.1, size=CLAP_CHUNK).astype(np.float32)
    short = rng.normal(scale=0.1, size=123457).astype(np.float32)
    with torch.no_grad():
        ref_audio = np.stack([module.get_audio_embedding_from_data(x=[a])[0] for a in (full, short)])
        ref_text = module.get_text_embedding(PHRASES)
        hf_tok = module.tokenizer(PHRASES)
    ids, mask = clap_tokens(tokenizer, PHRASES)
    if not (np.array_equal(ids, hf_tok["input_ids"].numpy())
            and np.array_equal(mask, hf_tok["attention_mask"].numpy())):
        raise SystemExit("mc.embed.clap_tokens differs from laion_clap's RoBERTa tokenisation")

    sims = ref_text @ ref_text.T
    off_diag = sims[~np.eye(len(PHRASES), dtype=bool)]
    if off_diag.max() > MAX_PHRASE_COS:
        raise SystemExit(f"text tower is collapsed: unrelated phrases reach cosine {off_diag.max():.3f}")

    inputs = np.stack([clap_input(full), clap_input(short)])
    audio_path = CLAP_DIR / "audio.onnx"
    text_path = CLAP_DIR / "text.onnx"
    with torch.no_grad():
        # Batch size is fixed at 1: HTSAT's window_reverse casts the batch size to a
        # Python int, so a traced graph only reproduces the batch it was traced with.
        torch.onnx.export(
            AudioTower(model), (torch.from_numpy(inputs[:1]),), str(audio_path),
            input_names=["waveform"], output_names=["audio_embeds"],
            opset_version=17,
        )
        torch.onnx.export(
            TextTower(model), (torch.from_numpy(ids), torch.from_numpy(mask)), str(text_path),
            input_names=["input_ids", "attention_mask"], output_names=["text_embeds"],
            dynamic_axes={"input_ids": {0: "batch"}, "attention_mask": {0: "batch"},
                          "text_embeds": {0: "batch"}},
            opset_version=17,
        )

    audio_sess = ort.InferenceSession(str(audio_path), providers=["CPUExecutionProvider"])
    text_sess = ort.InferenceSession(str(text_path), providers=["CPUExecutionProvider"])
    onnx_audio = np.concatenate([audio_sess.run(None, {"waveform": inputs[i:i + 1]})[0]
                                 for i in range(len(inputs))])
    (t,) = text_sess.run(None, {"input_ids": ids, "attention_mask": mask})
    (t1,) = text_sess.run(None, {"input_ids": ids[:1], "attention_mask": mask[:1]})
    audio_err = _cos_dist(ref_audio, onnx_audio)
    text_err = max(_cos_dist(ref_text, t), _cos_dist(ref_text[:1], t1))
    if audio_err > EMBED_TOL or text_err > EMBED_TOL:
        raise SystemExit(f"ONNX output differs from laion_clap: audio {audio_err}, text {text_err}")

    report = {
        "checkpoint": CHECKPOINT_URL,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "torch": torch.__version__,
        "max_audio_cosine_distance": audio_err,
        "max_text_cosine_distance": text_err,
        "phrase_cosines": np.round(sims, 3).tolist(),
        "sha256": {p.name: _sha256(p) for p in (audio_path, text_path, tok_path)},
    }
    (CLAP_DIR / "export.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
