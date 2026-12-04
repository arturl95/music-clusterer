import numpy as np
import pytest

from mc.embed import (CLAP_CHUNK, CLAP_TEXT_LEN, clap_input, clap_tokens, descriptor_dict,
                      get_embedder, phrase_fn_for)
from mc.store import Embedding


class FakeEmbedder:
    name = "fake"
    sr = 16000
    tag_names = ["calm", "dark", "epic", "fun", "sad", "space"]


def _emb(tag_probs):
    v = np.ones(4, dtype=np.float32)
    return Embedding(v, v, v, {"tempo": 120.0, "key": "A", "mode": "minor",
                               "energy": 0.2, "tag_probs": tag_probs})


def test_descriptor_dict_shape_and_top_tags():
    d = descriptor_dict(_emb([0.1, 0.9, 0.5, 0.3, 0.8, 0.7]), FakeEmbedder())
    assert d == {"tempo": 120.0, "mode": "minor", "energy": 0.2,
                 "tags": ["dark", "sad", "space", "epic", "fun"]}


def test_descriptor_dict_no_head_gives_no_tags():
    fake = FakeEmbedder()
    fake.tag_names = []
    assert descriptor_dict(_emb([]), fake)["tags"] == []


def test_descriptor_dict_rejects_mismatched_tags():
    with pytest.raises(ValueError, match="tag probabilities"):
        descriptor_dict(_emb([0.5]), FakeEmbedder())


def test_phrase_fn_raises_without_text_tower():
    with pytest.raises(ValueError, match="needs the CLAP model"):
        phrase_fn_for(FakeEmbedder(), {"a": np.ones(4), "b": np.ones(4)})


def test_phrase_fn_standardises_against_library():
    from mc.discover import ATMOSPHERE_PHRASES
    from mc.embed import ClapEmbedder

    n = len(ATMOSPHERE_PHRASES)
    fake = ClapEmbedder.__new__(ClapEmbedder)
    # Phrase i points along axis i; every phrase also shares axis n, which gives
    # all of them a large common offset against any audio vector.
    text = np.zeros((n, n + 1))
    text[np.arange(n), np.arange(n)] = 1.0
    text[:, n] = 3.0
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    fake.text_vectors = lambda phrases: text
    rng = np.random.default_rng(0)
    library = {f"s{i}": np.abs(rng.normal(size=n + 1)) + np.eye(n + 1)[n] * 5 for i in range(200)}
    fn = phrase_fn_for(fake, library)
    centroid = np.eye(n + 1)[n] * 5 + np.eye(n + 1)[7]
    scored = dict(fn(centroid))
    assert set(scored) == set(ATMOSPHERE_PHRASES)
    assert max(scored, key=scored.get) == ATMOSPHERE_PHRASES[7]


def test_phrase_fn_rejects_empty_library():
    from mc.embed import ClapEmbedder

    fake = ClapEmbedder.__new__(ClapEmbedder)
    with pytest.raises(ValueError, match="library"):
        phrase_fn_for(fake, {})


def test_unknown_model():
    with pytest.raises(KeyError, match="unknown embedding model"):
        get_embedder("nope")


def test_clap_input_quantises_and_repeat_pads():
    x = np.array([0.5, -2.0, 0.25], dtype=np.float32)
    out = clap_input(x)
    assert out.shape == (CLAP_CHUNK,) and out.dtype == np.float32
    q = (np.array([16383, -32767, 8191]) / 32767.0).astype(np.float32)
    n = CLAP_CHUNK // 3
    assert np.array_equal(out[:3 * n], np.tile(q, n))
    assert not out[3 * n:].any()


def test_clap_input_rejects_long_chunk():
    with pytest.raises(ValueError, match="longer than 10 s"):
        clap_input(np.zeros(CLAP_CHUNK + 1))


class FakeTokenizer:
    def token_to_id(self, tok):
        return 1 if tok == "<pad>" else None

    def encode_batch(self, texts):
        class E:
            def __init__(self, ids):
                self.ids = ids
        return [E([0] + [5] * len(t.split()) + [2]) for t in texts]


def test_clap_tokens_pad_to_77():
    ids, mask = clap_tokens(FakeTokenizer(), ["a b", "c"])
    assert ids.shape == mask.shape == (2, CLAP_TEXT_LEN)
    assert ids[0, :4].tolist() == [0, 5, 5, 2] and (ids[0, 4:] == 1).all()
    assert mask[1].sum() == 3
