import numpy as np
import pytest

from mc.embed import (CLAP_CHUNK, clap_features, clap_mel_filters, descriptor_dict,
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


def test_phrase_fn_none_without_text_tower():
    assert phrase_fn_for(FakeEmbedder()) is None


def test_unknown_model():
    with pytest.raises(KeyError, match="unknown embedding model"):
        get_embedder("nope")


def test_clap_features_shape_and_repeat_padding():
    rng = np.random.default_rng(0)
    full = rng.normal(size=CLAP_CHUNK).astype(np.float32)
    assert clap_features(full).shape == (1, 1001, 64)
    half = full[: CLAP_CHUNK // 2]
    # A 5 s chunk is repeated to 10 s, so it equals the features of the tiled signal.
    assert np.allclose(clap_features(half), clap_features(np.tile(half, 2)))


def test_clap_features_rejects_long_chunk():
    with pytest.raises(ValueError, match="longer than 10 s"):
        clap_features(np.zeros(CLAP_CHUNK + 1))


def test_clap_mel_filters_shape():
    f = clap_mel_filters()
    assert f.shape == (513, 64)
    assert (f >= 0).all() and (f.sum(axis=0) > 0).all()
