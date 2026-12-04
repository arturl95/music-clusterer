import subprocess
import unicodedata

import numpy as np
import pytest

from mc import cli, config, library
from mc.analyze import analyze, pipeline_stamp
from mc.store import Embedding, StampError, Store


class FakeEmbedder:
    name = "fake"
    sr = 16000
    tag_names: list[str] = []

    def __init__(self):
        self.calls = []

    def embed(self, windows, middle):
        assert len(windows) == 3
        assert np.array_equal(windows[1], middle)
        self.calls.append(len(windows[0]))
        v = np.ones(4, dtype=np.float32)
        return Embedding(v, v, v, {"tempo": 100.0, "key": "C", "mode": "major", "energy": 0.1, "tag_probs": []})


def sine(path, seconds=3):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                    "-y", str(path)], check=True)


@pytest.fixture
def lib(tmp_path):
    d = tmp_path / "lib"
    d.mkdir()
    for n in ("a.wav", "b.wav"):
        sine(d / n)
    return d


def test_analyze_incremental(lib, tmp_path):
    emb = FakeEmbedder()
    with Store(tmp_path / "s.db") as store:
        first = analyze(lib, store, emb, set())
        assert (first.new, first.cached, first.failed) == (2, 0, {})
        second = analyze(lib, store, emb, set())
        assert (second.new, second.cached, second.failed) == (0, 2, {})
    assert len(emb.calls) == 2


def test_analyze_decode_failure_reported(lib, tmp_path):
    (lib / "bad.mp3").write_bytes(b"not audio" * 500)
    with Store(tmp_path / "s.db") as store:
        report = analyze(lib, store, FakeEmbedder(), set())
        assert report.new == 2
        assert list(report.failed) == ["bad.mp3"]
        assert "bad.mp3" in report.failed["bad.mp3"]
        assert set(store.all("fake")) == {"a.wav", "b.wav"}


def test_analyze_never_opens_dataless(lib, tmp_path, monkeypatch):
    import mc.analyze as analyze_mod

    monkeypatch.setattr(library, "is_dataless", lambda p: p.name == "b.wav")
    opened = []
    real = analyze_mod.decode_windows
    monkeypatch.setattr(analyze_mod, "decode_windows", lambda p, *a: opened.append(p.name) or real(p, *a))
    with Store(tmp_path / "s.db") as store:
        report = analyze(lib, store, FakeEmbedder(), set())
    assert report.scan.dataless == ["b.wav"]
    assert opened == ["a.wav"]


def test_analyze_keys_are_nfc(tmp_path):
    d = tmp_path / "lib"
    d.mkdir()
    sine(d / unicodedata.normalize("NFD", "Café.wav"))
    with Store(tmp_path / "s.db") as store:
        analyze(d, store, FakeEmbedder(), set())
        assert list(store.all("fake")) == [unicodedata.normalize("NFC", "Café.wav")]


def _config(monkeypatch, tmp_path, lib):
    ignore = tmp_path / "ignore.txt"
    ignore.write_text("")
    moods = tmp_path / "moods.yaml"
    moods.write_text("- name: A\n  seeds:\n    - a.wav\n")
    monkeypatch.setattr(config, "LIBRARY", lib)
    monkeypatch.setattr(config, "IGNORE_FILE", ignore)
    monkeypatch.setattr(config, "MOODS_FILE", moods)
    monkeypatch.setattr(config, "EMBEDDINGS_DB", tmp_path / "s.db")
    monkeypatch.setattr(cli, "DEFAULT_MODEL", "fake")
    monkeypatch.setitem(cli.EMBEDDERS, "fake", FakeEmbedder)


def test_load_analysis_requires_analyze(lib, tmp_path, monkeypatch):
    _config(monkeypatch, tmp_path, lib)
    with pytest.raises(RuntimeError, match="run `mc analyze`"):
        cli._load_analysis(FakeEmbedder())


def test_load_analysis_after_analyze(lib, tmp_path, monkeypatch):
    _config(monkeypatch, tmp_path, lib)
    emb = FakeEmbedder()
    with Store(config.EMBEDDINGS_DB, pipeline_stamp(emb)) as store:
        analyze(lib, store, emb, set())
    embs, descriptors, moods = cli._load_analysis(emb)
    assert set(embs) == {"a.wav", "b.wav"} == set(descriptors)
    assert descriptors["a.wav"]["tags"] == [] and moods[0].seeds == ["a.wav"]


def test_cli_analyze_exit_codes(lib, tmp_path, monkeypatch, capsys):
    _config(monkeypatch, tmp_path, lib)
    monkeypatch.setattr(cli, "get_embedder", lambda name: FakeEmbedder())
    with pytest.raises(SystemExit) as e:
        cli.main(["analyze"])
    assert e.value.code == 0
    (lib / "bad.mp3").write_bytes(b"not audio" * 500)
    with pytest.raises(SystemExit) as e:
        cli.main(["analyze"])
    assert e.value.code == 1
    assert "failed: bad.mp3" in capsys.readouterr().out


def test_stamped_store_hits_cache_when_stamp_matches(lib, tmp_path):
    emb = FakeEmbedder()
    stamp = pipeline_stamp(emb)
    with Store(tmp_path / "s.db", stamp) as store:
        assert analyze(lib, store, emb, set()).new == 2
    with Store(tmp_path / "s.db", stamp) as store:
        report = analyze(lib, store, emb, set())
    assert (report.new, report.cached) == (0, 2)


def test_stamp_mismatch_raises_and_does_not_reembed(lib, tmp_path):
    emb = FakeEmbedder()
    with Store(tmp_path / "s.db", pipeline_stamp(emb)) as store:
        analyze(lib, store, emb, set())
    other = FakeEmbedder()
    other.sr = 22050
    with pytest.raises(StampError, match="pipeline"):
        Store(tmp_path / "s.db", pipeline_stamp(other))
    assert len(emb.calls) == 2


def test_unstamped_store_with_rows_raises(lib, tmp_path):
    emb = FakeEmbedder()
    with Store(tmp_path / "s.db") as store:
        analyze(lib, store, emb, set())
    with pytest.raises(StampError, match="no pipeline stamp"):
        Store(tmp_path / "s.db", pipeline_stamp(emb))
