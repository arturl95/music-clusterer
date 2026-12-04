import pytest

from mc import cli, config, library


def make(tmp_path, name, data=b"x" * 10):
    p = tmp_path / name
    p.write_bytes(data)
    return p


@pytest.fixture
def fake_dataless(monkeypatch):
    names = set()
    monkeypatch.setattr(library, "is_dataless", lambda p: p.name in names)
    return names


def test_scan_top_level_audio_only(tmp_path, fake_dataless, monkeypatch):
    monkeypatch.setattr(library, "_read_tags", lambda p: ("A", "T"))
    for ext in ["mp3", "m4a", "flac", "wma", "ogg", "opus", "wav", "aac"]:
        make(tmp_path, f"a.{ext}")
    make(tmp_path, "notes.txt")
    make(tmp_path, "cover.jpg")
    sub = tmp_path / "sub"
    sub.mkdir()
    make(sub, "deep.mp3")
    res = library.scan(tmp_path, set())
    assert sorted(t.filename for t in res.tracks) == sorted(
        f"a.{e}" for e in ["mp3", "m4a", "flac", "wma", "ogg", "opus", "wav", "aac"]
    )


def run_cli(monkeypatch, tmp_path, ignore_lines, capsys):
    ign = tmp_path.parent / (tmp_path.name + "-ignore.txt")
    ign.write_text("".join(l + "\n" for l in ignore_lines), encoding="utf-8")
    monkeypatch.setattr(config, "LIBRARY", tmp_path)
    monkeypatch.setattr(config, "IGNORE_FILE", ign)
    with pytest.raises(SystemExit) as e:
        cli.main(["scan"])
    return e.value.code, capsys.readouterr().out


def test_scan_dataless_not_ignored_fails(tmp_path, fake_dataless, monkeypatch, capsys):
    make(tmp_path, "cloud.m4a")
    fake_dataless.add("cloud.m4a")
    code, out = run_cli(monkeypatch, tmp_path, [], capsys)
    assert code == 1
    assert "cloud.m4a" in out


def test_scan_dataless_ignored_ok(tmp_path, fake_dataless, monkeypatch, capsys):
    make(tmp_path, "cloud.m4a")
    fake_dataless.add("cloud.m4a")
    res = library.scan(tmp_path, {"cloud.m4a"})
    assert res.ignored == ["cloud.m4a"] and res.tracks == [] and res.dataless == []
    code, _ = run_cli(monkeypatch, tmp_path, ["cloud.m4a"], capsys)
    assert code == 0


def test_scan_missing_tags_reported(tmp_path, fake_dataless):
    make(tmp_path, "bare.mp3", (b"\xff\xfb\x90\x00" + b"\x00" * 413) * 8)  # valid MPEG frames, no ID3
    res = library.scan(tmp_path, set())
    assert res.missing_tags == ["bare.mp3"]
    assert [t.filename for t in res.tracks] == ["bare.mp3"]
    assert res.tracks[0].artist is None


def test_load_ignore_nfc(tmp_path):
    f = tmp_path / "i.txt"
    f.write_text("Beyoncé.mp3\n\n", encoding="utf-8")
    assert library.load_ignore(f) == {"Beyoncé.mp3"}


def test_env_missing_raises(monkeypatch):
    monkeypatch.delenv("MC_NOPE_XYZ", raising=False)
    with pytest.raises(KeyError, match="MC_NOPE_XYZ"):
        config.env("MC_NOPE_XYZ")


def test_scan_ignore_entries_need_not_exist(tmp_path, fake_dataless, monkeypatch):
    monkeypatch.setattr(library, "_read_tags", lambda p: ("A", "T"))
    make(tmp_path, "a.mp3")
    res = library.scan(tmp_path, {"gone.mp3", "also gone.m4a"})
    assert [t.filename for t in res.tracks] == ["a.mp3"]
    assert res.ignored == [] and res.dataless == []
    assert res.stale_ignore == ["also gone.m4a", "gone.mp3"]


def test_scan_nfd_filename_is_nfc(tmp_path, monkeypatch):
    import unicodedata

    monkeypatch.setattr(library, "_read_tags", lambda p: ("A", "T"))
    make(tmp_path, unicodedata.normalize("NFD", "Café - Ünï.mp3"))
    res = library.scan(tmp_path, set())
    assert [t.filename for t in res.tracks] == [unicodedata.normalize("NFC", "Café - Ünï.mp3")]


def test_scan_ignore_entry_present_is_not_stale(tmp_path, fake_dataless):
    make(tmp_path, "cloud.m4a")
    fake_dataless.add("cloud.m4a")
    res = library.scan(tmp_path, {"cloud.m4a"})
    assert res.stale_ignore == []
