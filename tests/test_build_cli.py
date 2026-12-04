import subprocess

import pytest

from mc import cli
from mc import playlists as pl


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_load_embeddings", lambda: ({}, []))
    monkeypatch.setattr(pl, "load_names", lambda p: {})
    monkeypatch.setattr(pl, "build_playlists", lambda e, m, n: ({"A": ["a.mp3"]}, []))
    monkeypatch.setattr(pl, "phone_paths", lambda p: {"a.mp3": "/sdcard/Music/a.mp3"})
    monkeypatch.setattr(cli.config, "PLAYLISTS_DIR", tmp_path / "Playlists")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd, stderr="no devices/emulators found")

    monkeypatch.setattr(pl.subprocess, "run", fake_run)
    return calls, tmp_path / "Playlists"


def test_build_no_push_never_calls_adb(stubbed, capsys):
    calls, out = stubbed
    with pytest.raises(SystemExit) as e:
        cli.main(["build", "--no-push"])
    assert e.value.code == 0
    assert calls == []
    assert (out / "A.m3u8").exists()
    assert "phone push skipped (--no-push)" in capsys.readouterr().out


def test_build_without_flag_missing_device_raises(stubbed):
    calls, _ = stubbed
    with pytest.raises(RuntimeError, match="no devices"):
        cli.main(["build"])
    assert calls
