import subprocess
from pathlib import Path

import pytest

from mc.audio import decode_middle, decode_windows

SR = 16000


def make_sine(path: Path, seconds: float) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-y", str(path)],
        check=True,
    )
    return path


def test_windows_count_and_length(tmp_path):
    f = make_sine(tmp_path / "long.wav", 180)
    windows = decode_windows(f, SR)
    assert len(windows) == 3
    assert all(w.dtype.name == "float32" and w.ndim == 1 for w in windows)
    assert all(len(w) == 30 * SR for w in windows)
    assert len(decode_middle(f, SR)) == 30 * SR


def test_windows_short_track(tmp_path):
    f = make_sine(tmp_path / "short.wav", 20)
    windows = decode_windows(f, SR)
    assert len(windows) == 3
    assert all(0 < len(w) <= 20 * SR for w in windows)


def test_too_short_raises(tmp_path):
    f = make_sine(tmp_path / "tiny.wav", 0.5)
    with pytest.raises(ValueError, match="tiny.wav"):
        decode_windows(f, SR)


def test_decode_error_names_file(tmp_path):
    f = tmp_path / "corrupt.mp3"
    f.write_bytes(__import__("os").urandom(4096))
    with pytest.raises(RuntimeError) as e:
        decode_windows(f, SR)
    assert "corrupt.mp3" in str(e.value)
    assert len(str(e.value).split(":", 1)[1].strip()) > 0


def test_dataless_file_never_opened(tmp_path, monkeypatch):
    import os
    import types

    import mc.audio as audio

    f = make_sine(tmp_path / "cloud.wav", 60)
    real_stat = os.stat

    def fake_stat(p, *a, **kw):
        st = real_stat(p, *a, **kw)
        if Path(p) == f:
            return types.SimpleNamespace(st_flags=st.st_flags | 0x40000000, st_size=st.st_size)
        return st

    def no_subprocess(*a, **kw):
        raise AssertionError("ffmpeg/ffprobe must not run on a dataless file")

    monkeypatch.setattr(audio.os, "stat", fake_stat)
    monkeypatch.setattr(audio.subprocess, "run", no_subprocess)
    with pytest.raises(OSError, match="cloud.wav.*dataless"):
        decode_windows(f, SR)
    with pytest.raises(OSError, match="cloud.wav.*dataless"):
        decode_middle(f, SR)


def test_vbr_header_overstating_duration(tmp_path):
    # VBR mp3 without a Xing header: ffprobe estimates the duration from the
    # first (silent, low-bitrate) frames and overstates it (about 73 s for 60 s).
    f = tmp_path / "vbr.mp3"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=5",
         "-f", "lavfi", "-i", "anoisesrc=d=55:r=44100",
         "-filter_complex", "[0][1]concat=n=2:v=0:a=1",
         "-c:a", "libmp3lame", "-q:a", "9", "-write_xing", "0", str(f)],
        check=True,
    )
    from mc.audio import probe_duration

    assert abs(probe_duration(f) - 60.0) < 0.2
    windows = decode_windows(f, SR)
    assert all(abs(len(w) - 30 * SR) <= SR // 100 for w in windows)
