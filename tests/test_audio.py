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
