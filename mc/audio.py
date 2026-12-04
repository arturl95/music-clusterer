import math
import os
import subprocess
from pathlib import Path

import numpy as np

from mc.library import SF_DATALESS

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
MIN_DURATION = 1.0


def _require_local(path: Path) -> None:
    """Raise before any read if the file's content is not on local disk."""
    if os.stat(path).st_flags & SF_DATALESS:
        raise OSError(f"{Path(path).name} is dataless (content not on local disk); not opening it")


def _run(cmd: list[str], path: Path) -> bytes:
    # Checked before every ffmpeg/ffprobe call: a file can turn dataless mid-run.
    _require_local(path)
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{cmd[0]} failed on {path.name}: {stderr}")
    return proc.stdout


def probe_duration(path: Path) -> float:
    """Exact duration in seconds: end of the last packet of the first audio stream.

    The container's duration field is not used: VBR mp3s without a Xing header
    report a duration estimated from the first frames' bitrate, which can be far
    off (one library file claims 369 s and holds 189 s), and windows placed from
    it fall past the end of the audio. Reading packet timestamps only demuxes,
    so it costs a fraction of a decode."""
    out = _run(
        [FFPROBE, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0", str(path)],
        path,
    )
    end = 0.0
    for line in out.decode().splitlines():
        fields = line.strip().strip(",").split(",")
        if len(fields) < 2:
            continue
        try:
            packet_end = float(fields[0]) + float(fields[1])
        except ValueError:
            raise RuntimeError(f"ffprobe returned an unreadable packet for {path.name}: {line!r}")
        if not math.isfinite(packet_end):
            raise RuntimeError(f"ffprobe returned a non-finite packet time for {path.name}: {line!r}")
        end = max(end, packet_end)
    if end <= 0:
        raise RuntimeError(f"ffprobe found no audio packets in {path.name}")
    return end


def _decode(path: Path, sr: int, start: float, length: float) -> np.ndarray:
    out = _run(
        [FFMPEG, "-v", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}",
         "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"],
        path,
    )
    audio = np.frombuffer(out, dtype=np.float32).copy()
    if audio.size == 0:
        raise RuntimeError(f"ffmpeg decoded no samples from {path.name}")
    return audio


def decode_windows(path: Path, sr: int, n: int = 3, seconds: float = 30.0) -> list[np.ndarray]:
    """Mono float32 windows centred at (i+1)/(n+1) of the duration, clamped to [0, duration]."""
    duration = probe_duration(path)
    if duration < MIN_DURATION:
        raise ValueError(f"{path.name} is too short ({duration:.2f}s, minimum {MIN_DURATION}s)")
    length = min(seconds, duration)
    windows = []
    for i in range(n):
        centre = duration * (i + 1) / (n + 1)
        start = min(max(centre - length / 2, 0.0), duration - length)
        windows.append(_decode(path, sr, start, length))
    return windows


def decode_middle(path: Path, sr: int, seconds: float = 30.0) -> np.ndarray:
    return decode_windows(path, sr, n=1, seconds=seconds)[0]
