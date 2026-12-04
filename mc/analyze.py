"""Embed every library song once; later runs reuse the Store cache."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from mc.audio import decode_windows
from mc.embed import Embedder
from mc.library import ScanResult, scan
from mc.store import Store


N_WINDOWS = 3
WINDOW_SECONDS = 30.0


def pipeline_stamp(embedder: Embedder) -> str:
    """Everything besides the audio file that decides what an embedding contains."""
    return (f"model={embedder.name};sr={embedder.sr};windows={N_WINDOWS}x{WINDOW_SECONDS:g}s;"
            "middle=window2;fields=v1")


@dataclass
class AnalyzeReport:
    new: int
    cached: int
    failed: dict[str, str]
    scan: ScanResult = field(repr=False, default_factory=lambda: ScanResult([], [], [], []))


def analyze(library: Path, store: Store, embedder: Embedder, ignore: set[str],
            progress: Callable[[int, int, str], None] | None = None) -> AnalyzeReport:
    """Embed each scanned song that has no current cache entry (same filename,
    size, mtime and model). A song that cannot be decoded or embedded is recorded
    in `failed` with its error, and the rest still run. Dataless files are never
    opened: scan() lists them in report.scan.dataless."""
    result = scan(library, ignore)
    todo = []
    cached = 0
    for track in result.tracks:
        if store.get(track, embedder.name) is None:
            todo.append(track)
        else:
            cached += 1
    report = AnalyzeReport(new=0, cached=cached, failed={}, scan=result)
    for i, track in enumerate(todo, 1):
        try:
            windows = decode_windows(track.path, embedder.sr, N_WINDOWS, WINDOW_SECONDS)
            # Window 2 of 3 is centred at duration/2, i.e. the middle window.
            emb = embedder.embed(windows, windows[1])
            store.put(track, embedder.name, emb)
        except Exception as exc:  # reported per file in the summary; the command exits 1
            report.failed[track.filename] = f"{type(exc).__name__}: {exc}"
            continue
        report.new += 1
        if progress:
            progress(i, len(todo), track.filename)
    return report
