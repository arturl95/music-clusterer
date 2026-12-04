import json
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mc.library import Track


@dataclass
class Embedding:
    style: np.ndarray
    mood: np.ndarray
    middle: np.ndarray
    descriptors: dict


def _pack(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a, dtype=np.float32).tobytes()


def _unpack(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32).copy()


class Store:
    def __init__(self, db: Path):
        self.conn = sqlite3.connect(db)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS embeddings (
                filename TEXT NOT NULL, size INTEGER NOT NULL, mtime REAL NOT NULL,
                model TEXT NOT NULL, style BLOB NOT NULL, mood BLOB NOT NULL,
                middle BLOB NOT NULL, descriptors TEXT NOT NULL,
                PRIMARY KEY (filename, model))"""
        )
        self.conn.commit()

    def get(self, track: Track, model: str) -> Embedding | None:
        row = self.conn.execute(
            "SELECT style, mood, middle, descriptors FROM embeddings "
            "WHERE filename=? AND size=? AND mtime=? AND model=?",
            (track.filename, track.size, track.mtime, model),
        ).fetchone()
        return self._row(row) if row else None

    def put(self, track: Track, model: str, emb: Embedding) -> None:
        if track.filename != unicodedata.normalize("NFC", track.filename):
            raise ValueError(f"embedding key must be NFC: {track.filename!r}")
        self.conn.execute(
            "INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?,?,?,?,?)",
            (track.filename, track.size, track.mtime, model, _pack(emb.style),
             _pack(emb.mood), _pack(emb.middle), json.dumps(emb.descriptors)),
        )
        self.conn.commit()

    def all(self, model: str) -> dict[str, Embedding]:
        rows = self.conn.execute(
            "SELECT filename, style, mood, middle, descriptors FROM embeddings WHERE model=?",
            (model,),
        ).fetchall()
        return {r[0]: self._row(r[1:]) for r in rows}

    @staticmethod
    def _row(row) -> Embedding:
        return Embedding(_unpack(row[0]), _unpack(row[1]), _unpack(row[2]), json.loads(row[3]))

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
