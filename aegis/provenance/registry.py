"""Local registry of the media you protected: exact hash + perceptual face hash (soft binding).

Content Credentials live inside the file, so re-encoding or a screenshot strips them. The registry is the
fallback: it recognises *your* registered photo again by content, so a replayed or re-uploaded copy can be
linked back to the signed original. It recognises reuse of a registered file; it cannot recognise a face
that a generator re-synthesised.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .. import config
from ..models.faces import Face, norm_crop

_lock = threading.Lock()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phash64(gray: np.ndarray) -> int:
    """64-bit DCT perceptual hash of a grayscale image."""
    g = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    med = np.median(d[1:])
    bits = (d > med).astype(np.uint8)
    return int("".join(map(str, bits)), 2)


def face_hash(img_bgr: np.ndarray, face: Face) -> int:
    crop, _ = norm_crop(img_bgr, face.kps, 112)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return phash64(gray)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class AssetRegistry:
    def __init__(self, path: Path | None = None) -> None:
        config.ensure_dirs()
        self.path = path or (config.DATA_DIR / "registry.db")
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS assets (
                id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, sha256 TEXT, face_hash TEXT,
                title TEXT, creator TEXT, created REAL, meta TEXT)""")
            c.execute("CREATE INDEX IF NOT EXISTS i_sha ON assets(sha256)")

    def _conn(self):
        return sqlite3.connect(self.path, timeout=10)

    def add(self, kind: str, sha256: str, title: str, creator: str, face_hash_value: int | None = None,
            meta: dict | None = None) -> int:
        with _lock, self._conn() as c:
            cur = c.execute("INSERT INTO assets(kind,sha256,face_hash,title,creator,created,meta) VALUES (?,?,?,?,?,?,?)",
                            (kind, sha256, None if face_hash_value is None else f"{face_hash_value:016x}",
                             title, creator, time.time(), json.dumps(meta or {})))
            return int(cur.lastrowid)

    def _row(self, r) -> dict:
        return {"id": r[0], "kind": r[1], "sha256": r[2], "title": r[4], "creator": r[5],
                "created": r[6], "meta": json.loads(r[7] or "{}")}

    def find_exact(self, sha256: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM assets WHERE sha256=? ORDER BY id DESC LIMIT 1", (sha256,)).fetchone()
        return self._row(r) if r else None

    def find_face(self, h: int, max_distance: int = 10) -> list[dict]:
        out = []
        with self._conn() as c:
            for r in c.execute("SELECT * FROM assets WHERE face_hash IS NOT NULL"):
                d = hamming(h, int(r[3], 16))
                if d <= max_distance:
                    out.append({**self._row(r), "distance": d})
        return sorted(out, key=lambda x: x["distance"])

    def list(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            return [self._row(r) for r in c.execute("SELECT * FROM assets ORDER BY id DESC LIMIT ?", (limit,))]

    def face_hashes(self) -> list[tuple[dict, int]]:
        with self._conn() as c:
            return [(self._row(r), int(r[3], 16)) for r in c.execute("SELECT * FROM assets WHERE face_hash IS NOT NULL")]
