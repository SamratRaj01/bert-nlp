"""Crash-safe storage: atomic writes, append-only result rows, per-cell checkpoints. Everything lives in one work dir
(derived/phase4/, on Google Drive when run in Colab), so an interrupted run loses at most the work done since the
last save."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)                                   # atomic: readers see the old or the new file, never half


def atomic_torch_save(obj, path: Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def cfg_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


class Rows:
    """Append-only jsonl of finished (cell, condition) results. A key already present means: skip."""

    def __init__(self, path: Path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        r = json.loads(line); self.rows[r["key"]] = r
                    except json.JSONDecodeError:            # a torn last line from a crash: ignore, it is re-computed
                        pass

    def has(self, key: str) -> bool:
        return key in self.rows

    def add(self, row: dict) -> None:
        self.rows[row["key"]] = row
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n"); f.flush(); os.fsync(f.fileno())

    def frame(self):
        import pandas as pd
        return pd.DataFrame(list(self.rows.values()))


class ScoreCache:
    """Per-cell cache of (context, target) -> (loss, top-1 correct), keyed by a 128-bit hash of the pair.
    Identical (context, target) pairs always have identical loss, so each is scored once and shared by all conditions."""
    DT = np.dtype([("a", "<u8"), ("b", "<u8")])

    def __init__(self, path: Path):
        self.path = Path(path)
        self.keys = np.empty(0, self.DT); self.loss = np.empty(0, np.float64); self.correct = np.empty(0, np.uint8)
        if self.path.exists():
            try:
                z = np.load(self.path)
                self.keys = z["keys"].view(self.DT).reshape(-1); self.loss = z["loss"]; self.correct = z["correct"]
            except Exception:                              # unreadable cache: start over, never trust it
                self.keys = np.empty(0, self.DT); self.loss = np.empty(0, np.float64); self.correct = np.empty(0, np.uint8)

    def __len__(self) -> int:
        return len(self.keys)

    def missing(self, ukeys: np.ndarray) -> np.ndarray:
        """Boolean mask over the sorted-unique keys `ukeys`: True where the key is not cached yet."""
        if not len(self.keys):
            return np.ones(len(ukeys), bool)
        pos = np.searchsorted(self.keys, ukeys).clip(max=len(self.keys) - 1)
        return self.keys[pos] != ukeys

    def merge(self, keys: np.ndarray, loss: np.ndarray, correct: np.ndarray) -> None:
        k = np.concatenate([self.keys, keys]); l = np.concatenate([self.loss, loss]); c = np.concatenate([self.correct, correct])
        order = np.argsort(k, kind="stable"); k, l, c = k[order], l[order], c[order]
        keep = np.ones(len(k), bool); keep[1:] = k[1:] != k[:-1]
        self.keys, self.loss, self.correct = k[keep], l[keep], c[keep]

    def save(self) -> None:
        atomic_npz(self.path, keys=self.keys.view(np.uint64).reshape(-1, 2), loss=self.loss, correct=self.correct)

    def lookup(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.searchsorted(self.keys, keys)
        assert (self.keys[pos] == keys).all(), "cache miss while reading results"
        return self.loss[pos], self.correct[pos]
