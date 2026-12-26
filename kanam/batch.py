"""
Batch archive helpers for streaming JSONL RVE metadata and bundled image arrays.
================================================================================

Provides lightweight readers and streaming helpers for Kanam batch outputs:

- ``batch.jsonl``: line-delimited compact JSON records containing minimal
  per-cell info (``index``, ``seed``, ``status``, ``cell``) suitable for
  reconstructing :class:`~kanam.cell.Cell` instances via ``Cell.from_dict()``.
- ``batch.npy``: rasterized ``uint8`` image tensor of shape ``(N, H, W, 3)``.
- ``batch.npz``: compressed NumPy archive storing ``images`` of shape
  ``(N, H, W, 3)`` ``uint8`` (for ML datasets).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .cell import Cell


def iter_batch_jsonl(f_path: str | Path) -> Iterator[dict[str, Any]]:
    """
    Lazily yield records from a Kanam ``batch.jsonl`` file line by line.
    """
    path = Path(f_path)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def load_batch_jsonl(f_path: str | Path) -> list[dict[str, Any]]:
    """
    Load all records from a Kanam ``batch.jsonl`` file into a list of dicts.
    """
    return list(iter_batch_jsonl(f_path))


def load_batch_cells(f_path: str | Path) -> list[Cell]:
    """
    Reconstruct :class:`~kanam.cell.Cell` instances from a ``batch.jsonl`` file.
    """
    cells: list[Cell] = []
    for record in iter_batch_jsonl(f_path):
        if "cell" in record:
            cells.append(Cell.from_dict(record["cell"]))
        else:
            cells.append(Cell.from_dict(record))
    return cells


def load_batch_images(f_path: str | Path) -> np.ndarray:
    """
    Load bundled ``(N, H, W, 3)`` ``uint8`` images from a ``.npy`` or ``.npz`` file.
    """
    path = Path(f_path)
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.load(path)
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "images" not in archive:
                raise ValueError(
                    f"NPZ file {path} does not contain an 'images' array."
                )
            return archive["images"]
    raise ValueError(f"Unsupported batch image format '{ext}'. Expected '.npy' or '.npz'.")
