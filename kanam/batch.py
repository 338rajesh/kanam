"""
Batch archive helpers for streaming JSONL RVE metadata and bundled image arrays.
================================================================================

Provides lightweight readers, streaming iterators, and scalable image export
utilities for Kanam batch outputs:

- ``batch.jsonl``: line-delimited compact JSON records containing minimal
  per-cell info (``index``, ``seed``, ``status``, ``cell``) suitable for
  reconstructing :class:`~kanam.cell.Cell` instances via ``Cell.from_dict()``.
- ``batch.npy``: rasterized ``uint8`` image tensor of shape ``(N, H, W, 3)``.
- ``batch.npz``: compressed NumPy archive storing ``images`` of shape
  ``(N, H, W, 3)`` ``uint8`` (for ML datasets).
"""

from __future__ import annotations

import ast
import json
import os
import struct
import zipfile
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as np_format

from .cell import Cell

ALLOWED_EXPORT_IMAGE_FORMATS: frozenset[str] = frozenset(
    {"png", "jpg", "jpeg", "webp"}
)
_SKIP_CHUNK_BYTES = 1024 * 1024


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


def load_batch_images(f_path: str | Path, *, key: str = "images") -> np.ndarray:
    """
    Load bundled ``(N, H, W, 3)`` ``uint8`` images from a ``.npy`` or ``.npz`` file.
    """
    path = Path(f_path)
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.load(path, allow_pickle=False)
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive:
                raise ValueError(
                    f"NPZ file {path} does not contain a '{key}' array. "
                    f"Available keys: {list(archive.files)}"
                )
            return archive[key]
    raise ValueError(
        f"Unsupported batch image format '{ext}'. Expected '.npy' or '.npz'."
    )


def _read_exact(stream: Any, n_bytes: int) -> bytes:
    """Read exactly ``n_bytes`` from a stream, raising EOFError on truncation."""
    chunks: list[bytes] = []
    remaining = n_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(
                f"Unexpected end of stream: expected {n_bytes} bytes, "
                f"got {n_bytes - remaining}."
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _skip_bytes(stream: Any, n_bytes: int) -> None:
    """Skip ``n_bytes`` from a sequential stream in bounded chunks."""
    remaining = n_bytes
    while remaining > 0:
        to_read = min(remaining, _SKIP_CHUNK_BYTES)
        chunk = stream.read(to_read)
        if not chunk:
            raise EOFError(
                f"Unexpected end of stream while skipping {n_bytes} bytes."
            )
        remaining -= len(chunk)


def _validate_image_array_spec(
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
    *,
    fortran_order: bool,
    source: Path,
) -> tuple[int, int, int, int]:
    """Validate that an array header matches C-ordered ``(N, H, W, 1|3)`` ``uint8``."""
    if dtype.hasobject:
        raise ValueError(
            f"Refusing to load object-dtype array from {source} (allow_pickle=False)."
        )
    if fortran_order:
        raise ValueError(
            f"Fortran-ordered arrays are not supported for streaming export: {source}."
        )
    if len(shape) != 4 or shape[3] not in (1, 3):
        raise ValueError(
            f"Expected image array shape (N, H, W, 1) or (N, H, W, 3) in {source}, got {shape}."
        )
    if dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 image dtype in {source}, got {dtype}."
        )
    return (int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3]))


def _read_npy_header(stream: Any) -> tuple[tuple[int, ...], bool, np.dtype[Any]]:
    """Read a ``.npy`` header (versions 1.0, 2.0, 3.0) using public APIs only."""
    version = np_format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np_format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran_order, dtype = np_format.read_array_header_2_0(stream)
    elif version == (3, 0):
        header_len = struct.unpack("<I", _read_exact(stream, 4))[0]
        header_str = _read_exact(stream, header_len).decode("utf-8")
        header = ast.literal_eval(header_str)
        shape = header["shape"]
        fortran_order = header["fortran_order"]
        dtype = np_format.descr_to_dtype(header["descr"])
    else:
        raise ValueError(f"Unsupported .npy format version: {version}.")
    return tuple(shape), bool(fortran_order), np.dtype(dtype)


def _inspect_batch_image_header(
    f_path: str | Path, *, key: str = "images"
) -> tuple[int, int, int, int]:
    """Read ``(N, H, W, 3)`` shape metadata without loading image data."""
    path = Path(f_path)
    if not path.is_file():
        raise FileNotFoundError(f"Batch image file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".npy":
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        return _validate_image_array_spec(
            tuple(arr.shape),
            arr.dtype,
            fortran_order=bool(arr.flags.f_contiguous and not arr.flags.c_contiguous),
            source=path,
        )
    if ext == ".npz":
        entry_name = f"{key}.npy"
        with zipfile.ZipFile(path, "r") as zf:
            if entry_name not in zf.namelist():
                available = [
                    name[:-4] if name.endswith(".npy") else name
                    for name in zf.namelist()
                ]
                raise ValueError(
                    f"NPZ file {path} does not contain a '{key}' array. "
                    f"Available keys: {available}"
                )
            with zf.open(entry_name, "r") as stream:
                shape, fortran_order, dt = _read_npy_header(stream)
                return _validate_image_array_spec(
                    shape,
                    dt,
                    fortran_order=fortran_order,
                    source=path,
                )
    raise ValueError(
        f"Unsupported batch image format '{ext}'. Expected '.npy' or '.npz'."
    )


def parse_range_spec(spec: str, n_total: int) -> list[int]:
    """
    Parse a Python-style slice specification ``start:stop[:step]`` into indices.
    """
    parts = spec.strip().split(":")
    if len(parts) not in (2, 3):
        raise ValueError(
            f"Invalid range '{spec}'. Expected 'start:stop' or 'start:stop:step'."
        )
    start = int(parts[0]) if parts[0] != "" else None
    stop = int(parts[1]) if parts[1] != "" else None
    step = int(parts[2]) if len(parts) == 3 and parts[2] != "" else None
    if step == 0:
        raise ValueError("Range step cannot be 0.")
    return list(range(*slice(start, stop, step).indices(n_total)))


def parse_indices_spec(spec: str, n_total: int) -> list[int]:
    """
    Parse a comma-separated list of integer indices (e.g. ``'0,5,12'``).
    """
    if not spec.strip():
        raise ValueError("Indices specification cannot be empty.")
    indices: list[int] = []
    for raw in spec.split(","):
        idx = int(raw.strip())
        if idx < 0 or idx >= n_total:
            raise IndexError(
                f"Image index {idx} out of bounds for batch of length {n_total}."
            )
        indices.append(idx)
    return indices


def iter_batch_images(
    f_path: str | Path,
    *,
    key: str = "images",
    indices: Sequence[int] | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """
    Stream ``(index, image_hwc)`` pairs from a ``.npy`` or ``.npz`` batch archive
    in O(1) memory (one frame at a time).

    - For ``.npy`` files, uses ``mmap_mode='r'`` for zero-copy paging.
    - For ``.npz`` files, streams the inner ``{key}.npy`` ZIP entry directly
      without decompressing the entire array into RAM.
    """
    path = Path(f_path)
    if not path.is_file():
        raise FileNotFoundError(f"Batch image file not found: {path}")
    ext = path.suffix.lower()

    if ext == ".npy":
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        n_total, _, _, _ = _validate_image_array_spec(
            tuple(arr.shape),
            arr.dtype,
            fortran_order=bool(arr.flags.f_contiguous and not arr.flags.c_contiguous),
            source=path,
        )
        if indices is None:
            selected = range(n_total)
        else:
            for idx in indices:
                if idx < 0 or idx >= n_total:
                    raise IndexError(
                        f"Image index {idx} out of bounds for batch of length {n_total}."
                    )
            selected = indices
        for idx in selected:
            yield int(idx), np.asarray(arr[idx])
        return

    if ext == ".npz":
        entry_name = f"{key}.npy"
        with zipfile.ZipFile(path, "r") as zf:
            if entry_name not in zf.namelist():
                available = [
                    name[:-4] if name.endswith(".npy") else name
                    for name in zf.namelist()
                ]
                raise ValueError(
                    f"NPZ file {path} does not contain a '{key}' array. "
                    f"Available keys: {available}"
                )
            with zf.open(entry_name, "r") as stream:
                shape, fortran_order, dt = _read_npy_header(stream)
                n_total, height, width, channels = _validate_image_array_spec(
                    shape,
                    dt,
                    fortran_order=fortran_order,
                    source=path,
                )
                frame_nbytes = height * width * channels * dt.itemsize

                if indices is None:
                    for idx in range(n_total):
                        raw = _read_exact(stream, frame_nbytes)
                        frame = np.frombuffer(raw, dtype=dt).reshape(
                            (height, width, channels)
                        )
                        yield idx, frame
                    return

                unique_sorted = sorted(set(int(i) for i in indices))
                for idx in unique_sorted:
                    if idx < 0 or idx >= n_total:
                        raise IndexError(
                            f"Image index {idx} out of bounds for batch of length {n_total}."
                        )

                cursor = 0
                for target_idx in unique_sorted:
                    if target_idx > cursor:
                        _skip_bytes(stream, (target_idx - cursor) * frame_nbytes)
                    raw = _read_exact(stream, frame_nbytes)
                    frame = np.frombuffer(raw, dtype=dt).reshape(
                        (height, width, channels)
                    )
                    yield target_idx, frame
                    cursor = target_idx + 1
        return

    raise ValueError(
        f"Unsupported batch image format '{ext}'. Expected '.npy' or '.npz'."
    )


def _save_single_image(
    frame: np.ndarray,
    out_path: Path,
    *,
    fmt: str,
    compress_level: int,
    quality: int,
) -> Path:
    """Encode and write one ``(H, W, 1|3)`` ``uint8`` frame using Pillow."""
    from PIL import Image

    if frame.ndim == 3 and frame.shape[2] == 1:
        frame_2d = frame[..., 0]
        if frame_2d.size > 0 and int(frame_2d.max()) == 1:
            frame_2d = (frame_2d * 255).astype(np.uint8)
        img = Image.fromarray(frame_2d)
    else:
        img = Image.fromarray(frame)
    if fmt == "png":
        img.save(out_path, format="PNG", compress_level=compress_level)
    elif fmt in ("jpg", "jpeg"):
        img.save(out_path, format="JPEG", quality=quality)
    elif fmt == "webp":
        img.save(out_path, format="WEBP", quality=quality)
    else:
        img.save(out_path)
    return out_path


def export_batch_images(
    f_path: str | Path,
    output_dir: str | Path,
    *,
    fmt: str = "png",
    prefix: str = "cell",
    key: str = "images",
    indices: Sequence[int] | None = None,
    num_workers: int = 1,
    overwrite: bool = False,
    compress_level: int = 3,
    quality: int = 95,
) -> list[Path]:
    """
    Export image files (``png``, ``jpg``, ``jpeg``, ``webp``) from a bundled
    ``.npz`` or ``.npy`` batch image archive in O(1) memory per worker.

    Uses a bounded :class:`~concurrent.futures.ThreadPoolExecutor` when
    ``num_workers != 1`` since Pillow releases the GIL during image encoding.
    """
    path = Path(f_path)
    fmt_norm = fmt.strip().lower().lstrip(".")
    if fmt_norm not in ALLOWED_EXPORT_IMAGE_FORMATS:
        raise ValueError(
            f"Unsupported image export format '{fmt}'. "
            f"Allowed formats: {sorted(ALLOWED_EXPORT_IMAGE_FORMATS)}"
        )
    if not (0 <= compress_level <= 9):
        raise ValueError(
            f"compress_level must be between 0 and 9, got {compress_level}."
        )
    if not (1 <= quality <= 100):
        raise ValueError(f"quality must be between 1 and 100, got {quality}.")

    n_total, _, _, _ = _inspect_batch_image_header(path, key=key)
    pad = max(1, len(str(max(n_total - 1, 0))))

    if indices is not None:
        unique_sorted = sorted(set(int(i) for i in indices))
        for idx in unique_sorted:
            if idx < 0 or idx >= n_total:
                raise IndexError(
                    f"Image index {idx} out of bounds for batch of length {n_total}."
                )
        selected_indices: list[int] | None = unique_sorted
        if not selected_indices:
            return []
    else:
        selected_indices = None
        if n_total == 0:
            return []

    out_dir = Path(output_dir)
    if not overwrite and out_dir.exists():
        check_iter = selected_indices if selected_indices is not None else range(n_total)
        for idx in check_iter:
            candidate = out_dir / f"{prefix}_{idx:0{pad}d}.{fmt_norm}"
            if candidate.exists():
                raise FileExistsError(
                    f"Output file already exists: {candidate}. "
                    "Pass overwrite=True (or --overwrite) to replace it."
                )

    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_workers = (os.cpu_count() or 1) if num_workers <= 0 else num_workers
    effective_workers = max(1, resolved_workers)
    written: list[tuple[int, Path]] = []

    if effective_workers == 1:
        for idx, frame in iter_batch_images(path, key=key, indices=selected_indices):
            dest = out_dir / f"{prefix}_{idx:0{pad}d}.{fmt_norm}"
            _save_single_image(
                frame,
                dest,
                fmt=fmt_norm,
                compress_level=compress_level,
                quality=quality,
            )
            written.append((idx, dest))
    else:
        max_in_flight = effective_workers * 2
        in_flight: list[tuple[int, Future[Path]]] = []

        def _drain_one() -> None:
            done_idx, fut = in_flight.pop(0)
            written.append((done_idx, fut.result()))

        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            for idx, frame in iter_batch_images(
                path, key=key, indices=selected_indices
            ):
                dest = out_dir / f"{prefix}_{idx:0{pad}d}.{fmt_norm}"
                # Copy when reading from a reused buffer? np.frombuffer returns
                # a fresh bytes-backed array per frame, so thread-safe without extra copy.
                fut = executor.submit(
                    _save_single_image,
                    frame,
                    dest,
                    fmt=fmt_norm,
                    compress_level=compress_level,
                    quality=quality,
                )
                in_flight.append((idx, fut))
                if len(in_flight) >= max_in_flight:
                    _drain_one()
            while in_flight:
                _drain_one()

    written.sort(key=lambda item: item[0])
    return [dest for _, dest in written]
