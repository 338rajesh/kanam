"""
Batch archive helpers for streaming JSONL RVE metadata and bundled image arrays.
================================================================================

Provides lightweight readers, streaming iterators, and scalable image export
utilities for Kanam batch outputs:

- ``batch.jsonl``: line-delimited compact JSON records containing minimal
  per-cell info (``index``, ``seed``, ``status``, ``cell``) suitable for
  reconstructing :class:`~kanam.cell.Cell` instances via ``Cell.from_dict()``.
- ``batch.npy``: rasterized ``uint8`` image tensor of shape ``(N, C, H, W)``.
- ``batch.npz``: compressed NumPy archive storing ``images`` of shape
  ``(N, C, H, W)`` ``uint8`` (for ML datasets).
"""

from __future__ import annotations

import ast
import json
import os
import struct
import zipfile
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as np_format
from numpy.lib.format import open_memmap

from .cell import Cell
from .config import ALLOWABLE_COLOR_MODES
from .plotter import convert_image_mode, save_rendered_image

ALLOWED_EXPORT_IMAGE_FORMATS: frozenset[str] = frozenset(
    {"png", "jpg", "jpeg", "webp"}
)
ALLOWED_RENDER_FORMATS: frozenset[str] = frozenset(
    {"png", "jpg", "jpeg", "webp", "npy", "npz"}
)
_SKIP_CHUNK_BYTES = 1024 * 1024
_RENDER_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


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
    Load bundled ``(N, C, H, W)`` ``uint8`` images from a ``.npy`` or ``.npz`` file.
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
    """Validate that an array header matches C-ordered ``(N, 1|3, H, W)`` ``uint8``."""
    if dtype.hasobject:
        raise ValueError(
            f"Refusing to load object-dtype array from {source} (allow_pickle=False)."
        )
    if fortran_order:
        raise ValueError(
            f"Fortran-ordered arrays are not supported for streaming export: {source}."
        )
    if len(shape) != 4 or shape[1] not in (1, 3):
        raise ValueError(
            f"Expected image array shape (N, 1, H, W) or (N, 3, H, W) in {source}, got {shape}."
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
    """Read ``(N, C, H, W)`` shape metadata without loading image data."""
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
                n_total, channels, height, width = _validate_image_array_spec(
                    shape,
                    dt,
                    fortran_order=fortran_order,
                    source=path,
                )
                frame_nbytes = channels * height * width * dt.itemsize

                if indices is None:
                    for idx in range(n_total):
                        raw = _read_exact(stream, frame_nbytes)
                        frame = np.frombuffer(raw, dtype=dt).reshape(
                            (channels, height, width)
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
                        (channels, height, width)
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
    """Encode and write one ``(1|3, H, W)`` ``uint8`` frame using Pillow."""
    from PIL import Image

    if frame.ndim == 3 and frame.shape[0] == 1:
        frame_2d = frame[0]
        if frame_2d.size > 0 and int(frame_2d.max()) == 1:
            frame_2d = (frame_2d * 255).astype(np.uint8)
        img = Image.fromarray(frame_2d)
    elif frame.ndim == 3 and frame.shape[0] == 3:
        img = Image.fromarray(np.transpose(frame, (1, 2, 0)))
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


def _init_render_worker(custom_shape_paths: tuple[str, ...]) -> None:
    """Initialize a worker process once for parallel JSONL re-rendering."""
    for env_key in _RENDER_THREAD_ENV_VARS:
        os.environ.setdefault(env_key, "1")
    if custom_shape_paths:
        from .registry import ShapeRegistry

        for p_str in custom_shape_paths:
            ShapeRegistry.load_file(p_str)


def _render_jsonl_line_task(
    slot: int,
    rec_index: int,
    raw_line: str,
    *,
    fmt: str,
    dest_path: str | None,
    size: tuple[int, int],
    color_mode: str,
    background: int,
    foreground: int,
    dpi: int,
    compress_level: int,
    quality: int,
) -> tuple[int, int, np.ndarray | str]:
    """Top-level picklable worker rendering a single JSONL record."""
    rec = json.loads(raw_line)
    cell_dict = rec["cell"] if (isinstance(rec, dict) and "cell" in rec and "domain" not in rec) else rec
    cell = Cell.from_dict(cell_dict)
    rendered = cell.plot(
        f_path=None,
        size=size,
        background=background,
        foreground=foreground,
        dpi=dpi,
    )
    if fmt in ("npy", "npz"):
        converted = convert_image_mode(
            rendered,
            color_mode,
            background=background,
            foreground=foreground,
        )
        return slot, rec_index, converted

    assert dest_path is not None
    out_file = Path(dest_path)
    if fmt in ("png", "jpg", "jpeg", "webp"):
        converted = convert_image_mode(
            rendered,
            color_mode,
            background=background,
            foreground=foreground,
        )
        _save_single_image(
            converted,
            out_file,
            fmt=fmt,
            compress_level=compress_level,
            quality=quality,
        )
    else:
        save_rendered_image(
            rendered,
            out_file,
            dpi=dpi,
            color_mode=color_mode,
            background=background,
            foreground=foreground,
        )
    return slot, rec_index, dest_path


def count_jsonl_records(f_path: str | Path) -> int:
    """Count non-empty JSONL records in a streaming pass."""
    path = Path(f_path)
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def render_batch_jsonl(
    f_path: str | Path,
    output_path: str | Path,
    *,
    fmt: str = "png",
    prefix: str | None = None,
    size: tuple[int, int] = (512, 512),
    color_mode: str = "rgb",
    background: int = 0,
    foreground: int = 255,
    dpi: int = 100,
    indices: Sequence[int] | None = None,
    custom_shapes: Sequence[str | Path] | None = None,
    num_workers: int = 1,
    overwrite: bool = False,
    compress_level: int = 3,
    quality: int = 95,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[Path]:
    """
    Faithfully re-render cells from a ``batch.jsonl`` file into a new
    ``.npz`` / ``.npy`` 4D ``uint8`` batch array or individual raster image files
    (``png``, ``jpg``, ``jpeg``, ``webp``) at any resolution and ``color_mode``.

    Streams records line-by-line with bounded RAM (``open_memmap`` for array
    outputs and bounded ``ProcessPoolExecutor`` when ``num_workers != 1``).
    """
    path = Path(f_path)
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    fmt_norm = fmt.strip().lower().lstrip(".")
    if fmt_norm not in ALLOWED_RENDER_FORMATS:
        raise ValueError(
            f"Unsupported render format '{fmt}'. "
            f"Allowed formats: {sorted(ALLOWED_RENDER_FORMATS)}"
        )
    mode_norm = color_mode.strip().lower()
    if mode_norm not in ALLOWABLE_COLOR_MODES:
        raise ValueError(
            f"Invalid color_mode '{color_mode}'. "
            f"Allowed values: {sorted(ALLOWABLE_COLOR_MODES)}"
        )
    width, height = int(size[0]), int(size[1])
    if width < 1 or height < 1:
        raise ValueError(f"Image size must be positive integers, got {size}.")
    if not (0 <= compress_level <= 9):
        raise ValueError(
            f"compress_level must be between 0 and 9, got {compress_level}."
        )
    if not (1 <= quality <= 100):
        raise ValueError(f"quality must be between 1 and 100, got {quality}.")

    n_total = count_jsonl_records(path)
    if n_total == 0:
        return []

    if indices is not None:
        selected = sorted(set(int(i) for i in indices))
        for idx in selected:
            if idx < 0 or idx >= n_total:
                raise IndexError(
                    f"Record index {idx} out of bounds for JSONL of length {n_total}."
                )
        if not selected:
            return []
        selected_set: set[int] | None = set(selected)
        n_out = len(selected)
    else:
        selected = []
        selected_set = None
        n_out = n_total

    is_array_fmt = fmt_norm in ("npy", "npz")
    eff_prefix = prefix if prefix is not None else ("batch" if is_array_fmt else "cell")
    out_target = Path(output_path)

    if is_array_fmt:
        if out_target.suffix.lower() == f".{fmt_norm}":
            dest_array_path = out_target
            out_dir = dest_array_path.parent
        else:
            out_dir = out_target
            dest_array_path = out_dir / f"{eff_prefix}.{fmt_norm}"
        if not overwrite and dest_array_path.exists():
            raise FileExistsError(
                f"Output file already exists: {dest_array_path}. "
                "Pass overwrite=True (or --overwrite) to replace it."
            )
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = out_target
        dest_array_path = out_dir  # unused for raster files
        pad = max(1, len(str(max(n_total - 1, 0))))
        if not overwrite and out_dir.exists():
            check_iter = selected if selected_set is not None else range(n_total)
            for idx in check_iter:
                candidate = out_dir / f"{eff_prefix}_{idx:0{pad}d}.{fmt_norm}"
                if candidate.exists():
                    raise FileExistsError(
                        f"Output file already exists: {candidate}. "
                        "Pass overwrite=True (or --overwrite) to replace it."
                    )
        out_dir.mkdir(parents=True, exist_ok=True)

    cs_paths = tuple(str(Path(p).resolve()) for p in (custom_shapes or ()))
    if cs_paths:
        from .registry import ShapeRegistry

        for p_str in cs_paths:
            ShapeRegistry.load_file(p_str)

    resolved_workers = (os.cpu_count() or 1) if num_workers <= 0 else num_workers
    effective_workers = max(1, min(resolved_workers, n_out))

    channels = 3 if mode_norm == "rgb" else 1
    mmap_arr: np.memmap | None = None
    temp_npy_path: Path | None = None
    if is_array_fmt:
        npy_target = (
            dest_array_path
            if fmt_norm == "npy"
            else dest_array_path.parent / f".{dest_array_path.stem}_render.tmp.npy"
        )
        if fmt_norm == "npz":
            temp_npy_path = npy_target
        mmap_arr = open_memmap(
            npy_target,
            mode="w+",
            dtype=np.uint8,
            shape=(n_out, channels, height, width),
        )

    def _iter_selected_lines() -> Iterator[tuple[int, int, str]]:
        slot = 0
        line_pos = 0
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                stripped = raw.strip()
                if not stripped:
                    continue
                if selected_set is None or line_pos in selected_set:
                    yield slot, line_pos, stripped
                    slot += 1
                line_pos += 1

    pad = max(1, len(str(max(n_total - 1, 0))))
    written_files: list[tuple[int, Path]] = []
    done_count = 0

    try:
        if effective_workers == 1:
            for slot, rec_idx, raw_line in _iter_selected_lines():
                dest_str = (
                    None
                    if is_array_fmt
                    else str(out_dir / f"{eff_prefix}_{rec_idx:0{pad}d}.{fmt_norm}")
                )
                _, out_idx, result = _render_jsonl_line_task(
                    slot,
                    rec_idx,
                    raw_line,
                    fmt=fmt_norm,
                    dest_path=dest_str,
                    size=(width, height),
                    color_mode=mode_norm,
                    background=background,
                    foreground=foreground,
                    dpi=dpi,
                    compress_level=compress_level,
                    quality=quality,
                )
                if mmap_arr is not None and isinstance(result, np.ndarray):
                    mmap_arr[slot] = result
                elif isinstance(result, str):
                    written_files.append((out_idx, Path(result)))
                done_count += 1
                if on_progress is not None:
                    on_progress(done_count, n_out)
        else:
            max_in_flight = effective_workers * 2
            in_flight: set[Future[tuple[int, int, np.ndarray | str]]] = set()

            def _consume_done(done_futs: set[Future[tuple[int, int, np.ndarray | str]]]) -> None:
                nonlocal done_count
                for fut in done_futs:
                    s_idx, r_idx, result = fut.result()
                    if mmap_arr is not None and isinstance(result, np.ndarray):
                        mmap_arr[s_idx] = result
                    elif isinstance(result, str):
                        written_files.append((r_idx, Path(result)))
                    done_count += 1
                    if on_progress is not None:
                        on_progress(done_count, n_out)

            with ProcessPoolExecutor(
                max_workers=effective_workers,
                initializer=_init_render_worker,
                initargs=(cs_paths,),
            ) as executor:
                for slot, rec_idx, raw_line in _iter_selected_lines():
                    dest_str = (
                        None
                        if is_array_fmt
                        else str(out_dir / f"{eff_prefix}_{rec_idx:0{pad}d}.{fmt_norm}")
                    )
                    fut = executor.submit(
                        _render_jsonl_line_task,
                        slot,
                        rec_idx,
                        raw_line,
                        fmt=fmt_norm,
                        dest_path=dest_str,
                        size=(width, height),
                        color_mode=mode_norm,
                        background=background,
                        foreground=foreground,
                        dpi=dpi,
                        compress_level=compress_level,
                        quality=quality,
                    )
                    in_flight.add(fut)
                    if len(in_flight) >= max_in_flight:
                        done_futs, in_flight = wait(
                            in_flight, return_when=FIRST_COMPLETED
                        )
                        _consume_done(done_futs)
                while in_flight:
                    done_futs, in_flight = wait(
                        in_flight, return_when=FIRST_COMPLETED
                    )
                    _consume_done(done_futs)

        if mmap_arr is not None:
            mmap_arr.flush()
            if fmt_norm == "npz":
                np.savez_compressed(dest_array_path, images=mmap_arr)
    finally:
        if mmap_arr is not None:
            del mmap_arr
        if temp_npy_path is not None and temp_npy_path.exists():
            temp_npy_path.unlink()

    if is_array_fmt:
        return [dest_array_path]
    written_files.sort(key=lambda item: item[0])
    return [dest for _, dest in written_files]
