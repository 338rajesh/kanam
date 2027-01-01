"""
Command-Line Interface (CLI) and high-level cell generation entry points.
=========================================================================

Provides the CLI executable ``kanam`` and the primary Python API functions:

- :func:`generate_batch`: memory-efficient, optionally parallel batch generation
  returning lightweight :class:`CellSummary` records.
- :func:`generate_cell_2d_detailed`: detailed sequential/parallel runner returning
  full :class:`CellGenerationRecord` objects (used by the interactive UI).
- :func:`generate_cell_2d` / :func:`generate_cell_3d`: convenience API returning
  ``(initial_cell, final_cell)`` pairs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import gbox as gb
import numpy as np
import yaml
from numpy.lib.format import open_memmap

from .cell import (
    Cell,
    CellDomain2D,
    CellDomain3D,
    initialise_shapes_2d,
    initialise_shapes_3d,
)
from .config import (
    DATA_EXPORT_FORMATS,
    IMAGE_EXPORT_FORMATS,
    RASTER_FILE_FORMATS,
    KanamConfig,
)
from .optim import OptimisationResult
from .overlap_optim import CellShapes2DOverlap, CellShapes3DOverlap
from .plotter import convert_image_mode, save_rendered_image
from .shapes_3d import Bounds3DCuboid
from .utils import _load_dict, get_logger, plot_f_and_g_norms

logger = get_logger(__name__)

_BUNDLE_DATA_FORMATS = frozenset({"json", "jsonl", "pkl", "pickle", "yaml", "yml"})
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass(frozen=True, slots=True)
class CellSummary:
    """
    Lightweight summary of a single generated cell without retaining geometry or history.
    """

    index: int
    seed: int
    status: str
    iter_count: int
    final_f: float
    elapsed_seconds: float
    failure_message: str | None = None


@dataclass(frozen=True, slots=True)
class CellGenerationRecord:
    """
    Complete record of a single generated unit cell and its optimisation run.

    Parameters
    ----------
    index : int
        Zero-based cell index within the generation batch.
    seed : int
        Random number generator seed used for this cell.
    initial_cell : Cell or None
        Initial unrelaxed cell prior to overlap resolution (``None`` if skipped).
    final_cell : Cell
        Final cell after overlap resolution (and periodic wrapping if enabled).
    optimisation_result : OptimisationResult
        Detailed solver convergence status, evaluation counts, and histories.
    elapsed_seconds : float
        Total wall-clock time spent generating and optimising this cell.
    """

    index: int
    seed: int
    initial_cell: Cell | None
    final_cell: Cell
    optimisation_result: OptimisationResult
    elapsed_seconds: float


def _resolve_worker_count(num_workers: int, num_cells: int) -> int:
    """Resolve configured worker count into an effective positive integer."""
    if num_workers <= 0:
        resolved = os.cpu_count() or 1
    else:
        resolved = num_workers
    return max(1, min(resolved, num_cells))


def _resolve_custom_shape_paths(
    cfg: KanamConfig,
    *,
    base_dir: Path | None = None,
    custom_shapes: Sequence[str | Path] | None = None,
) -> tuple[str, ...]:
    """Collect absolute custom shape file paths declared in config and CLI args."""
    paths: list[str] = []
    seen: set[str] = set()

    for raw_list in (cfg.custom_shapes, custom_shapes or ()):
        for cs in raw_list:
            cs_path = Path(cs)
            if not cs_path.is_absolute() and base_dir is not None:
                cs_path = (base_dir / cs_path).resolve()
            else:
                cs_path = cs_path.resolve()
            p_str = str(cs_path)
            if p_str not in seen:
                paths.append(p_str)
                seen.add(p_str)
    return tuple(paths)


def _init_worker(custom_shape_paths: tuple[str, ...], log_level: str) -> None:
    """Initialize a parallel worker process once before handling cell tasks."""
    for env_key in _THREAD_ENV_VARS:
        os.environ.setdefault(env_key, "1")

    level = log_level.upper()
    logging.getLogger("kanam").setLevel(level)
    logger.setLevel(level)

    if custom_shape_paths:
        from .registry import ShapeRegistry

        for p_str in custom_shape_paths:
            ShapeRegistry.load_file(p_str)


def _build_solver_options(
    cfg: KanamConfig,
    *,
    p_bar: bool,
    track_history: bool,
) -> tuple[dict[str, Any], str]:
    """Build solver kwargs and 3D DOF mode from validated config."""
    solver_options: dict[str, Any] = {
        "method": "nmspg",
        "iter_max": 1000,
        "iter_memory": 10,
        "epsilon": 1e-6,
        "f_tol": 1e-6,
        "spectral_step_min": 1e-10,
        "spectral_step_max": 1e3,
        "gamma": 0.0001,
        "sigma1": 0.1,
        "sigma2": 0.9,
        "ls_iter_max": 20,
        "p_bar": p_bar,
        "track_history": track_history,
    }
    opt_user_cfg = dict(cfg.solver.optimiser)
    if "name" in opt_user_cfg:
        solver_options["method"] = opt_user_cfg.pop("name")
    if "max_iter" in opt_user_cfg:
        solver_options["iter_max"] = opt_user_cfg.pop("max_iter")
    dof_mode = opt_user_cfg.pop("dof_mode", "5dof")
    solver_options.update(opt_user_cfg)
    return solver_options, dof_mode


def _partition_formats(
    formats: Sequence[str],
    *,
    bundle: bool,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Partition configured export formats into:
    ``(img_formats, per_cell_img_formats, per_cell_data_formats, bundle_data_formats)``.
    """
    img_formats = [f for f in formats if f in IMAGE_EXPORT_FORMATS]
    if bundle:
        per_cell_img = [f for f in img_formats if f in RASTER_FILE_FORMATS]
        per_cell_data = [
            f
            for f in formats
            if f in DATA_EXPORT_FORMATS and f not in _BUNDLE_DATA_FORMATS
        ]
        bundle_data = [f for f in formats if f in _BUNDLE_DATA_FORMATS]
    else:
        per_cell_img = list(img_formats)
        per_cell_data = [f for f in formats if f in DATA_EXPORT_FORMATS]
        bundle_data = []
    return img_formats, per_cell_img, per_cell_data, bundle_data


def _execute_single_cell(
    cfg: KanamConfig,
    index: int,
    *,
    export_files: bool,
    p_bar: bool,
    track_history: bool,
    keep_initial_for_record: bool,
    keep_record: bool,
    keep_final_dict: bool = False,
    progress_callback: Callable[[int, int, int, int, float, float], bool | None]
    | None = None,
) -> tuple[
    CellSummary,
    CellGenerationRecord | None,
    dict[str, Any] | None,
    np.ndarray | None,
    dict[str, Any] | None,
    np.ndarray | None,
    bool,
]:
    """
    Generate, optimise, and optionally export a single 2D or 3D cell.

    Returns
    -------
    tuple
        ``(summary, record, final_cell_dict, final_rgb, init_cell_dict, init_rgb, cancelled)``
    """
    t0 = time.perf_counter()
    rng_seed = cfg.metadata.rng_seed + index
    rng = np.random.default_rng(seed=rng_seed)
    is_3d = cfg.dimension == 3
    logger.info(
        f"Generating {'3D' if is_3d else '2D'} cell {index} with seed {rng_seed}"
    )

    if is_3d:
        cell_domain: CellDomain2D | CellDomain3D = CellDomain3D(
            bounds=cfg.domain.bounds
        )
        shapes = initialise_shapes_3d(
            cell_domain,
            cfg.shapes,
            rng=rng,
            init_method=cfg.solver.init_method,
        )
    else:
        cell_domain = CellDomain2D(bounds=cfg.domain.bounds)
        shapes = initialise_shapes_2d(
            cell_domain,
            cfg.shapes,
            rng=rng,
            init_method=cfg.solver.init_method,
        )
    logger.debug(f"  Cell is initialised with {len(shapes)} shapes.")

    if cfg.packing.adjust_bounds_to_exact_vf:
        target_vf = sum(s.volume_fraction for s in cfg.shapes)
        if target_vf > 0.0:
            if is_3d:
                actual_vol = shapes.volume
                required_domain_vol = actual_vol / target_vf
                scale = float(np.cbrt(required_domain_vol / cell_domain.volume))
                x_min, x_max = cell_domain.x_bounds
                y_min, y_max = cell_domain.y_bounds
                z_min, z_max = cell_domain.z_bounds
                cell_domain = CellDomain3D(
                    Bounds3DCuboid(
                        x_min,
                        y_min,
                        z_min,
                        x_min + (x_max - x_min) * scale,
                        y_min + (y_max - y_min) * scale,
                        z_min + (z_max - z_min) * scale,
                    )
                )
            else:
                actual_area = shapes.area
                required_domain_area = actual_area / target_vf
                scale = float(np.sqrt(required_domain_area / cell_domain.area))
                x_min, x_max = cell_domain.x_bounds
                y_min, y_max = cell_domain.y_bounds
                cell_domain = CellDomain2D(
                    gb.Bounds2DRectangular(
                        x_min,
                        y_min,
                        x_min + (x_max - x_min) * scale,
                        y_min + (y_max - y_min) * scale,
                    )
                )
            logger.debug(
                f"  Adjusted domain bounds to {cell_domain.domain} "
                f"for exact volume fraction {target_vf:.4f}"
            )

    cell = Cell(cell_domain, shapes)
    logger.debug("  Cell object containing shapes and domain is created")

    out_dir = Path(cfg.export.output_dir)
    img_formats, per_cell_img, per_cell_data, bundle_data = _partition_formats(
        cfg.export.formats, bundle=cfg.export.bundle
    )
    need_bundle_imgs = export_files and cfg.export.bundle and any(
        f in ("npy", "npz") for f in img_formats
    )
    need_bundle_data = export_files and cfg.export.bundle and bool(bundle_data)
    save_initial = export_files and cfg.export.save_initial

    plot_kwargs = {
        "size": cfg.export.image_dimensions,
        "background": cfg.export.background,
        "foreground": cfg.export.facecolor,
        "dpi": cfg.export.dpi,
    }

    initial_export: Cell | None = None
    init_cell_dict: dict[str, Any] | None = None
    init_rgb: np.ndarray | None = None

    if save_initial or keep_initial_for_record:
        initial_copy = cell.clone()
        initial_export = (
            initial_copy.make_periodic()
            if cfg.packing.periodicity
            else initial_copy
        )

    if save_initial and initial_export is not None:
        if img_formats:
            rendered_init = initial_export.plot(f_path=None, **plot_kwargs)
            for fmt in per_cell_img:
                save_rendered_image(
                    rendered_init,
                    out_dir / f"initial_{index}.{fmt}",
                    dpi=cfg.export.dpi,
                    color_mode=cfg.export.color_mode,
                    background=cfg.export.background,
                    foreground=cfg.export.facecolor,
                )
            if need_bundle_imgs:
                init_rgb = convert_image_mode(
                    rendered_init,
                    cfg.export.color_mode,
                    background=cfg.export.background,
                    foreground=cfg.export.facecolor,
                )
        for fmt in per_cell_data:
            initial_export.save(
                f_path=out_dir / f"initial_{index}.{fmt}", overwrite=True
            )
        if need_bundle_data:
            init_cell_dict = initial_export.to_dict()

    # Build and solve overlap problem
    if is_3d:
        overlap_problem: CellShapes2DOverlap | CellShapes3DOverlap = (
            CellShapes3DOverlap(
                cell.domain,  # type: ignore[arg-type]
                cell.shapes,  # type: ignore[arg-type]
                periodicity=cfg.packing.periodicity,
                buffer_thickness_ratio=cfg.packing.min_gap_ratio,
                proj_buffer_ratio=(
                    cfg.packing.proj_buffer_ratio
                    if cfg.packing.proj_buffer_ratio is not None
                    else 2.0
                ),
                rng=rng,
                dof_mode=dict(cfg.solver.optimiser).get("dof_mode", "5dof"),
            )
        )
    else:
        overlap_problem = CellShapes2DOverlap(
            cell.domain,  # type: ignore[arg-type]
            cell.shapes,  # type: ignore[arg-type]
            periodicity=cfg.packing.periodicity,
            buffer_thickness_ratio=cfg.packing.min_gap_ratio,
            proj_buffer_ratio=(
                cfg.packing.proj_buffer_ratio
                if cfg.packing.proj_buffer_ratio is not None
                else 2.0
            ),
            rng=rng,
        )

    solver_options, _ = _build_solver_options(
        cfg, p_bar=p_bar, track_history=track_history
    )
    cancelled = False
    if progress_callback is not None:
        iter_max_val = int(solver_options.get("iter_max", 1000))

        def _cell_callback(it: int, f_val: float, d_norm: float) -> bool | None:
            nonlocal cancelled
            res = progress_callback(
                index, cfg.num_cells, it, iter_max_val, f_val, d_norm
            )
            if res is False:
                cancelled = True
            return res

        solver_options["callback"] = _cell_callback

    solution = overlap_problem.solve(**solver_options)

    if p_bar:
        print()
    elapsed = time.perf_counter() - t0
    final_f = (
        float(solution.final_f)
        if solution.final_f is not None
        else (
            float(solution.f_history[-1])
            if solution.f_history
            else float("nan")
        )
    )
    logger.info(
        f"[cell {index}][status: {solution.status}]"
        f"[f: {final_f:.4e}]"
        f"[iter count: {solution.iter_count}]"
        f"[Time: {elapsed:4.3f}sec]"
    )
    if solution.status == "failure" and solution.failure_message:
        logger.warning(f"  {solution.failure_message}")

    # Update shapes with optimal positions
    if isinstance(overlap_problem, CellShapes3DOverlap):
        positions = overlap_problem.to_pose_matrix_6dof(solution.x_optimal)
    else:
        positions = overlap_problem._as_matrix(solution.x_optimal)
    if cfg.packing.periodicity:
        x_min, x_max = cell.domain.x_bounds
        y_min, y_max = cell.domain.y_bounds
        Lx = x_max - x_min
        Ly = y_max - y_min
        positions[:, 0] = x_min + np.mod(positions[:, 0] - x_min, Lx)
        positions[:, 1] = y_min + np.mod(positions[:, 1] - y_min, Ly)
        if is_3d:
            z_min, z_max = cell.domain.z_bounds
            Lz = z_max - z_min
            positions[:, 2] = z_min + np.mod(positions[:, 2] - z_min, Lz)
            positions[:, 3:6] = np.mod(positions[:, 3:6], 2.0 * np.pi)
        else:
            positions[:, 2] = np.mod(positions[:, 2], 2.0 * np.pi)

    cell.shapes.set_positions(positions)
    final_cell = cell.make_periodic() if cfg.packing.periodicity else cell

    final_cell_dict: dict[str, Any] | None = None
    final_rgb: np.ndarray | None = None

    if export_files:
        if img_formats:
            rendered_final = final_cell.plot(f_path=None, **plot_kwargs)
            for fmt in per_cell_img:
                save_rendered_image(
                    rendered_final,
                    out_dir / f"final_{index}.{fmt}",
                    dpi=cfg.export.dpi,
                    color_mode=cfg.export.color_mode,
                    background=cfg.export.background,
                    foreground=cfg.export.facecolor,
                )
            if need_bundle_imgs:
                final_rgb = convert_image_mode(
                    rendered_final,
                    cfg.export.color_mode,
                    background=cfg.export.background,
                    foreground=cfg.export.facecolor,
                )
        for fmt in per_cell_data:
            final_cell.save(
                f_path=out_dir / f"final_{index}.{fmt}", overwrite=True
            )
        if need_bundle_data:
            final_cell_dict = final_cell.to_dict()
        if cfg.export.save_convergence_plot:
            out_dir.mkdir(parents=True, exist_ok=True)
            plot_f_and_g_norms(
                sol=solution,
                f_path=out_dir / f"fg_variation_{index}.png",
            )
    if final_cell_dict is None and keep_final_dict:
        final_cell_dict = final_cell.to_dict()

    summary = CellSummary(
        index=index,
        seed=rng_seed,
        status=solution.status,
        iter_count=solution.iter_count,
        final_f=final_f,
        elapsed_seconds=elapsed,
        failure_message=solution.failure_message,
    )
    record = (
        CellGenerationRecord(
            index=index,
            seed=rng_seed,
            initial_cell=initial_export,
            final_cell=final_cell,
            optimisation_result=solution,
            elapsed_seconds=elapsed,
        )
        if keep_record
        else None
    )
    return (
        summary,
        record,
        final_cell_dict,
        final_rgb,
        init_cell_dict,
        init_rgb,
        cancelled,
    )


def _worker_task(
    cfg: KanamConfig,
    index: int,
    export_files: bool,
    track_history: bool,
    keep_final_dict: bool = False,
) -> tuple[
    CellSummary,
    dict[str, Any] | None,
    np.ndarray | None,
    dict[str, Any] | None,
    np.ndarray | None,
]:
    """Top-level picklable worker entry point for ProcessPoolExecutor."""
    summary, _, final_dict, final_rgb, init_dict, init_rgb, _ = (
        _execute_single_cell(
            cfg,
            index,
            export_files=export_files,
            p_bar=False,
            track_history=track_history,
            keep_initial_for_record=False,
            keep_record=False,
            keep_final_dict=keep_final_dict,
            progress_callback=None,
        )
    )
    return summary, final_dict, final_rgb, init_dict, init_rgb


class _BundleWriter:
    """
    Incremental writer for bundled batch outputs (``batch.npy``, ``batch.npz``,
    ``batch.jsonl``, ``batch.json``, ``batch.yaml``, ``batch.pkl``).
    """

    def __init__(
        self,
        out_dir: Path,
        *,
        prefix: str,
        num_cells: int,
        dimension: int,
        image_dimensions: tuple[int, int],
        formats: Sequence[str],
        channels: int = 3,
    ) -> None:
        self._out_dir = out_dir
        self._prefix = prefix
        self._num_cells = num_cells
        self._dimension = dimension
        self._formats = tuple(formats)
        self._want_npy = "npy" in self._formats
        self._want_npz = "npz" in self._formats
        self._want_jsonl = "jsonl" in self._formats
        self._want_json = "json" in self._formats
        self._want_yaml = any(f in ("yaml", "yml") for f in self._formats)
        self._want_pkl = any(f in ("pkl", "pickle") for f in self._formats)

        self._mmap: np.memmap | None = None
        self._temp_npy_path: Path | None = None
        if self._want_npy or self._want_npz:
            out_dir.mkdir(parents=True, exist_ok=True)
            width, height = image_dimensions
            target_path = (
                out_dir / f"{prefix}.npy"
                if self._want_npy
                else out_dir / f".{prefix}_images.tmp.npy"
            )
            if not self._want_npy:
                self._temp_npy_path = target_path
            self._mmap = open_memmap(
                target_path,
                mode="w+",
                dtype=np.uint8,
                shape=(num_cells, channels, height, width),
            )

        self._jsonl_file = None
        self._pending_jsonl: dict[int, dict[str, Any]] = {}
        self._next_jsonl_idx = 0
        if self._want_jsonl:
            out_dir.mkdir(parents=True, exist_ok=True)
            self._jsonl_file = open(
                out_dir / f"{prefix}.jsonl", "w", encoding="utf-8"
            )

        self._collected: list[dict[str, Any]] = []
        self._need_collect = (
            self._want_json or self._want_yaml or self._want_pkl
        )

    def add(
        self,
        summary: CellSummary,
        cell_dict: dict[str, Any] | None,
        rgb_image: np.ndarray | None,
    ) -> None:
        if self._mmap is not None and rgb_image is not None:
            self._mmap[summary.index] = rgb_image

        if (self._want_jsonl or self._need_collect) and cell_dict is not None:
            entry: dict[str, Any] = {
                "index": summary.index,
                "seed": summary.seed,
                "status": summary.status,
                "cell": cell_dict,
            }
            if self._want_jsonl and self._jsonl_file is not None:
                self._pending_jsonl[summary.index] = entry
                while self._next_jsonl_idx in self._pending_jsonl:
                    item = self._pending_jsonl.pop(self._next_jsonl_idx)
                    self._jsonl_file.write(
                        json.dumps(item, separators=(",", ":")) + "\n"
                    )
                    self._next_jsonl_idx += 1
            if self._need_collect:
                self._collected.append(entry)

    def close(self) -> None:
        if self._jsonl_file is not None:
            # Flush any remaining entries (e.g. if run was cancelled early)
            for idx in sorted(self._pending_jsonl):
                self._jsonl_file.write(
                    json.dumps(
                        self._pending_jsonl[idx], separators=(",", ":")
                    )
                    + "\n"
                )
            self._pending_jsonl.clear()
            self._jsonl_file.close()
            self._jsonl_file = None

        if self._mmap is not None:
            self._mmap.flush()
            if self._want_npz:
                np.savez_compressed(
                    self._out_dir / f"{self._prefix}.npz", images=self._mmap
                )
            del self._mmap
            self._mmap = None

        if self._temp_npy_path is not None and self._temp_npy_path.exists():
            self._temp_npy_path.unlink()
            self._temp_npy_path = None

        if self._need_collect:
            self._collected.sort(key=lambda e: e["index"])
            payload = {
                "dimension": self._dimension,
                "num_cells": len(self._collected),
                "cells": self._collected,
            }
            if self._want_json:
                with open(
                    self._out_dir / f"{self._prefix}.json",
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(payload, f, separators=(",", ":"))
            if self._want_yaml:
                ext = "yaml" if "yaml" in self._formats else "yml"
                with open(
                    self._out_dir / f"{self._prefix}.{ext}",
                    "w",
                    encoding="utf-8",
                ) as f:
                    yaml.safe_dump(payload, f, sort_keys=False)
            if self._want_pkl:
                ext = "pkl" if "pkl" in self._formats else "pickle"
                with open(self._out_dir / f"{self._prefix}.{ext}", "wb") as f:
                    pickle.dump(payload, f)


def _write_effective_config(
    cfg: KanamConfig,
    out_dir: Path,
    *,
    custom_shape_paths: tuple[str, ...] = (),
) -> Path:
    """Write the effective configuration used for a run to ``<out_dir>/config.yaml``."""
    effective_cfg = (
        replace(cfg, custom_shapes=custom_shape_paths)
        if custom_shape_paths and set(custom_shape_paths) != set(cfg.custom_shapes)
        else cfg
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(effective_cfg.to_dict(), f, sort_keys=False)
    return cfg_path


def _format_duration(seconds: float) -> str:
    """Format a duration in seconds as a compact human-readable string."""
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}s"
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}m{secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h{mins:02d}m"


class _BatchProgressBar:
    """
    Lightweight, zero-dependency single-line terminal progress bar for batch runs.
    """

    def __init__(
        self,
        total: int,
        *,
        label: str = "Generating",
        width: int = 28,
        stream: Any = None,
    ) -> None:
        self._total = max(0, int(total))
        self._label = label
        self._width = width
        self._stream = sys.stdout if stream is None else stream
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        self._done = 0
        self._ok = 0
        self._fail = 0
        self._start = time.perf_counter()
        self._last_len = 0

    def _render(self, *, final: bool = False) -> str:
        elapsed = max(1e-9, time.perf_counter() - self._start)
        frac = (self._done / self._total) if self._total > 0 else 1.0
        frac = max(0.0, min(1.0, frac))
        filled = int(round(self._width * frac))
        bar = "█" * filled + "░" * (self._width - filled)
        rate = self._done / elapsed
        if final:
            tail = "done"
        elif self._done > 0 and self._total > self._done:
            eta = (self._total - self._done) / rate
            tail = f"eta {_format_duration(eta)}"
        else:
            tail = "eta --"
        return (
            f"{self._label} [{bar}] "
            f"{self._done}/{self._total} ({frac * 100.0:5.1f}%) "
            f"| ok={self._ok} fail={self._fail} "
            f"| {rate:.2f} cells/s "
            f"| elapsed {_format_duration(elapsed)} "
            f"| {tail}"
        )

    def start(self) -> None:
        if self._is_tty:
            line = self._render(final=False)
            self._last_len = len(line)
            self._stream.write("\r" + line)
            self._stream.flush()

    def update(self, status: str) -> None:
        self._done += 1
        if status == "success":
            self._ok += 1
        else:
            self._fail += 1
        if self._is_tty:
            line = self._render(final=False)
            pad = " " * max(0, self._last_len - len(line))
            self._last_len = len(line)
            self._stream.write("\r" + line + pad)
            self._stream.flush()

    def finish(self, *, aborted: bool = False) -> None:
        if aborted:
            if self._is_tty:
                self._stream.write("\n")
                self._stream.flush()
            return
        line = self._render(final=True)
        pad = " " * max(0, self._last_len - len(line))
        prefix = "\r" if self._is_tty else ""
        self._stream.write(prefix + line + pad + "\n")
        self._stream.flush()


def _needs_output_dir(cfg: KanamConfig) -> bool:
    """Return True if config requests at least one file output."""
    return bool(cfg.export.formats) or cfg.export.save_convergence_plot


def _generate_batch_core(
    cfg: KanamConfig,
    *,
    export_files: bool = True,
    p_bar: bool = True,
    progress: bool = False,
    worker_log_level: str | None = None,
    workers_override: int | None = None,
    custom_shape_paths: tuple[str, ...] = (),
    stats: bool = False,
) -> list[CellSummary]:
    """
    Execute memory-efficient batch generation (sequential or parallel).
    """
    out_dir = Path(cfg.export.output_dir)
    do_export = export_files and _needs_output_dir(cfg)
    if do_export:
        out_dir.mkdir(parents=True, exist_ok=True)

    raw_workers = cfg.num_workers if workers_override is None else workers_override
    effective_workers = _resolve_worker_count(raw_workers, cfg.num_cells)
    track_history = do_export and cfg.export.save_convergence_plot
    has_geom_export = do_export and any(
        f in ("json", "jsonl", "yaml", "yml", "pkl", "pickle")
        for f in cfg.export.formats
    )
    collect_final_dicts = stats and not has_geom_export
    collected_dicts: list[tuple[int, int, str, dict[str, Any]]] = []

    if do_export:
        effective_for_save = (
            replace(cfg, num_workers=raw_workers)
            if workers_override is not None
            else cfg
        )
        _write_effective_config(
            effective_for_save,
            out_dir,
            custom_shape_paths=custom_shape_paths,
        )

    img_channels = 3 if cfg.export.color_mode == "rgb" else 1
    final_writer: _BundleWriter | None = None
    init_writer: _BundleWriter | None = None
    if do_export and cfg.export.bundle:
        final_writer = _BundleWriter(
            out_dir,
            prefix="batch",
            num_cells=cfg.num_cells,
            dimension=cfg.dimension,
            image_dimensions=cfg.export.image_dimensions,
            formats=cfg.export.formats,
            channels=img_channels,
        )
        if cfg.export.save_initial:
            init_writer = _BundleWriter(
                out_dir,
                prefix="initial_batch",
                num_cells=cfg.num_cells,
                dimension=cfg.dimension,
                image_dimensions=cfg.export.image_dimensions,
                formats=cfg.export.formats,
                channels=img_channels,
            )

    summaries: list[CellSummary] = []
    bar = _BatchProgressBar(cfg.num_cells) if progress else None
    aborted = False
    eff_p_bar = False if progress else p_bar
    eff_worker_log_level = (
        worker_log_level
        if worker_log_level is not None
        else cfg.metadata.log_level
    )
    if bar is not None:
        bar.start()
    try:
        if effective_workers > 1:
            logger.info(
                f"Running batch generation of {cfg.num_cells} cells "
                f"across {effective_workers} worker processes."
            )
            with ProcessPoolExecutor(
                max_workers=effective_workers,
                initializer=_init_worker,
                initargs=(custom_shape_paths, eff_worker_log_level),
            ) as executor:
                futures = [
                    executor.submit(
                        _worker_task,
                        cfg,
                        idx,
                        do_export,
                        track_history,
                        collect_final_dicts,
                    )
                    for idx in range(cfg.num_cells)
                ]
                done_count = 0
                for fut in as_completed(futures):
                    summary, final_dict, final_rgb, init_dict, init_rgb = (
                        fut.result()
                    )
                    summaries.append(summary)
                    done_count += 1
                    if final_writer is not None:
                        final_writer.add(summary, final_dict, final_rgb)
                    if init_writer is not None:
                        init_writer.add(summary, init_dict, init_rgb)
                    if collect_final_dicts and final_dict is not None:
                        collected_dicts.append(
                            (summary.index, summary.seed, summary.status, final_dict)
                        )
                    if bar is not None:
                        bar.update(summary.status)
                    else:
                        logger.info(
                            f"[{done_count}/{cfg.num_cells}] cell {summary.index} "
                            f"| status={summary.status} "
                            f"| f={summary.final_f:.4e} "
                            f"| iter={summary.iter_count} "
                            f"| {summary.elapsed_seconds:.3f}s"
                        )
        else:
            for idx in range(cfg.num_cells):
                (
                    summary,
                    _,
                    final_dict,
                    final_rgb,
                    init_dict,
                    init_rgb,
                    _,
                ) = _execute_single_cell(
                    cfg,
                    idx,
                    export_files=do_export,
                    p_bar=eff_p_bar,
                    track_history=track_history,
                    keep_initial_for_record=False,
                    keep_record=False,
                    keep_final_dict=collect_final_dicts,
                )
                summaries.append(summary)
                if final_writer is not None:
                    final_writer.add(summary, final_dict, final_rgb)
                if init_writer is not None:
                    init_writer.add(summary, init_dict, init_rgb)
                if collect_final_dicts and final_dict is not None:
                    collected_dicts.append(
                        (summary.index, summary.seed, summary.status, final_dict)
                    )
                if bar is not None:
                    bar.update(summary.status)
    except BaseException:
        aborted = True
        raise
    finally:
        if bar is not None:
            bar.finish(aborted=aborted)
        if final_writer is not None:
            final_writer.close()
        if init_writer is not None:
            init_writer.close()

    summaries.sort(key=lambda s: s.index)
    if stats:
        from .stats import (
            compute_batch_statistics,
            compute_cell_statistics,
            compute_statistics_from_paths,
            format_statistics_table,
            save_statistics_report,
        )

        stats_dir = out_dir / "stats"
        if has_geom_export:
            stat_res = compute_statistics_from_paths(
                [out_dir],
                custom_shapes=custom_shape_paths,
                periodic=cfg.packing.periodicity,
                num_workers=effective_workers,
                store_per_cell=False,
            )
            single_cell = None
            if cfg.num_cells == 1:
                from .stats import _load_bundle_entries

                if (out_dir / "batch.jsonl").is_file():
                    from .batch import load_batch_cells

                    loaded_cells = load_batch_cells(out_dir / "batch.jsonl")
                    if loaded_cells:
                        single_cell = loaded_cells[0]
                else:
                    for ext in ("json", "yaml", "yml", "pkl", "pickle"):
                        cand = out_dir / f"final_0.{ext}"
                        if cand.is_file():
                            single_cell = _load_bundle_entries(cand)[0][3]
                            break
            save_statistics_report(
                stat_res,
                stats_dir,
                cell=single_cell,
                include_per_cell_json=(cfg.num_cells <= 200),
            )
        else:
            collected_dicts.sort(key=lambda item: item[0])
            cells = [Cell.from_dict(item[3]) for item in collected_dicts]
            if len(cells) == 1:
                idx0, seed0, status0, _ = collected_dicts[0]
                stat_res = compute_cell_statistics(
                    cells[0],
                    periodic=cfg.packing.periodicity,
                    include_voronoi_polygons=(cells[0].dimension == 2),
                    index=idx0,
                    seed=seed0,
                    status=status0,
                )
                save_statistics_report(stat_res, stats_dir, cell=cells[0])
            else:
                stat_res = compute_batch_statistics(
                    cells,
                    periodic=cfg.packing.periodicity,
                    num_workers=effective_workers,
                    store_per_cell=False,
                    indices=[item[0] for item in collected_dicts],
                    seeds=[item[1] for item in collected_dicts],
                    statuses=[item[2] for item in collected_dicts],
                    custom_shapes=custom_shape_paths,
                )
                save_statistics_report(
                    stat_res,
                    stats_dir,
                    include_per_cell_json=(len(cells) <= 200),
                )
        print()
        print(format_statistics_table(stat_res))
        print(f"Saved statistical validation outputs to {stats_dir}")
    return summaries


def _worker_task_detailed(
    cfg: KanamConfig,
    index: int,
    export_files: bool,
) -> tuple[
    CellSummary,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    np.ndarray | None,
    dict[str, Any] | None,
    np.ndarray | None,
]:
    """
    Top-level picklable worker returning serializable cell dicts and solver
    result fields so custom shapes never need to be pickled across processes.
    """
    summary, record, final_dict, final_rgb, init_dict, init_rgb, _ = (
        _execute_single_cell(
            cfg,
            index,
            export_files=export_files,
            p_bar=False,
            track_history=True,
            keep_initial_for_record=True,
            keep_record=True,
            progress_callback=None,
        )
    )
    assert record is not None and record.initial_cell is not None
    sol = record.optimisation_result
    sol_payload: dict[str, Any] = {
        "x_optimal": sol.x_optimal,
        "status": sol.status,
        "failure_message": sol.failure_message,
        "f_history": sol.f_history,
        "g_norm_history": sol.g_norm_history,
        "iter_count": sol.iter_count,
        "f_eval_count": sol.f_eval_count,
        "g_eval_count": sol.g_eval_count,
        "proj_eval_count": sol.proj_eval_count,
        "final_f": sol.final_f,
    }
    return (
        summary,
        record.initial_cell.to_dict(),
        record.final_cell.to_dict(),
        sol_payload,
        final_rgb,
        init_dict,
        init_rgb,
    )


def _generate_cells_core(
    cfg: KanamConfig,
    *,
    export_files: bool = True,
    p_bar: bool = True,
    progress_callback: Callable[[int, int, int, int, float, float], bool | None]
    | None = None,
    on_cell_complete: Callable[[CellGenerationRecord], None] | None = None,
    custom_shape_paths: tuple[str, ...] = (),
) -> list[CellGenerationRecord]:
    """
    Execute the full 2D or 3D cell generation loop returning detailed records.
    """
    out_dir = Path(cfg.export.output_dir)
    do_export = export_files and _needs_output_dir(cfg)
    if do_export:
        out_dir.mkdir(parents=True, exist_ok=True)

    effective_workers = _resolve_worker_count(cfg.num_workers, cfg.num_cells)
    if do_export:
        _write_effective_config(
            cfg,
            out_dir,
            custom_shape_paths=custom_shape_paths,
        )

    img_channels = 3 if cfg.export.color_mode == "rgb" else 1
    final_writer: _BundleWriter | None = None
    init_writer: _BundleWriter | None = None
    if do_export and cfg.export.bundle:
        final_writer = _BundleWriter(
            out_dir,
            prefix="batch",
            num_cells=cfg.num_cells,
            dimension=cfg.dimension,
            image_dimensions=cfg.export.image_dimensions,
            formats=cfg.export.formats,
            channels=img_channels,
        )
        if cfg.export.save_initial:
            init_writer = _BundleWriter(
                out_dir,
                prefix="initial_batch",
                num_cells=cfg.num_cells,
                dimension=cfg.dimension,
                image_dimensions=cfg.export.image_dimensions,
                formats=cfg.export.formats,
                channels=img_channels,
            )

    records: list[CellGenerationRecord] = []
    try:
        if effective_workers > 1:
            iter_max_val = int(
                dict(cfg.solver.optimiser).get(
                    "max_iter", dict(cfg.solver.optimiser).get("iter_max", 1000)
                )
            )
            with ProcessPoolExecutor(
                max_workers=effective_workers,
                initializer=_init_worker,
                initargs=(custom_shape_paths, cfg.metadata.log_level),
            ) as executor:
                futures = [
                    executor.submit(_worker_task_detailed, cfg, idx, do_export)
                    for idx in range(cfg.num_cells)
                ]
                cancelled = False
                for fut in as_completed(futures):
                    (
                        summary,
                        init_cell_dict,
                        final_cell_dict,
                        sol_payload,
                        final_rgb,
                        init_dict_bundle,
                        init_rgb,
                    ) = fut.result()
                    if final_writer is not None:
                        final_writer.add(summary, final_cell_dict, final_rgb)
                    if init_writer is not None:
                        init_writer.add(summary, init_dict_bundle, init_rgb)
                    record = CellGenerationRecord(
                        index=summary.index,
                        seed=summary.seed,
                        initial_cell=Cell.from_dict(init_cell_dict),
                        final_cell=Cell.from_dict(final_cell_dict),
                        optimisation_result=OptimisationResult(**sol_payload),
                        elapsed_seconds=summary.elapsed_seconds,
                    )
                    records.append(record)
                    if on_cell_complete is not None:
                        on_cell_complete(record)
                    if progress_callback is not None:
                        res = progress_callback(
                            summary.index,
                            cfg.num_cells,
                            summary.iter_count,
                            iter_max_val,
                            summary.final_f,
                            0.0,
                        )
                        if res is False:
                            cancelled = True
                    if cancelled:
                        for pending in futures:
                            pending.cancel()
                        break
            records.sort(key=lambda r: r.index)
        else:
            for index in range(cfg.num_cells):
                (
                    summary,
                    record,
                    final_dict,
                    final_rgb,
                    init_dict,
                    init_rgb,
                    cancelled,
                ) = _execute_single_cell(
                    cfg,
                    index,
                    export_files=do_export,
                    p_bar=p_bar,
                    track_history=True,
                    keep_initial_for_record=True,
                    keep_record=True,
                    progress_callback=progress_callback,
                )
                if final_writer is not None:
                    final_writer.add(summary, final_dict, final_rgb)
                if init_writer is not None:
                    init_writer.add(summary, init_dict, init_rgb)
                if record is not None:
                    records.append(record)
                    if on_cell_complete is not None:
                        on_cell_complete(record)
                if cancelled:
                    break
    finally:
        if final_writer is not None:
            final_writer.close()
        if init_writer is not None:
            init_writer.close()
    return records


_generate_cell_2d_core = _generate_cells_core


def _prepare_run_config(
    config: dict[str, Any] | str | Path,
    *,
    custom_shapes: Sequence[str | Path] | None = None,
    log_level: str | None = None,
    output_dir: str | Path | None = None,
) -> tuple[KanamConfig, tuple[str, ...]]:
    """Load custom shapes, parse/validate config, and configure logging."""
    base_dir = (
        Path(config).parent.resolve()
        if isinstance(config, (str, Path))
        else None
    )

    if custom_shapes:
        from .registry import ShapeRegistry

        for cs in custom_shapes:
            cs_path = Path(cs)
            if not cs_path.is_absolute() and base_dir is not None:
                cs_path = (base_dir / cs_path).resolve()
            ShapeRegistry.load_file(cs_path)

    config_dict = _load_dict(config)
    cfg = KanamConfig.from_dict(config_dict, base_dir=base_dir)
    if output_dir is not None:
        cfg = replace(cfg, export=replace(cfg.export, output_dir=Path(output_dir)))
    if log_level is not None:
        cfg = replace(cfg, metadata=replace(cfg.metadata, log_level=log_level.lower()))
    cs_paths = _resolve_custom_shape_paths(
        cfg, base_dir=base_dir, custom_shapes=custom_shapes
    )

    effective_log_level = cfg.metadata.log_level.upper()
    logging.getLogger("kanam").setLevel(effective_log_level)
    logger.setLevel(effective_log_level)
    return cfg, cs_paths


def generate_batch(
    config: dict[str, Any] | str | Path,
    *,
    custom_shapes: Sequence[str | Path] | None = None,
    log_level: str | None = None,
    output_dir: str | Path | None = None,
    num_workers: int | None = None,
    export_files: bool = True,
    p_bar: bool = True,
    progress: bool = False,
    stats: bool = False,
    profile: bool = False,
    profile_output: str | Path | None = None,
    profile_lines: int = 25,
    profile_sort: str = "cumulative",
) -> list[CellSummary]:
    """
    Generate a batch of 2D or 3D unit cells efficiently without retaining full
    in-memory ``Cell`` objects or solver histories.

    Supports parallel execution via ``num_workers`` (or ``config.num_workers``) and
    bundled outputs (``batch.npy``, ``batch.npz``, ``batch.jsonl``) when
    ``export.bundle: true``. Saves the effective configuration to
    ``<output_dir>/config.yaml`` whenever files are exported. When
    ``progress=True``, suppresses per-cell log noise and renders a single-line
    progress bar (with ok/fail counts, throughput, elapsed time, and ETA).
    """
    cfg, cs_paths = _prepare_run_config(
        config,
        custom_shapes=custom_shapes,
        log_level=log_level,
        output_dir=output_dir,
    )

    kanam_logger = logging.getLogger("kanam")
    prev_kanam_level = kanam_logger.level
    prev_mod_level = logger.level
    worker_log_level: str | None = None
    if progress:
        worker_log_level = "ERROR"
        kanam_logger.setLevel(logging.ERROR)
        logger.setLevel(logging.ERROR)
    else:
        logger.info(f"Starting {cfg.dimension}D batch generation...")

    kwargs: dict[str, Any] = {
        "export_files": export_files,
        "p_bar": p_bar,
        "progress": progress,
        "worker_log_level": worker_log_level,
        "workers_override": num_workers,
        "custom_shape_paths": cs_paths,
        "stats": stats,
    }
    try:
        if profile:
            from .profiler import Profiler

            if profile_output is None:
                profile_output = Path(cfg.export.output_dir) / "kanam.prof"
            with Profiler(
                output_path=profile_output,
                top_n=profile_lines,
                sort_by=profile_sort,
                print_summary=True,
            ):
                return _generate_batch_core(cfg, **kwargs)
        return _generate_batch_core(cfg, **kwargs)
    finally:
        if progress:
            kanam_logger.setLevel(prev_kanam_level)
            logger.setLevel(prev_mod_level)


def generate_cell_2d_detailed(
    config: dict[str, Any] | str | Path,
    *,
    custom_shapes: Sequence[str | Path] | None = None,
    log_level: str | None = None,
    output_dir: str | Path | None = None,
    profile: bool = False,
    profile_output: str | Path | None = None,
    profile_lines: int = 25,
    profile_sort: str = "cumulative",
    export_files: bool = True,
    p_bar: bool = True,
    progress_callback: Callable[[int, int, int, int, float, float], bool | None]
    | None = None,
    on_cell_complete: Callable[[CellGenerationRecord], None] | None = None,
) -> list[CellGenerationRecord]:
    """
    Generate 2D or 3D unit cells and return full generation and solver records.
    """
    cfg, cs_paths = _prepare_run_config(
        config,
        custom_shapes=custom_shapes,
        log_level=log_level,
        output_dir=output_dir,
    )
    logger.info(f"Starting {cfg.dimension}D cell generation...")

    core_kwargs: dict[str, Any] = {
        "export_files": export_files,
        "p_bar": p_bar,
        "progress_callback": progress_callback,
        "on_cell_complete": on_cell_complete,
        "custom_shape_paths": cs_paths,
    }

    if profile:
        from .profiler import Profiler

        if profile_output is None:
            profile_output = Path(cfg.export.output_dir) / "kanam.prof"

        with Profiler(
            output_path=profile_output,
            top_n=profile_lines,
            sort_by=profile_sort,
            print_summary=True,
        ):
            return _generate_cell_2d_core(cfg, **core_kwargs)
    return _generate_cell_2d_core(cfg, **core_kwargs)


def generate_cell_2d(
    config: dict[str, Any] | str | Path,
    *,
    custom_shapes: Sequence[str | Path] | None = None,
    log_level: str | None = None,
    profile: bool = False,
    profile_output: str | Path | None = None,
    profile_lines: int = 25,
    profile_sort: str = "cumulative",
) -> Sequence[tuple[Cell, Cell]]:
    """
    Generate 2D unit cells from a dictionary or configuration file.
    """
    records = generate_cell_2d_detailed(
        config,
        custom_shapes=custom_shapes,
        log_level=log_level,
        profile=profile,
        profile_output=profile_output,
        profile_lines=profile_lines,
        profile_sort=profile_sort,
    )
    return [(r.initial_cell, r.final_cell) for r in records]  # type: ignore[misc]


generate_cell_detailed = generate_cell_2d_detailed
generate_cell_3d_detailed = generate_cell_2d_detailed


def generate_cell_3d(
    config: dict[str, Any] | str | Path,
    *,
    custom_shapes: Sequence[str | Path] | None = None,
    log_level: str | None = None,
    profile: bool = False,
    profile_output: str | Path | None = None,
    profile_lines: int = 25,
    profile_sort: str = "cumulative",
) -> Sequence[tuple[Cell, Cell]]:
    """
    Generate 3D unit cells from a dictionary or configuration file.
    """
    records = generate_cell_3d_detailed(
        config,
        custom_shapes=custom_shapes,
        log_level=log_level,
        profile=profile,
        profile_output=profile_output,
        profile_lines=profile_lines,
        profile_sort=profile_sort,
    )
    return [(r.initial_cell, r.final_cell) for r in records]  # type: ignore[misc]


generate_cell = generate_cell_2d


def build_parser() -> argparse.ArgumentParser:
    """
    Construct the command-line argument parser for the Kanam CLI.

    Subcommands:
    - ``kanam generate <config_file> [...]``
    - ``kanam export <input_file> [...]``
    - ``kanam stats <inputs...> [...]`` (alias: ``metrics``)
    """
    _log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

    parser = argparse.ArgumentParser(
        prog="kanam",
        description="Kanam: RVE and Unit Cell Generation Engine",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        title="commands",
    )

    # ------------------------------------------------------------------
    # kanam generate
    # ------------------------------------------------------------------
    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate 2D/3D unit cells from a configuration file.",
    )
    gen_parser.add_argument(
        "config_file",
        type=str,
        help="Path to the YAML or JSON configuration file for Kanam.",
    )
    gen_parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Override export.output_dir from the configuration file.",
    )
    gen_parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Override number of worker processes (1 = sequential, "
            "0 or -1 = all available CPUs)."
        ),
    )
    gen_parser.add_argument(
        "--progress",
        action="store_true",
        help="Show a single-line progress bar and suppress per-cell log messages.",
    )
    gen_parser.add_argument(
        "--log",
        default=None,
        choices=_log_levels + list(map(str.lower, _log_levels)),
        help="Set the logging level (default: from config metadata.log_level, or WARNING)",
    )
    gen_parser.add_argument(
        "--profile",
        action="store_true",
        help="Profile execution with cProfile to identify performance bottlenecks.",
    )
    gen_parser.add_argument(
        "--profile-output",
        type=str,
        default=None,
        help="Destination path for .prof profiling output file (default: <output_dir>/kanam.prof).",
    )
    gen_parser.add_argument(
        "--profile-lines",
        type=int,
        default=25,
        help="Number of hotspot lines to show in the console summary (default: 25).",
    )
    gen_parser.add_argument(
        "--profile-sort",
        type=str,
        choices=["cumulative", "time", "calls"],
        default="cumulative",
        help="Sort metric for the profiling summary (default: cumulative).",
    )
    gen_parser.add_argument(
        "--custom-shapes",
        nargs="*",
        default=None,
        help="Optional paths to Python files defining custom shapes to register.",
    )
    gen_parser.add_argument(
        "--stats",
        action="store_true",
        help="Compute statistical validation metrics and save reports under <output_dir>/stats.",
    )

    # ------------------------------------------------------------------
    # kanam export
    # ------------------------------------------------------------------
    exp_parser = subparsers.add_parser(
        "export",
        help=(
            "Export images from a bundled .npz/.npy archive, or faithfully "
            "re-render a .jsonl batch into .npz/.npy/raster images at any resolution."
        ),
    )
    exp_parser.add_argument(
        "input_file",
        type=str,
        help="Path to a bundled .npz/.npy image archive or .jsonl batch file.",
    )
    exp_parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Destination directory (or .npz/.npy file path for .jsonl -> array export). "
            "Defaults to <input_stem>_images (or <input_stem>_<W>x<H>.<fmt> for .jsonl)."
        ),
    )
    exp_parser.add_argument(
        "-f",
        "--format",
        dest="fmt",
        type=str,
        default="png",
        choices=["png", "jpg", "jpeg", "webp", "npy", "npz"],
        help="Output format (default: png). npy/npz require a .jsonl input.",
    )
    exp_parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Output filename prefix (default: cell for images, batch for npy/npz).",
    )
    exp_parser.add_argument(
        "--key",
        type=str,
        default="images",
        help="Array key inside .npz archive (default: images).",
    )
    exp_parser.add_argument(
        "--size",
        nargs=2,
        type=int,
        metavar=("WIDTH", "HEIGHT"),
        default=(512, 512),
        help="Target pixel dimensions when re-rendering from .jsonl (default: 512 512).",
    )
    exp_parser.add_argument(
        "--color-mode",
        type=str,
        default="rgb",
        choices=["rgb", "grayscale", "binary"],
        help="Color mode when re-rendering from .jsonl (default: rgb).",
    )
    exp_parser.add_argument(
        "--background",
        type=int,
        default=0,
        help="Grayscale background value 0-255 for .jsonl re-rendering (default: 0).",
    )
    exp_parser.add_argument(
        "--facecolor",
        type=int,
        default=255,
        help="Grayscale foreground value 0-255 for .jsonl re-rendering (default: 255).",
    )
    exp_parser.add_argument(
        "--dpi",
        type=int,
        default=100,
        help="Rendering DPI for .jsonl re-rendering (default: 100).",
    )
    exp_parser.add_argument(
        "--custom-shapes",
        nargs="*",
        default=None,
        help="Optional custom shape Python files needed when loading .jsonl records.",
    )
    sel_group = exp_parser.add_mutually_exclusive_group()
    sel_group.add_argument(
        "--range",
        dest="range_spec",
        type=str,
        default=None,
        help="Python-style slice start:stop[:step] (e.g. 0:100 or 0:100:2).",
    )
    sel_group.add_argument(
        "--indices",
        type=str,
        default=None,
        help="Explicit comma-separated image indices (e.g. 0,5,42).",
    )
    exp_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Worker count: threads for .npz/.npy extraction, processes for .jsonl "
            "re-rendering (default: 1; 0/-1 = all CPUs)."
        ),
    )
    exp_parser.add_argument(
        "--progress",
        action="store_true",
        help="Show a single-line progress bar during .jsonl re-rendering.",
    )
    exp_parser.add_argument(
        "--compress-level",
        type=int,
        default=3,
        help="PNG compression level 0-9 (default: 3).",
    )
    exp_parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="JPEG/WebP quality 1-100 (default: 95).",
    )
    exp_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output file(s).",
    )

    # ------------------------------------------------------------------
    # kanam stats (alias: metrics)
    # ------------------------------------------------------------------
    stats_parser = subparsers.add_parser(
        "stats",
        aliases=["metrics"],
        help=(
            "Compute statistical validation metrics (Voronoi CV, NND, "
            "orientation CDF, Ripley's K/L, RDF) for single or multiple RVEs."
        ),
    )
    stats_parser.add_argument(
        "inputs",
        nargs="+",
        type=str,
        help=(
            "Input cell file(s) (.json, .jsonl, .yaml, .pkl), a batch archive, "
            "or a directory containing generated cells."
        ),
    )
    stats_parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Optional directory to save stats.json, CSV summaries, and "
            "statistical validation plots."
        ),
    )
    stats_parser.add_argument(
        "--metrics",
        nargs="+",
        default=["all"],
        choices=["all", "voronoi", "nnd", "orientation", "ripley", "rdf"],
        help="Metrics to evaluate (default: all).",
    )
    per_group = stats_parser.add_mutually_exclusive_group()
    per_group.add_argument(
        "--periodic",
        dest="periodic",
        action="store_true",
        default=None,
        help="Treat input cells as periodic (default: auto-detect per cell).",
    )
    per_group.add_argument(
        "--no-periodic",
        dest="periodic",
        action="store_false",
        default=None,
        help="Treat input cells as non-periodic with box edge correction.",
    )
    stats_parser.add_argument(
        "--r-max",
        type=float,
        default=None,
        help="Maximum radial distance for Ripley's K/L and RDF (default: 0.5 * min side).",
    )
    stats_parser.add_argument(
        "--n-bins",
        type=int,
        default=60,
        help="Number of radial bins for Ripley's K/L and RDF (default: 60).",
    )
    stats_parser.add_argument(
        "--reference-radius",
        type=float,
        default=None,
        help="Override normalizing characteristic radius R (default: mean equivalent radius).",
    )
    stats_parser.add_argument(
        "--per-cell",
        action="store_true",
        help="Include per-cell metric rows inside stats.json when saving to -o / --json.",
    )
    stats_parser.add_argument(
        "--plot-format",
        type=str,
        default="png",
        choices=["png", "pdf", "none"],
        help="Plot format when saving to -o / --output-dir (default: png).",
    )
    stats_parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Plot DPI when saving figures (default: 150).",
    )
    stats_sel_group = stats_parser.add_mutually_exclusive_group()
    stats_sel_group.add_argument(
        "--range",
        dest="range_spec",
        type=str,
        default=None,
        help="Python-style slice start:stop[:step] (e.g. 0:100 or 0:100:2).",
    )
    stats_sel_group.add_argument(
        "--indices",
        type=str,
        default=None,
        help="Explicit comma-separated cell indices (e.g. 0,5,42).",
    )
    stats_parser.add_argument(
        "--custom-shapes",
        nargs="*",
        default=None,
        help="Optional custom shape Python files needed when loading geometry.",
    )
    stats_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes for batch metrics (default: 1; 0/-1 = all CPUs).",
    )
    stats_parser.add_argument(
        "--progress",
        action="store_true",
        help="Show a single-line progress bar during batch evaluation.",
    )
    stats_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print JSON metrics payload to stdout instead of a formatted table.",
    )
    return parser


def _count_cells_in_inputs(inputs: Sequence[str | Path]) -> int | None:
    """Count total cells in a single JSONL/bundle input for --range/--indices parsing."""
    from .batch import count_jsonl_records
    from .stats import _load_bundle_entries

    paths = [Path(p).expanduser() for p in inputs]
    if len(paths) == 1 and paths[0].is_dir():
        for name in ("batch.jsonl", "batch.json", "batch.yaml", "batch.yml", "batch.pkl"):
            cand = paths[0] / name
            if cand.is_file():
                paths = [cand]
                break
    if len(paths) == 1 and paths[0].is_file():
        ext = paths[0].suffix.lower()
        if ext == ".jsonl":
            return count_jsonl_records(paths[0])
        if ext in (".json", ".yaml", ".yml", ".pkl", ".pickle"):
            return len(_load_bundle_entries(paths[0]))
    if len(paths) > 1:
        return len(paths)
    return None


def main() -> None:
    """
    Primary CLI command entry point for the ``kanam`` command.
    """
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "generate":
        generate_batch(
            args.config_file,
            custom_shapes=args.custom_shapes,
            log_level=args.log,
            output_dir=args.output_dir,
            num_workers=args.workers,
            progress=args.progress,
            stats=args.stats,
            profile=args.profile,
            profile_output=args.profile_output,
            profile_lines=args.profile_lines,
            profile_sort=args.profile_sort,
        )
    elif args.command in ("stats", "metrics"):
        from .batch import parse_indices_spec, parse_range_spec
        from .stats import (
            BatchStatistics,
            CellStatistics,
            compute_statistics_from_paths,
            format_statistics_table,
            save_statistics_report,
        )

        indices: list[int] | None = None
        n_total: int | None = None
        if args.range_spec is not None or args.indices is not None:
            n_total = _count_cells_in_inputs(args.inputs)
            if n_total is None:
                parser.error(
                    "Unable to resolve cell count for --range / --indices on the given inputs."
                )
            if args.range_spec is not None:
                indices = parse_range_spec(args.range_spec, n_total)
            else:
                indices = parse_indices_spec(args.indices, n_total)

        expected = len(indices) if indices is not None else n_total
        bar = (
            _BatchProgressBar(expected, label="Analyzing")
            if args.progress and expected is not None and expected > 1
            else None
        )
        aborted = False
        if bar is not None:
            bar.start()
        try:
            result = compute_statistics_from_paths(
                args.inputs,
                indices=indices,
                custom_shapes=args.custom_shapes,
                periodic=args.periodic,
                r_max=args.r_max,
                n_bins=args.n_bins,
                reference_radius=args.reference_radius,
                metrics=args.metrics,
                num_workers=args.workers,
                store_per_cell=False,
                on_progress=(
                    (lambda _done, _tot: bar.update("success"))
                    if bar is not None
                    else None
                ),
            )
        except BaseException:
            aborted = True
            raise
        finally:
            if bar is not None:
                bar.finish(aborted=aborted)

        if args.output_dir is not None:
            single_cell = None
            if isinstance(result, CellStatistics) and len(args.inputs) == 1:
                p0 = Path(args.inputs[0]).expanduser()
                if p0.is_file() and p0.suffix.lower() != ".jsonl":
                    from .stats import _load_bundle_entries

                    loaded = _load_bundle_entries(p0)
                    if len(loaded) == 1:
                        single_cell = loaded[0][3]
            include_pc = bool(args.per_cell) or (
                isinstance(result, BatchStatistics) and result.num_cells <= 200
            )
            written = save_statistics_report(
                result,
                args.output_dir,
                cell=single_cell,
                plot_format=args.plot_format,
                dpi=args.dpi,
                include_per_cell_json=include_pc,
            )
            if not args.as_json:
                print(format_statistics_table(result))
                print(f"Wrote {len(written)} file(s) to {args.output_dir}")
        elif not args.as_json:
            print(format_statistics_table(result))

        if args.as_json:
            if isinstance(result, CellStatistics):
                payload = result.to_dict(include_arrays=True)
            else:
                payload = result.to_dict(
                    include_arrays=True, include_per_cell=bool(args.per_cell)
                )
            print(json.dumps(payload, indent=2))
    elif args.command == "export":
        from .batch import (
            _inspect_batch_image_header,
            count_jsonl_records,
            export_batch_images,
            parse_indices_spec,
            parse_range_spec,
            render_batch_jsonl,
        )

        input_path = Path(args.input_file)
        ext = input_path.suffix.lower()

        if ext == ".jsonl":
            indices: list[int] | None = None
            n_total = count_jsonl_records(input_path)
            if args.range_spec is not None:
                indices = parse_range_spec(args.range_spec, n_total)
            elif args.indices is not None:
                indices = parse_indices_spec(args.indices, n_total)

            width, height = int(args.size[0]), int(args.size[1])
            is_array_fmt = args.fmt in ("npy", "npz")
            if args.output_dir is not None:
                out_target = Path(args.output_dir)
            elif is_array_fmt:
                out_target = (
                    input_path.parent
                    / f"{input_path.stem}_{width}x{height}.{args.fmt}"
                )
            else:
                out_target = (
                    input_path.parent / f"{input_path.stem}_{width}x{height}_images"
                )

            expected = len(indices) if indices is not None else n_total
            bar = (
                _BatchProgressBar(expected, label="Rendering")
                if args.progress
                else None
            )
            aborted = False
            if bar is not None:
                bar.start()
            try:
                paths = render_batch_jsonl(
                    input_path,
                    out_target,
                    fmt=args.fmt,
                    prefix=args.prefix,
                    size=(width, height),
                    color_mode=args.color_mode,
                    background=args.background,
                    foreground=args.facecolor,
                    dpi=args.dpi,
                    indices=indices,
                    custom_shapes=args.custom_shapes,
                    num_workers=args.workers,
                    overwrite=args.overwrite,
                    compress_level=args.compress_level,
                    quality=args.quality,
                    on_progress=(
                        (lambda _done, _tot: bar.update("success"))
                        if bar is not None
                        else None
                    ),
                )
            except BaseException:
                aborted = True
                raise
            finally:
                if bar is not None:
                    bar.finish(aborted=aborted)

            if is_array_fmt and paths:
                print(f"Rendered {expected} cell(s) to {paths[0]}")
            else:
                print(f"Exported {len(paths)} image(s) to {out_target}")
        else:
            if args.fmt in ("npy", "npz"):
                parser.error(
                    f"Output format '{args.fmt}' is only supported for .jsonl inputs "
                    f"(got '{input_path.name}')."
                )
            out_dir = (
                Path(args.output_dir)
                if args.output_dir is not None
                else input_path.parent / f"{input_path.stem}_images"
            )
            indices = None
            if args.range_spec is not None or args.indices is not None:
                n_total, _, _, _ = _inspect_batch_image_header(
                    input_path, key=args.key
                )
                if args.range_spec is not None:
                    indices = parse_range_spec(args.range_spec, n_total)
                else:
                    indices = parse_indices_spec(args.indices, n_total)

            paths = export_batch_images(
                input_path,
                out_dir,
                fmt=args.fmt,
                prefix=args.prefix or "cell",
                key=args.key,
                indices=indices,
                num_workers=args.workers,
                overwrite=args.overwrite,
                compress_level=args.compress_level,
                quality=args.quality,
            )
            print(f"Exported {len(paths)} image(s) to {out_dir}")
