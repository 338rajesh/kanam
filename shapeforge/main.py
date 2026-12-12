"""
Command-Line Interface (CLI) and high-level cell generation entry points.
=========================================================================

Provides the CLI executable ``shapeforge`` and the primary Python API function
:func:`generate_cell_2d`. Coordinates configuration parsing, custom shape loading,
spatial domain construction, inclusion sampling, NM-SPG overlap resolution,
periodic boundary wrapping, image plotting, and file exports.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gbox as gb
import numpy as np

from .cell import (
    Cell,
    CellDomain2D,
    CellDomain3D,
    initialise_shapes_2d,
    initialise_shapes_3d,
)
from .config import ShapeForgeConfig
from .optim import OptimisationResult
from .overlap_optim import CellShapes2DOverlap, CellShapes3DOverlap
from .shapes_3d import Bounds3DCuboid
from .utils import _load_dict, get_logger, plot_f_and_g_norms

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class CellGenerationRecord:
    """
    Complete record of a single generated 2D unit cell and its optimisation run.

    Parameters
    ----------
    index : int
        Zero-based cell index within the generation batch.
    seed : int
        Random number generator seed used for this cell.
    initial_cell : Cell
        Initial unrelaxed cell prior to overlap resolution.
    final_cell : Cell
        Final cell after overlap resolution (and periodic wrapping if enabled).
    optimisation_result : OptimisationResult
        Detailed solver convergence status, evaluation counts, and histories.
    elapsed_seconds : float
        Total wall-clock time spent generating and optimising this cell.
    """

    index: int
    seed: int
    initial_cell: Cell
    final_cell: Cell
    optimisation_result: OptimisationResult
    elapsed_seconds: float


def _generate_cells_core(
    cfg: ShapeForgeConfig,
    *,
    export_files: bool = True,
    p_bar: bool = True,
    progress_callback: Callable[[int, int, int, int, float, float], bool | None]
    | None = None,
    on_cell_complete: Callable[[CellGenerationRecord], None] | None = None,
) -> list[CellGenerationRecord]:
    """
    Execute the core 2D or 3D cell generation loop across all requested unit cells.

    Parameters
    ----------
    cfg : ShapeForgeConfig
        Fully validated configuration object (2D or 3D).
    export_files : bool, optional
        Whether to write cell images, serialized data files, and convergence plots
        to ``cfg.export.output_dir`` (default: True).
    p_bar : bool, optional
        Whether to print solver iteration progress to stdout (default: True).
    progress_callback : callable, optional
        Callback invoked on solver iterations with
        ``(cell_index, num_cells, iteration, iter_max, f_value, d_inf_norm)``.
        Returning ``False`` cancels generation.
    on_cell_complete : callable, optional
        Callback invoked immediately after each cell finishes with its
        :class:`CellGenerationRecord`.

    Returns
    -------
    list of CellGenerationRecord
        Records for all generated unit cells in the batch (may be fewer than
        ``cfg.num_cells`` if cancelled early).
    """
    out_dir = Path(cfg.export.output_dir)
    if export_files:
        out_dir.mkdir(parents=True, exist_ok=True)

    is_3d = cfg.dimension == 3
    records: list[CellGenerationRecord] = []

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
    }
    opt_user_cfg = dict(cfg.solver.optimiser)
    if "name" in opt_user_cfg:
        solver_options["method"] = opt_user_cfg.pop("name")
    if "max_iter" in opt_user_cfg:
        solver_options["iter_max"] = opt_user_cfg.pop("max_iter")
    dof_mode = opt_user_cfg.pop("dof_mode", "5dof")
    solver_options.update(opt_user_cfg)

    plot_kwargs = {
        "size": cfg.export.image_dimensions,
        "background": cfg.export.background,
        "foreground": cfg.export.facecolor,
        "dpi": cfg.export.dpi,
    }

    img_formats = [
        fmt
        for fmt in cfg.export.formats
        if fmt.lower() in ("png", "jpg", "jpeg", "pdf")
    ]
    data_formats = [
        fmt
        for fmt in cfg.export.formats
        if fmt.lower()
        in ("json", "pkl", "pickle", "yaml", "yml", "npz", "vtk", "vtu", "stl")
    ]

    for index in range(cfg.num_cells):
        t0 = time.perf_counter()
        rng_seed = cfg.metadata.rng_seed + index
        rng = np.random.default_rng(seed=rng_seed)
        logger.info(f"Generating {'3D' if is_3d else '2D'} cell {index} with seed {rng_seed}")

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

        initial_copy = cell.clone()
        initial_export = (
            initial_copy.make_periodic() if cfg.packing.periodicity else initial_copy
        )

        # Render/export initial cell
        if export_files:
            initial_arr = None
            for fmt in img_formats:
                initial_arr = initial_export.plot(
                    f_path=out_dir / f"initial_{index}.{fmt}", **plot_kwargs
                )
            if initial_arr is None and cfg.export.as_array:
                initial_arr = initial_export.plot(f_path=None, **plot_kwargs)

            for fmt in data_formats:
                initial_export.save(
                    f_path=out_dir / f"initial_{index}.{fmt}", overwrite=True
                )
        else:
            initial_arr = None

        # Solving the overlap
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
                    dof_mode=dof_mode,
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

        cancelled = [False]
        per_cell_solver_options = dict(solver_options)
        if progress_callback is not None:
            iter_max_val = int(per_cell_solver_options.get("iter_max", 1000))

            def _cell_callback(it: int, f_val: float, d_norm: float) -> bool | None:
                res = progress_callback(
                    index, cfg.num_cells, it, iter_max_val, f_val, d_norm
                )
                if res is False:
                    cancelled[0] = True
                return res

            per_cell_solver_options["callback"] = _cell_callback

        solution = overlap_problem.solve(**per_cell_solver_options)

        if p_bar:
            print()
        elapsed = time.perf_counter() - t0
        final_f = solution.f_history[-1] if solution.f_history else float("nan")
        logger.info(
            f"[status: {solution.status}]"
            f"[f: {final_f:.4e}]"
            f"[iter count: {solution.iter_count}]"
            f"[Time: {elapsed:4.3f}sec]"
        )
        if solution.status == "failure" and solution.failure_message:
            logger.warning(f"  {solution.failure_message}")

        # Updating the shapes with the optimal positions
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

        if export_files:
            final_arr = None
            for fmt in img_formats:
                final_arr = final_cell.plot(
                    f_path=out_dir / f"final_{index}.{fmt}", **plot_kwargs
                )
            if final_arr is None and cfg.export.as_array:
                final_arr = final_cell.plot(f_path=None, **plot_kwargs)

            for fmt in data_formats:
                final_cell.save(
                    f_path=out_dir / f"final_{index}.{fmt}", overwrite=True
                )

            if cfg.export.as_array:
                if initial_arr is not None:
                    np.save(out_dir / f"initial_{index}.npy", initial_arr)
                if final_arr is not None:
                    np.save(out_dir / f"final_{index}.npy", final_arr)

            plot_f_and_g_norms(
                sol=solution,
                f_path=out_dir / f"fg_variation_{index}.png",
            )

        record = CellGenerationRecord(
            index=index,
            seed=rng_seed,
            initial_cell=initial_export,
            final_cell=final_cell,
            optimisation_result=solution,
            elapsed_seconds=elapsed,
        )
        records.append(record)
        if on_cell_complete is not None:
            on_cell_complete(record)
        if cancelled[0]:
            break
    return records


_generate_cell_2d_core = _generate_cells_core


def _prepare_run_config(
    config: dict[str, Any] | str | Path,
    *,
    custom_shapes: Sequence[str | Path] | None = None,
    log_level: str | None = None,
) -> ShapeForgeConfig:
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
    cfg = ShapeForgeConfig.from_dict(config_dict, base_dir=base_dir)

    effective_log_level = (log_level or cfg.metadata.log_level).upper()
    logging.getLogger("shapeforge").setLevel(effective_log_level)
    logger.setLevel(effective_log_level)
    return cfg


def generate_cell_2d_detailed(
    config: dict[str, Any] | str | Path,
    *,
    custom_shapes: Sequence[str | Path] | None = None,
    log_level: str | None = None,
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

    Parameters
    ----------
    config : dict or str or Path
        Configuration dictionary or filesystem path to a YAML/JSON file.
    custom_shapes : Sequence of (str or Path), optional
        Additional paths to Python files defining custom shapes to register.
    log_level : str, optional
        Logging level override.
    profile : bool, optional
        Whether to profile execution with cProfile (default: False).
    profile_output : str or Path, optional
        Destination path for ``.prof`` output file.
    profile_lines : int, optional
        Number of bottleneck lines to show in profiling summary (default: 25).
    profile_sort : {'cumulative', 'time', 'calls'}, optional
        Sort metric for profiling diagnostics (default: ``'cumulative'``).
    export_files : bool, optional
        Whether to write output plots and serialized data files to disk (default: True).
    p_bar : bool, optional
        Whether to print solver iteration progress to stdout (default: True).
    progress_callback : callable, optional
        Per-iteration progress callback
        ``(cell_index, num_cells, iteration, iter_max, f_value, d_inf_norm)``.
    on_cell_complete : callable, optional
        Callback invoked as soon as each cell in the batch completes.

    Returns
    -------
    list of CellGenerationRecord
        Detailed generation records for every generated unit cell.
    """
    cfg = _prepare_run_config(
        config, custom_shapes=custom_shapes, log_level=log_level
    )
    logger.info(f"Starting {cfg.dimension}D cell generation...")

    core_kwargs: dict[str, Any] = {
        "export_files": export_files,
        "p_bar": p_bar,
        "progress_callback": progress_callback,
        "on_cell_complete": on_cell_complete,
    }

    if profile:
        from .profiler import Profiler

        if profile_output is None:
            profile_output = Path(cfg.export.output_dir) / "shapeforge.prof"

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

    This is the primary Python API entry point for ShapeForge. It loads the
    configuration, imports any declared custom shapes, initializes inclusion
    geometries, resolves spatial overlaps using the NM-SPG solver, enforces
    periodicity, exports plots/data, and optionally profiles the run.

    Parameters
    ----------
    config : dict or str or Path
        Configuration dictionary or filesystem path to a YAML/JSON configuration file.
    custom_shapes : Sequence of (str or Path), optional
        Additional paths to Python files defining custom shapes to register.
    log_level : str, optional
        Logging level override (e.g. ``'DEBUG'``, ``'INFO'``). If None, uses
        ``metadata.log_level`` from the configuration.
    profile : bool, optional
        Whether to profile the cell generation execution with cProfile (default: False).
    profile_output : str or Path, optional
        Destination path for the binary ``.prof`` file. If None, defaults to
        ``<export.output_dir>/shapeforge.prof``.
    profile_lines : int, optional
        Number of bottleneck functions to display in the terminal summary (default: 25).
    profile_sort : {'cumulative', 'time', 'calls'}, optional
        Sorting metric for profiling diagnostics (default: ``'cumulative'``).

    Returns
    -------
    Sequence of tuple of (Cell, Cell)
        List of 2-tuples ``(initial_cell, final_cell)`` corresponding to each
        generated unit cell.

    Examples
    --------
    >>> from shapeforge import generate_cell_2d
    >>> cells = generate_cell_2d("demo/custom_shape/config.yaml")
    >>> len(cells)
    2
    >>> init_0, final_0 = cells[0]
    >>> final_0.domain.area
    900.0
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
    return [(r.initial_cell, r.final_cell) for r in records]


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

    Supports spherical inclusions and extensible :class:`~shapeforge.shapes_3d.Shape3D`
    subclasses inside cuboid 3D domains with 26-neighbor periodic wrapping and
    5-DOF (default) or 6-DOF NM-SPG overlap minimization.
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
    return [(r.initial_cell, r.final_cell) for r in records]


generate_cell = generate_cell_2d


def build_parser() -> argparse.ArgumentParser:
    """
    Construct the command-line argument parser for the ShapeForge CLI.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser for CLI execution.
    """
    _log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

    parser = argparse.ArgumentParser(
        prog="shapeforge",
        description="ShapeForge: RVE and Unit Cell Generation Engine",
    )
    parser.add_argument(
        "config_file",
        type=str,
        help="Path to the YAML configuration file for ShapeForge.",
    )
    parser.add_argument(
        "--log",
        default=None,
        choices=_log_levels + list(map(str.lower, _log_levels)),
        help="Set the logging level (default: from config metadata.log_level, or WARNING)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Profile execution with cProfile to identify performance bottlenecks.",
    )
    parser.add_argument(
        "--profile-output",
        type=str,
        default=None,
        help="Destination path for .prof profiling output file (default: <output_dir>/shapeforge.prof).",
    )
    parser.add_argument(
        "--profile-lines",
        type=int,
        default=25,
        help="Number of hotspot lines to show in the console summary (default: 25).",
    )
    parser.add_argument(
        "--profile-sort",
        type=str,
        choices=["cumulative", "time", "calls"],
        default="cumulative",
        help="Sort metric for the profiling summary (default: cumulative).",
    )
    parser.add_argument(
        "--custom-shapes",
        nargs="*",
        default=None,
        help="Optional paths to Python files defining custom shapes to register.",
    )
    return parser


def main() -> None:
    """
    Primary CLI command entry point for the ``shapeforge`` command.

    Parses command-line arguments and delegates to :func:`generate_cell_2d`.
    """
    parser = build_parser()
    args = parser.parse_args()
    generate_cell_2d(
        args.config_file,
        custom_shapes=args.custom_shapes,
        log_level=args.log,
        profile=args.profile,
        profile_output=args.profile_output,
        profile_lines=args.profile_lines,
        profile_sort=args.profile_sort,
    )
