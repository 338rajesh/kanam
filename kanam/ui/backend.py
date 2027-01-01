"""
Pure-Python Backend Helpers for the Kanam UI.
==================================================

Provides framework-agnostic services for YAML configuration validation,
in-memory custom shape registration, 2D and 3D (PyVista, including extruded 2D)
preview/tiling rendering, convergence diagnostics plotting, cell inspection,
and multi-format exports (including VTK/VTU/STL meshes).
"""

from __future__ import annotations

import base64
import io
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gbox as gb
import numpy as np
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle as MplCircle

from ..cell import (
    Cell,
    CellDomain2D,
    CellDomain3D,
    Inclusions3D,
    get_shape_circles,
    initialise_shapes_2d,
    initialise_shapes_3d,
)
from ..config import KanamConfig
from ..main import CellGenerationRecord, generate_cell_2d_detailed
from ..optim import OptimisationResult
from ..plotter import CellPlotter3D
from ..registry import ShapeRegistry
from ..shapes_3d import Bounds3DCuboid
from ..stats import (
    BatchStatistics,
    CellStatistics,
    compute_batch_statistics,
    compute_cell_statistics,
    compute_statistics_from_paths,
    plot_batch_statistics,
    plot_cell_statistics,
    render_individual_stat_plots,
    render_single_stat_plot,
    statistics_to_csv_bytes,
)

MIME_TYPES: dict[str, str] = {
    "csv": "text/csv",
    "png": "image/png",
    "svg": "image/svg+xml",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "pdf": "application/pdf",
    "json": "application/json",
    "jsonl": "application/x-ndjson",
    "yaml": "text/yaml",
    "yml": "text/yaml",
    "pkl": "application/octet-stream",
    "pickle": "application/octet-stream",
    "npy": "application/octet-stream",
    "npz": "application/octet-stream",
    "vtk": "application/octet-stream",
    "vtu": "application/octet-stream",
    "stl": "application/octet-stream",
    "zip": "application/zip",
}


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """
    Outcome of parsing and validating a YAML configuration string.

    Parameters
    ----------
    valid : bool
        True if YAML syntax, custom shapes, and schema checks all succeeded.
    message : str
        Concise human-readable status or error message.
    summary : dict[str, Any]
        Extracted summary metadata when valid (empty dict when invalid).
    """

    valid: bool
    message: str
    summary: dict[str, Any]


def _materialize_custom_shapes(
    temp_dir: Path,
    custom_shape_filename: str | None = None,
    custom_shape_code: str | None = None,
) -> list[Path]:
    """Write in-memory custom shape source code to disk and register it."""
    loaded_paths: list[Path] = []
    if custom_shape_code and custom_shape_code.strip():
        fname = (custom_shape_filename or "custom_shapes.py").strip()
        if not fname.endswith(".py"):
            fname = f"{fname}.py"
        # Ensure basename only to avoid escaping temp_dir
        safe_name = Path(fname).name
        target = temp_dir / safe_name
        target.write_text(custom_shape_code, encoding="utf-8")
        ShapeRegistry.load_file(target)
        loaded_paths.append(target)
    return loaded_paths


def _load_yaml_and_config(
    yaml_text: str,
    temp_dir: Path,
    custom_shape_filename: str | None = None,
    custom_shape_code: str | None = None,
) -> tuple[dict[str, Any], KanamConfig]:
    """Parse YAML text, load optional custom shapes, and construct KanamConfig."""
    if not yaml_text or not yaml_text.strip():
        raise ValueError("YAML configuration cannot be empty.")

    raw = yaml.safe_load(yaml_text)
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a YAML mapping/dictionary.")

    # Shallow-copy export section and direct output_dir into temp_dir during
    # in-memory validation/runs.
    safe_raw = dict(raw)
    if isinstance(safe_raw.get("export"), dict):
        safe_export = dict(safe_raw["export"])
        safe_export["output_dir"] = str(temp_dir / "ui_out")
        safe_raw["export"] = safe_export

    _materialize_custom_shapes(
        temp_dir,
        custom_shape_filename=custom_shape_filename,
        custom_shape_code=custom_shape_code,
    )
    cfg = KanamConfig.from_dict(safe_raw, base_dir=temp_dir)
    return safe_raw, cfg


def validate_yaml_text(
    yaml_text: str,
    custom_shape_filename: str | None = None,
    custom_shape_code: str | None = None,
) -> ValidationResult:
    """
    Validate a YAML configuration string and optional custom shape Python source.

    Parameters
    ----------
    yaml_text : str
        Raw YAML configuration text.
    custom_shape_filename : str or None, optional
        Filename for inline custom shape code (e.g. ``'cshape.py'``).
    custom_shape_code : str or None, optional
        Python source defining custom :class:`gbox.Shape2D` or
        :class:`~kanam.shapes_3d.Shape3D` subclasses.

    Returns
    -------
    ValidationResult
        Validation flag, message, and config summary.
    """
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _, cfg = _load_yaml_and_config(
                yaml_text,
                Path(tmp),
                custom_shape_filename=custom_shape_filename,
                custom_shape_code=custom_shape_code,
            )
        except Exception as exc:
            return ValidationResult(
                valid=False,
                message=f"{type(exc).__name__}: {exc}",
                summary={},
            )

    total_vf = sum(s.volume_fraction for s in cfg.shapes)
    bounds = cfg.domain.bounds
    dim = cfg.dimension
    if dim == 3:
        domain_str = (
            f"[{bounds.x_min:g}, {bounds.x_max:g}] x "
            f"[{bounds.y_min:g}, {bounds.y_max:g}] x "
            f"[{bounds.z_min:g}, {bounds.z_max:g}]"
        )
    else:
        domain_str = (
            f"[{bounds.x_min:g}, {bounds.x_max:g}] x "
            f"[{bounds.y_min:g}, {bounds.y_max:g}]"
        )
    summary = {
        "title": cfg.metadata.title,
        "dimension": dim,
        "num_cells": cfg.num_cells,
        "num_workers": cfg.num_workers,
        "num_phases": len(cfg.shapes),
        "phase_names": [s.name for s in cfg.shapes],
        "total_vf": round(total_vf, 4),
        "periodicity": cfg.packing.periodicity,
        "init_method": cfg.solver.init_method,
        "domain_str": domain_str,
        "bundle": cfg.export.bundle,
        "save_initial": cfg.export.save_initial,
        "save_convergence_plot": cfg.export.save_convergence_plot,
        "color_mode": cfg.export.color_mode,
        "formats": list(cfg.export.formats),
    }
    pbc_tag = "Periodic" if cfg.packing.periodicity else "Non-periodic"
    bundle_tag = ", bundled" if cfg.export.bundle else ""
    worker_tag = f", workers={cfg.num_workers}" if cfg.num_workers != 1 else ""
    msg = (
        f"Valid {dim}D config: {cfg.num_cells} cell(s), {len(cfg.shapes)} phase(s), "
        f"target VF={total_vf:.2f}, {pbc_tag}{worker_tag}{bundle_tag}"
    )
    return ValidationResult(valid=True, message=msg, summary=summary)


def preview_initial_cells(
    yaml_text: str,
    custom_shape_filename: str | None = None,
    custom_shape_code: str | None = None,
) -> list[Cell]:
    """
    Initialize unrelaxed 2D or 3D unit cells cleanly in memory without running optimization.

    Parameters
    ----------
    yaml_text : str
        Raw YAML configuration text.
    custom_shape_filename : str or None, optional
        Filename for inline custom shape code.
    custom_shape_code : str or None, optional
        Python source defining custom shapes.

    Returns
    -------
    list of Cell
        List of initialized cells (with periodic wrapping if enabled).
    """
    with tempfile.TemporaryDirectory() as tmp:
        _, cfg = _load_yaml_and_config(
            yaml_text,
            Path(tmp),
            custom_shape_filename=custom_shape_filename,
            custom_shape_code=custom_shape_code,
        )

    cells: list[Cell] = []
    is_3d = cfg.dimension == 3
    for index in range(cfg.num_cells):
        rng_seed = cfg.metadata.rng_seed + index
        rng = np.random.default_rng(seed=rng_seed)
        if is_3d:
            cell_domain: CellDomain2D | CellDomain3D = CellDomain3D(
                bounds=cfg.domain.bounds
            )
            shapes: Any = initialise_shapes_3d(
                cell_domain,
                cfg.shapes,
                rng=rng,
                init_method=cfg.solver.init_method,
            )
            if cfg.packing.adjust_bounds_to_exact_vf:
                target_vf = sum(s.volume_fraction for s in cfg.shapes)
                if target_vf > 0.0:
                    required_vol = shapes.volume / target_vf
                    scale = float(np.cbrt(required_vol / cell_domain.volume))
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
            cell_domain = CellDomain2D(bounds=cfg.domain.bounds)
            shapes = initialise_shapes_2d(
                cell_domain,
                cfg.shapes,
                rng=rng,
                init_method=cfg.solver.init_method,
            )
            if cfg.packing.adjust_bounds_to_exact_vf:
                target_vf = sum(s.volume_fraction for s in cfg.shapes)
                if target_vf > 0.0:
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

        cell = Cell(cell_domain, shapes)
        if cfg.packing.periodicity:
            cell = cell.make_periodic()
        cells.append(cell)
    return cells


def run_generation_in_memory(
    yaml_text: str,
    custom_shape_filename: str | None = None,
    custom_shape_code: str | None = None,
    progress_callback: Callable[[int, int, int, int, float, float], bool | None]
    | None = None,
    on_cell_complete: Callable[[CellGenerationRecord], None] | None = None,
) -> list[CellGenerationRecord]:
    """
    Execute full 2D or 3D cell generation and optimization in memory without writing files.

    Parameters
    ----------
    yaml_text : str
        Raw YAML configuration text.
    custom_shape_filename : str or None, optional
        Filename for inline custom shape code.
    custom_shape_code : str or None, optional
        Python source defining custom shapes.
    progress_callback : callable, optional
        Progress callback invoked during NM-SPG iterations.
    on_cell_complete : callable, optional
        Callback invoked as soon as each cell in the batch completes.

    Returns
    -------
    list of CellGenerationRecord
        Records containing initial cells, final cells, solver histories, and timing.
    """
    with tempfile.TemporaryDirectory() as tmp:
        raw_cfg, _ = _load_yaml_and_config(
            yaml_text,
            Path(tmp),
            custom_shape_filename=custom_shape_filename,
            custom_shape_code=custom_shape_code,
        )
        temp_cfg_path = Path(tmp) / "ui_config.yaml"
        temp_cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

        return generate_cell_2d_detailed(
            temp_cfg_path,
            export_files=False,
            p_bar=False,
            progress_callback=progress_callback,
            on_cell_complete=on_cell_complete,
        )


def _array_to_png_bytes(arr: np.ndarray, dpi: int = 120) -> bytes:
    """Encode a 2D grayscale or 3D RGB uint8 NumPy array directly into PNG bytes."""
    import matplotlib.image as mpimg

    buf = io.BytesIO()
    if arr.ndim == 2:
        mpimg.imsave(buf, arr, cmap="gray", vmin=0, vmax=255, format="png")
    else:
        mpimg.imsave(buf, arr, format="png")
    return buf.getvalue()


def bytes_to_data_url(data: bytes, mime_type: str = "image/png") -> str:
    """
    Encode binary image or payload bytes into a base64 ``data:`` URL.

    Parameters
    ----------
    data : bytes
        Raw binary payload to encode.
    mime_type : str, optional
        MIME type embedded in the data URL header (default: ``'image/png'``).

    Returns
    -------
    str
        Base64-encoded ``data:<mime_type>;base64,...`` URI suitable for HTML
        ``<img>`` tags.
    """
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _draw_contact_circles(ax: Any, cell: Cell, offset_x: float = 0.0, offset_y: float = 0.0) -> None:
    """Overlay shape approximation circles onto a Matplotlib Axes."""
    for shape in cell.shapes:
        for cx, cy, rad in get_shape_circles(shape):
            circle_patch = MplCircle(
                (float(cx) + offset_x, float(cy) + offset_y),
                float(rad),
                fill=False,
                edgecolor="#22d3ee",
                linewidth=0.8,
                alpha=0.8,
            )
            ax.add_patch(circle_patch)


def render_cell_png_bytes(
    cell: Cell,
    *,
    mode: str = "final",
    initial_cell: Cell | None = None,
    periodic_tile: bool = False,
    show_contact_circles: bool = False,
    background: Any = 0,
    foreground: Any = 255,
    size: tuple[int, int] = (512, 512),
    dpi: int = 120,
) -> bytes:
    """
    Render a 2D unit cell preview as PNG bytes in memory.

    Supports single-cell views (``'final'`` or ``'initial'``), side-by-side
    comparison (``'side_by_side'``), 2x2 periodic seam tiling, and optional
    contact-circle approximation overlays.

    Parameters
    ----------
    cell : Cell
        Primary cell to render.
    mode : {'final', 'initial', 'side_by_side'}, optional
        Viewing mode (default: ``'final'``).
    initial_cell : Cell or None, optional
        Initial cell used when ``mode`` is ``'initial'`` or ``'side_by_side'``.
    periodic_tile : bool, optional
        If True, replicates the view into a 2x2 periodic grid (default: False).
    show_contact_circles : bool, optional
        If True, overlays the circle decompositions used by overlap optimization.
    background : Any, optional
        Background color specification (default: 0).
    foreground : Any, optional
        Inclusion foreground color specification (default: 255).
    size : tuple of (int, int), optional
        Pixel resolution for rasterization (default: (512, 512)).
    dpi : int, optional
        Figure DPI for annotated overlays (default: 120).

    Returns
    -------
    bytes
        PNG-encoded image bytes.
    """
    plot_kwargs = {
        "size": size,
        "background": background,
        "foreground": foreground,
        "dpi": dpi,
    }

    if mode == "side_by_side" and initial_cell is not None:
        img_init = initial_cell.plot(f_path=None, **plot_kwargs)
        img_final = cell.plot(f_path=None, **plot_kwargs)

        fig = Figure(figsize=(10.5, 5.2), dpi=dpi, facecolor="#ffffff")
        FigureCanvasAgg(fig)
        for ax_idx, (sub_cell, sub_img, title) in enumerate(
            [
                (initial_cell, img_init, "Initial Packing"),
                (cell, img_final, "Final Optimised"),
            ],
            start=1,
        ):
            ax = fig.add_subplot(1, 2, ax_idx)
            x_min, x_max = sub_cell.domain.x_bounds
            y_min, y_max = sub_cell.domain.y_bounds
            cmap = "gray" if sub_img.ndim == 2 else None
            ax.imshow(
                sub_img,
                cmap=cmap,
                vmin=0 if cmap else None,
                vmax=255 if cmap else None,
                origin="upper",
                extent=(x_min, x_max, y_min, y_max),
            )
            if show_contact_circles:
                _draw_contact_circles(ax, sub_cell)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal")

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        return buf.getvalue()

    target_cell = initial_cell if (mode == "initial" and initial_cell is not None) else cell
    img = target_cell.plot(f_path=None, **plot_kwargs)

    if not periodic_tile and not show_contact_circles:
        return _array_to_png_bytes(img, dpi=dpi)

    x_min, x_max = target_cell.domain.x_bounds
    y_min, y_max = target_cell.domain.y_bounds
    lx = x_max - x_min
    ly = y_max - y_min

    fig = Figure(figsize=(6.0, 6.0), dpi=dpi, facecolor="#ffffff")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    if periodic_tile:
        row_img = np.concatenate([img, img], axis=1)
        tiled_img = np.concatenate([row_img, row_img], axis=0)
        cmap = "gray" if tiled_img.ndim == 2 else None
        ax.imshow(
            tiled_img,
            cmap=cmap,
            vmin=0 if cmap else None,
            vmax=255 if cmap else None,
            origin="upper",
            extent=(x_min, x_min + 2.0 * lx, y_min, y_min + 2.0 * ly),
        )
        ax.axvline(x_max, color="#f59e0b", linestyle="--", linewidth=1.2, alpha=0.9)
        ax.axhline(y_max, color="#f59e0b", linestyle="--", linewidth=1.2, alpha=0.9)
        if show_contact_circles:
            for ox in (0.0, lx):
                for oy in (0.0, ly):
                    _draw_contact_circles(ax, target_cell, offset_x=ox, offset_y=oy)
        ax.set_title("2x2 Periodic Tiling", fontsize=11, fontweight="bold")
    else:
        cmap = "gray" if img.ndim == 2 else None
        ax.imshow(
            img,
            cmap=cmap,
            vmin=0 if cmap else None,
            vmax=255 if cmap else None,
            origin="upper",
            extent=(x_min, x_max, y_min, y_max),
        )
        if show_contact_circles:
            _draw_contact_circles(ax, target_cell)
        ax.set_title("Contact Circle Approximations", fontsize=11, fontweight="bold")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()


def render_convergence_png_bytes(sol: OptimisationResult, dpi: int = 120) -> bytes:
    """
    Render NM-SPG objective value and gradient norm histories to PNG bytes.

    Parameters
    ----------
    sol : OptimisationResult
        Optimization result containing ``f_history`` and ``g_norm_history``.
    dpi : int, optional
        Output figure DPI (default: 120).

    Returns
    -------
    bytes
        PNG-encoded figure bytes.
    """
    fig = Figure(figsize=(9.5, 4.8), dpi=dpi, facecolor="#ffffff")
    FigureCanvasAgg(fig)
    ax_f = fig.add_subplot(2, 1, 1)
    ax_g = fig.add_subplot(2, 1, 2)

    f_hist = sol.f_history or []
    g_hist = sol.g_norm_history or []

    if f_hist:
        ax_f.plot(range(len(f_hist)), f_hist, color="#dc2626", lw=1.6, label="Objective f(x)")
        if any(v > 0 for v in f_hist):
            ax_f.set_yscale("log")
        ax_f.legend(loc="upper right")
    ax_f.set_ylabel("f(x)")
    ax_f.grid(True, alpha=0.3)

    if g_hist:
        ax_g.plot(
            range(len(g_hist)),
            g_hist,
            color="#1e293b",
            lw=1.6,
            label=r"Gradient norm $\|g\|_\infty$",
        )
        if any(v > 0 for v in g_hist):
            ax_g.set_yscale("log")
        ax_g.legend(loc="upper right")
    ax_g.set_xlabel("Iteration")
    ax_g.set_ylabel(r"$\|g\|_\infty$")
    ax_g.grid(True, alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue()


def populate_3d_plotter(
    plotter: Any,
    cell: Cell,
    *,
    periodic_tile: bool = False,
    show_domain_box: bool = True,
    show_matrix: bool = True,
    matrix_opacity: float = 1.0,
    clip_to_bounds: bool = True,
    slice_axis: str | None = None,
    slice_position: float = 0.5,
    slice_mode: str = "cutaway",
    opacity: float = 1.0,
    background: Any = 20,
    foreground: Any = 235,
    extrude_thickness: float | None = None,
) -> None:
    """
    Populate a PyVista plotter with a 3D or extruded 2D cell for interactive Trame viewing.

    Parameters
    ----------
    plotter : pyvista.Plotter
        Target PyVista plotter instance bound to the UI viewport.
    cell : Cell
        3D unit cell, or 2D unit cell when ``extrude_thickness`` is provided.
    periodic_tile : bool, optional
        If True, replicates a 3D unit cell into a 2x2x2 grid or an extruded 2D
        cell into a 2x2 grid (default: False).
    show_domain_box : bool, optional
        Whether to render the domain wireframe box (default: True).
    show_matrix : bool, optional
        Whether to render the translucent base matrix volume inside the bounding
        box (default: True).
    matrix_opacity : float, optional
        Opacity of the base matrix volume in ``[0.05, 1.0]`` (default: 1.0).
    clip_to_bounds : bool, optional
        Whether to trim inclusions protruding outside the bounding box (default: True).
    slice_axis : {'x', 'y', 'z'} or None, optional
        Optional coordinate axis normal for planar slicing (default: None).
    slice_position : float, optional
        Normalized slice plane position in ``[0, 1]`` along ``slice_axis``
        (default: 0.5).
    slice_mode : {'cutaway', 'section'}, optional
        Planar slicing mode (default: ``'cutaway'``).
    opacity : float, optional
        Inclusion mesh opacity in ``(0, 1]`` (default: 1.0).
    background : Any, optional
        Viewport background color (default: 20).
    foreground : Any, optional
        Primary inclusion color (default: 235).
    extrude_thickness : float or None, optional
        Optional extrusion thickness along ``+Z`` for 2D cells. When ``cell``
        is 2D and this is ``None``, defaults to ``1.0``.
    """
    sp3d = CellPlotter3D(background=background, foreground=foreground)
    thickness: float | None = None
    bounds: Any = cell.domain.domain
    if cell.dimension == 2:
        thickness = float(extrude_thickness if extrude_thickness is not None else 1.0)
        if thickness <= 0.0:
            raise ValueError(f"Extrusion thickness must be > 0, got {thickness}.")
        x_min, x_max = cell.domain.x_bounds
        y_min, y_max = cell.domain.y_bounds
        bounds = Bounds3DCuboid(x_min, y_min, 0.0, x_max, y_max, thickness)

    sp3d.populate_plotter(
        plotter,
        list(cell.shapes),
        bounds=bounds,
        show_domain_box=show_domain_box,
        show_matrix=show_matrix,
        matrix_opacity=matrix_opacity,
        clip_to_bounds=clip_to_bounds,
        slice_axis=slice_axis,
        slice_position=slice_position,
        slice_mode=slice_mode,
        opacity=opacity,
        periodic_tile=periodic_tile,
        extrude_thickness=thickness,
    )


def compute_cell_metrics(
    cell: Cell, record: CellGenerationRecord | None = None
) -> dict[str, Any]:
    """
    Compute geometric, volume-fraction, and solver diagnostics for a unit cell.

    Parameters
    ----------
    cell : Cell
        Target cell to inspect.
    record : CellGenerationRecord or None, optional
        Optional generation record supplying solver statistics.

    Returns
    -------
    dict[str, Any]
        Dictionary of summary metrics ready for UI display.
    """
    counts = {cls.__name__: cnt for cls, cnt in cell.shapes.get_count().items()}
    x_min, x_max = cell.domain.x_bounds
    y_min, y_max = cell.domain.y_bounds
    if cell.dimension == 3 and isinstance(cell.shapes, Inclusions3D):
        z_min, z_max = cell.domain.z_bounds
        bounds_str = (
            f"[{x_min:g}, {x_max:g}] x [{y_min:g}, {y_max:g}] x [{z_min:g}, {z_max:g}]"
        )
        domain_measure = round(float(cell.domain.volume), 4)
        realized_vf = round(float(cell.shapes.volume_fraction(cell.domain.volume)), 4)
    else:
        bounds_str = f"[{x_min:g}, {x_max:g}] x [{y_min:g}, {y_max:g}]"
        domain_measure = round(float(cell.domain.area), 4)
        realized_vf = round(float(cell.shapes.area_fraction(cell.domain.area)), 4)

    metrics: dict[str, Any] = {
        "dimension": cell.dimension,
        "bounds": bounds_str,
        "domain_area": domain_measure,
        "total_inclusions": len(cell.shapes),
        "primary_inclusions": len(cell.primary_shapes),
        "periodic_copies": len(cell.periodic_shapes),
        "realized_vf": realized_vf,
        "phase_counts": counts,
        "bbox_overlaps": len(cell.shapes.get_bbox_overlap_pairs()),
    }
    if record is not None:
        sol = record.optimisation_result
        final_f = sol.f_history[-1] if sol.f_history else float("nan")
        metrics.update(
            {
                "index": record.index,
                "seed": record.seed,
                "status": sol.status,
                "failure_message": sol.failure_message,
                "iter_count": sol.iter_count,
                "final_f": f"{final_f:.3e}",
                "elapsed_seconds": round(record.elapsed_seconds, 3),
            }
        )
    return metrics


def _fmt_stat(val: float | None, fmt_spec: str = ".4f") -> str:
    """Format an optional finite float for UI display cards."""
    if val is None or not np.isfinite(val):
        return "N/A"
    return format(float(val), fmt_spec)


def format_ui_statistics_summary(
    stats_obj: CellStatistics | BatchStatistics,
) -> dict[str, Any]:
    """
    Build formatted KPI summary fields for either single-cell or combined RVE metrics.
    """
    s = stats_obj.summary_dict()
    if isinstance(stats_obj, CellStatistics):
        cv_label = "c_va (Voronoi)" if stats_obj.dimension == 2 else "c_vv (Voronoi)"
        vor_cv_str = _fmt_stat(s["voronoi_cv"])
        nnd1_str = (
            f"{_fmt_stat(s['nnd1_norm_mean'], '.3f')} ± {_fmt_stat(s['nnd1_norm_std'], '.3f')}"
            if s["nnd1_norm_mean"] is not None
            else "N/A"
        )
        nnd2_str = (
            f"{_fmt_stat(s['nnd2_norm_mean'], '.3f')} ± {_fmt_stat(s['nnd2_norm_std'], '.3f')}"
            if s["nnd2_norm_mean"] is not None
            else "N/A"
        )
        ori_str = f"D={_fmt_stat(s['theta_ks_stat'], '.3f')} (p={_fmt_stat(s['theta_ks_pvalue'], '.3f')})"
        if s["phi_ks_pvalue"] is not None:
            ori_str += f" | phi p={_fmt_stat(s['phi_ks_pvalue'], '.3f')}"
        return {
            "scope": "cell",
            "dimension": stats_obj.dimension,
            "periodic_label": "Periodic" if stats_obj.periodic else "Non-periodic",
            "num_cells": 1,
            "voronoi_label": cv_label,
            "voronoi_cv_str": vor_cv_str,
            "nnd1_str": nnd1_str,
            "nnd2_str": nnd2_str,
            "orientation_str": ori_str,
            "g_peak_str": (
                f"{_fmt_stat(s['g_peak'], '.2f')} @ r/R={_fmt_stat(s['g_peak_r_norm'], '.2f')}"
                if s["g_peak"] is not None
                else "N/A"
            ),
            "g_tail_str": _fmt_stat(s["g_tail_mean"], ".3f"),
            "l_tail_str": _fmt_stat(s["l_tail_mean_norm"], ".4f"),
            "realized_vf_str": _fmt_stat(s["realized_vf"], ".4f"),
            "ref_radius_str": _fmt_stat(s["reference_radius"], ".4f"),
            "min_gap_str": _fmt_stat(s["min_surface_gap"], ".4f"),
            "overlaps_str": str(s["overlap_pair_count"]),
            "shape_factor_str": _fmt_stat(s["shape_factor_mean"], ".4f"),
            "raw": s,
        }

    cv_label = "Mean c_va (Voronoi)" if stats_obj.dimension == 2 else "Mean c_vv (Voronoi)"
    vor_cv_str = (
        f"{_fmt_stat(s['voronoi_cv_mean'])} ± {_fmt_stat(s['voronoi_cv_std'])}"
        if s["voronoi_cv_mean"] is not None
        else "N/A"
    )
    nnd1_str = (
        f"{_fmt_stat(s['nnd1_norm_mean'], '.3f')} ± {_fmt_stat(s['nnd1_norm_std'], '.3f')}"
        if s["nnd1_norm_mean"] is not None
        else "N/A"
    )
    nnd2_str = (
        f"{_fmt_stat(s['nnd2_norm_mean'], '.3f')} ± {_fmt_stat(s['nnd2_norm_std'], '.3f')}"
        if s["nnd2_norm_mean"] is not None
        else "N/A"
    )
    ori_str = f"D={_fmt_stat(s['theta_ks_stat'], '.3f')} (p={_fmt_stat(s['theta_ks_pvalue'], '.3f')})"
    if s["phi_ks_pvalue"] is not None:
        ori_str += f" | phi p={_fmt_stat(s['phi_ks_pvalue'], '.3f')}"
    return {
        "scope": "combined",
        "dimension": stats_obj.dimension,
        "periodic_label": "Periodic" if stats_obj.periodic else "Non-periodic",
        "num_cells": stats_obj.num_cells,
        "voronoi_label": cv_label,
        "voronoi_cv_str": vor_cv_str,
        "voronoi_pooled_str": _fmt_stat(s["voronoi_pooled_cv"]),
        "nnd1_str": nnd1_str,
        "nnd2_str": nnd2_str,
        "orientation_str": ori_str,
        "g_peak_str": (
            f"{_fmt_stat(s['g_peak'], '.2f')} @ r/R={_fmt_stat(s['g_peak_r_norm'], '.2f')}"
            if s["g_peak"] is not None
            else "N/A"
        ),
        "g_tail_str": _fmt_stat(s["g_tail_mean"], ".3f"),
        "l_tail_str": _fmt_stat(s["l_tail_mean_norm"], ".4f"),
        "realized_vf_str": f"{_fmt_stat(s['realized_vf_mean'], '.4f')} ± {_fmt_stat(s['realized_vf_std'], '.4f')}",
        "ref_radius_str": f"{_fmt_stat(s['reference_radius_mean'], '.4f')} ± {_fmt_stat(s['reference_radius_std'], '.4f')}",
        "min_gap_str": _fmt_stat(s["min_surface_gap_min"], ".4f"),
        "overlaps_str": f"{s['cells_with_overlaps']} cell(s)",
        "shape_factor_str": _fmt_stat(s["shape_factor_mean"], ".4f"),
        "raw": s,
    }


def _format_per_cell_table_rows(
    batch_stats: BatchStatistics,
) -> list[dict[str, Any]]:
    """Build display-ready per-cell summary rows for UI tables."""
    rows: list[dict[str, Any]] = []
    for pos, r in enumerate(batch_stats.per_cell_summaries):
        rows.append(
            {
                "pos": pos,
                "index": r.get("index", pos),
                "seed": r.get("seed") if r.get("seed") is not None else "-",
                "num_primary": r.get("num_primary", 0),
                "realized_vf": _fmt_stat(r.get("realized_vf"), ".4f"),
                "reference_radius": _fmt_stat(r.get("reference_radius"), ".4f"),
                "voronoi_cv": _fmt_stat(r.get("voronoi_cv"), ".4f"),
                "nnd1_norm_mean": _fmt_stat(r.get("nnd1_norm_mean"), ".3f"),
                "nnd2_norm_mean": _fmt_stat(r.get("nnd2_norm_mean"), ".3f"),
                "theta_ks_pvalue": _fmt_stat(r.get("theta_ks_pvalue"), ".3f"),
                "g_tail_mean": _fmt_stat(r.get("g_tail_mean"), ".3f"),
                "min_surface_gap": _fmt_stat(r.get("min_surface_gap"), ".4f"),
            }
        )
    return rows


def compute_ui_cell_statistics(
    cell: Cell,
    *,
    periodic: bool | None = None,
    r_max: float | None = None,
    n_bins: int = 60,
    index: int | None = None,
    seed: int | None = None,
    status: str | None = None,
    dpi: int = 130,
    plot_options: dict[str, dict[str, Any]] | None = None,
) -> tuple[CellStatistics, dict[str, Any], dict[str, str]]:
    """
    Compute single-cell statistical metrics and render PNG plot data URLs for the UI.
    """
    stats_obj = compute_cell_statistics(
        cell,
        periodic=periodic,
        r_max=r_max,
        n_bins=n_bins,
        include_voronoi_polygons=(cell.dimension == 2),
        index=index,
        seed=seed,
        status=status,
    )
    raw_plots = render_individual_stat_plots(
        stats_obj, cell=cell, dpi=dpi, plot_options=plot_options
    )
    plot_urls = {k: bytes_to_data_url(v) for k, v in raw_plots.items()}
    summary = format_ui_statistics_summary(stats_obj)
    return stats_obj, summary, plot_urls


def compute_ui_batch_statistics(
    cells: Sequence[Cell],
    *,
    periodic: bool | None = None,
    r_max: float | None = None,
    n_bins: int = 60,
    indices: Sequence[int] | None = None,
    seeds: Sequence[int | None] | None = None,
    statuses: Sequence[str | None] | None = None,
    dpi: int = 130,
    plot_options: dict[str, dict[str, Any]] | None = None,
) -> tuple[BatchStatistics, dict[str, Any], dict[str, str], list[dict[str, Any]]]:
    """
    Compute combined multi-RVE statistical metrics and plot data URLs for the UI.
    """
    batch_stats = compute_batch_statistics(
        cells,
        periodic=periodic,
        r_max=r_max,
        n_bins=n_bins,
        indices=indices,
        seeds=seeds,
        statuses=statuses,
        store_per_cell=True,
    )
    raw_plots = render_individual_stat_plots(
        batch_stats, cell=None, dpi=dpi, plot_options=plot_options
    )
    plot_urls = {k: bytes_to_data_url(v) for k, v in raw_plots.items()}
    summary = format_ui_statistics_summary(batch_stats)
    per_cell_rows = _format_per_cell_table_rows(batch_stats)
    return batch_stats, summary, plot_urls, per_cell_rows


def compute_ui_statistics_from_path(
    input_path: str | Path,
    *,
    indices: Sequence[int] | None = None,
    custom_shapes: Sequence[str | Path] | None = None,
    periodic: bool | None = None,
    r_max: float | None = None,
    n_bins: int = 60,
    num_workers: int = 1,
    dpi: int = 130,
    plot_options: dict[str, dict[str, Any]] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[CellStatistics | BatchStatistics, dict[str, Any], dict[str, str], list[dict[str, Any]]]:
    """
    Evaluate single-cell or combined batch statistics directly from a local file path.

    Intended for streaming ``.jsonl`` batches (or saved ``.json``/``.yaml``/``.pkl``
    bundles) without loading the entire file through browser WebSocket uploads.
    """
    path = Path(str(input_path).strip()).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}")

    stats_obj = compute_statistics_from_paths(
        [path],
        indices=indices,
        custom_shapes=custom_shapes,
        periodic=periodic,
        r_max=r_max,
        n_bins=n_bins,
        num_workers=num_workers,
        store_per_cell=True,
        on_progress=on_progress,
    )
    cell_for_voronoi: Cell | None = None
    if isinstance(stats_obj, CellStatistics):
        try:
            loaded = load_cells_from_path(path, custom_shapes=custom_shapes)
            if loaded:
                target_pos = indices[0] if indices else 0
                if 0 <= target_pos < len(loaded):
                    cell_for_voronoi = loaded[target_pos]["cell"]
        except Exception:
            cell_for_voronoi = None
        per_cell_rows = []
    else:
        per_cell_rows = _format_per_cell_table_rows(stats_obj)

    raw_plots = render_individual_stat_plots(
        stats_obj,
        cell=cell_for_voronoi,
        dpi=dpi,
        plot_options=plot_options,
    )
    plot_urls = {k: bytes_to_data_url(v) for k, v in raw_plots.items()}
    summary = format_ui_statistics_summary(stats_obj)
    return stats_obj, summary, plot_urls, per_cell_rows


def render_ui_single_stat_plot(
    stats_obj: CellStatistics | BatchStatistics,
    plot_key: str,
    *,
    cell: Cell | None = None,
    fmt: str = "png",
    options: dict[str, Any] | None = None,
) -> tuple[bytes, str]:
    """
    Render a single statistical validation figure in ``png``, ``pdf``, or ``svg``.
    """
    opts = options or {}
    fmt_l = str(fmt).lower().lstrip(".")
    data = render_single_stat_plot(
        stats_obj,
        plot_key,
        cell=cell,
        fmt=fmt_l,
        dpi=int(opts.get("dpi", 130)),
        show_grid=bool(opts.get("show_grid", True)),
        show_legend=bool(opts.get("show_legend", True)),
        show_particles=bool(opts.get("show_particles", True)),
        show_nnd2=bool(opts.get("show_nnd2", True)),
        show_csr=bool(opts.get("show_csr", True)),
    )
    return data, MIME_TYPES.get(fmt_l, "application/octet-stream")


def export_statistics_bytes(
    stats_obj: CellStatistics | BatchStatistics,
    fmt: str,
    *,
    cell: Cell | None = None,
    dpi: int = 150,
) -> tuple[bytes, str]:
    """
    Serialize single-cell or combined batch statistics to downloadable bytes.
    """
    import json

    fmt_l = fmt.lower().lstrip(".")
    mime = MIME_TYPES.get(fmt_l, "application/octet-stream")
    if fmt_l == "json":
        if isinstance(stats_obj, CellStatistics):
            payload = stats_obj.to_dict(include_arrays=True)
        else:
            payload = stats_obj.to_dict(include_arrays=True, include_per_cell=True)
        return json.dumps(payload, indent=2).encode("utf-8"), mime
    if fmt_l == "csv":
        return statistics_to_csv_bytes(stats_obj), mime
    if fmt_l in ("png", "pdf"):
        if isinstance(stats_obj, CellStatistics):
            data = plot_cell_statistics(
                stats_obj, f_path=None, cell=cell, fmt=fmt_l, dpi=dpi
            )
        else:
            data = plot_batch_statistics(
                stats_obj, f_path=None, fmt=fmt_l, dpi=dpi
            )
        assert isinstance(data, bytes)
        return data, mime
    raise ValueError(
        f"Unsupported statistics export format '{fmt}'. Expected 'json', 'csv', 'png', or 'pdf'."
    )


def export_cell_bytes(
    cell: Cell,
    fmt: str,
    *,
    plot_kwargs: dict[str, Any] | None = None,
    extrude_thickness: float | None = None,
    show_matrix: bool = True,
    matrix_opacity: float = 1.0,
    clip_to_bounds: bool = True,
    slice_axis: str | None = None,
    slice_position: float = 0.5,
    slice_mode: str = "cutaway",
    color_mode: str = "rgb",
) -> tuple[bytes, str]:
    """
    Serialize or render a Cell into downloadable bytes and a MIME type.

    Parameters
    ----------
    cell : Cell
        Cell to export.
    fmt : str
        Target format (``'png'``, ``'jpg'``, ``'pdf'``, ``'json'``, ``'yaml'``,
        ``'pkl'``, ``'npz'``, ``'vtk'``, ``'vtu'``, or ``'stl'``).
    plot_kwargs : dict, optional
        Plotting keyword arguments forwarded to :meth:`Cell.plot` for image formats.
    extrude_thickness : float or None, optional
        Extrusion thickness along ``+Z`` when exporting a 2D cell as a 3D mesh
        (``.vtk``, ``.vtu``, ``.stl``) or extruded 3D preview.
    show_matrix : bool, optional
        Whether to render the translucent base matrix box in 3D image exports.
    matrix_opacity : float, optional
        Base matrix opacity in 3D image exports (default: 1.0).
    clip_to_bounds : bool, optional
        Whether to trim protruding inclusions to the domain box in 3D image and
        mesh exports.
    slice_axis : {'x', 'y', 'z'} or None, optional
        Optional coordinate axis for planar slicing in 3D image exports.
    slice_position : float, optional
        Normalized slice plane position in ``[0, 1]`` (default: 0.5).
    slice_mode : {'cutaway', 'section'}, optional
        Planar slicing mode (default: ``'cutaway'``).

    Returns
    -------
    tuple of (bytes, str)
        ``(payload_bytes, mime_type)``.
    """
    fmt_l = fmt.lower().lstrip(".")
    mime = MIME_TYPES.get(fmt_l, "application/octet-stream")
    p_kwargs = dict(
        plot_kwargs
        or {"size": (512, 512), "background": 0, "foreground": 255, "dpi": 100}
    )

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / f"cell.{fmt_l}"
        if fmt_l in ("png", "jpg", "jpeg", "pdf", "npy", "npz"):
            if cell.dimension == 2 and extrude_thickness is not None:
                x_min, x_max = cell.domain.x_bounds
                y_min, y_max = cell.domain.y_bounds
                bounds_3d = Bounds3DCuboid(
                    x_min, y_min, 0.0, x_max, y_max, float(extrude_thickness)
                )
                img = CellPlotter3D(**p_kwargs).plot(
                    list(cell.shapes),
                    bounds=bounds_3d,
                    path=None if fmt_l in ("npy", "npz") else out_path,
                    extrude_thickness=float(extrude_thickness),
                    show_matrix=show_matrix,
                    matrix_opacity=matrix_opacity,
                    clip_to_bounds=clip_to_bounds,
                    slice_axis=slice_axis,
                    slice_position=slice_position,
                    slice_mode=slice_mode,
                )
            elif cell.dimension == 3:
                img = CellPlotter3D(**p_kwargs).plot(
                    list(cell.shapes),
                    bounds=cell.domain.domain,
                    path=None if fmt_l in ("npy", "npz") else out_path,
                    show_matrix=show_matrix,
                    matrix_opacity=matrix_opacity,
                    clip_to_bounds=clip_to_bounds,
                    slice_axis=slice_axis,
                    slice_position=slice_position,
                    slice_mode=slice_mode,
                )
            else:
                img = cell.plot(
                    f_path=None if fmt_l in ("npy", "npz") else out_path,
                    **p_kwargs,
                )
            if fmt_l in ("npy", "npz"):
                from ..plotter import save_rendered_image

                save_rendered_image(
                    img,
                    out_path,
                    dpi=int(p_kwargs.get("dpi", 100)),
                    color_mode=color_mode,
                    background=int(p_kwargs.get("background", 0))
                    if isinstance(p_kwargs.get("background", 0), int)
                    else 0,
                    foreground=int(p_kwargs.get("foreground", 255))
                    if isinstance(p_kwargs.get("foreground", 255), int)
                    else 255,
                )
        elif fmt_l in ("vtk", "vtu", "stl"):
            CellPlotter3D().save_mesh(
                cell,
                out_path,
                extrude_thickness=(
                    float(extrude_thickness if extrude_thickness is not None else 1.0)
                    if cell.dimension == 2
                    else None
                ),
                clip_to_bounds=clip_to_bounds,
            )
        else:
            cell.save(f_path=out_path, overwrite=True)
        return out_path.read_bytes(), mime


def export_batch_zip_bytes(
    records: list[CellGenerationRecord],
    yaml_text: str,
    formats: list[str] | None = None,
    *,
    bundle: bool = False,
    save_initial: bool = False,
    save_convergence_plot: bool = True,
    color_mode: str = "rgb",
    plot_kwargs: dict[str, Any] | None = None,
) -> bytes:
    """
    Package generated cells, optional initial states, optional convergence plots,
    and YAML config into a ZIP archive.

    When ``bundle=True``, writes ``batch.npy`` (``(N, C, H, W)`` ``uint8``),
    ``batch.npz`` (compressed ``images`` archive), ``batch.jsonl`` (minimal
    line-delimited records), ``batch.json``, ``batch.yaml``, or ``batch.pkl``
    matching the CLI batch output schema.
    """
    import json
    import pickle

    from ..plotter import convert_image_mode

    export_fmts = [f.lower().lstrip(".") for f in (formats or ["png", "json"])]
    p_kwargs = dict(
        plot_kwargs
        or {"size": (512, 512), "background": 0, "foreground": 255, "dpi": 100}
    )
    bg_val = (
        int(p_kwargs.get("background", 0))
        if isinstance(p_kwargs.get("background", 0), int)
        else 0
    )
    fg_val = (
        int(p_kwargs.get("foreground", 255))
        if isinstance(p_kwargs.get("foreground", 255), int)
        else 255
    )
    bundle_data_fmts = {"json", "jsonl", "pkl", "pickle", "yaml", "yml"}
    img_fmts = {"png", "jpg", "jpeg", "pdf", "npy", "npz"}

    def _write_cell_group(
        zf: zipfile.ZipFile,
        items: list[tuple[int, int, str, Cell]],
        *,
        prefix: str,
        file_stem: str,
    ) -> None:
        if not items:
            return
        want_bundle_img = bundle and any(f in ("npy", "npz") for f in export_fmts)
        want_bundle_data = bundle and any(f in bundle_data_fmts for f in export_fmts)
        stacked_imgs: list[np.ndarray] = []
        bundle_entries: list[dict[str, Any]] = []

        for idx, seed, status, cell in items:
            if want_bundle_img:
                rendered = cell.plot(f_path=None, **p_kwargs)
                stacked_imgs.append(
                    convert_image_mode(
                        rendered,
                        color_mode,
                        background=bg_val,
                        foreground=fg_val,
                    )
                )
            for fmt in export_fmts:
                if bundle and (fmt in ("npy", "npz") or fmt in bundle_data_fmts):
                    continue
                if fmt in img_fmts:
                    data, _ = export_cell_bytes(
                        cell,
                        fmt,
                        plot_kwargs=p_kwargs,
                        color_mode=color_mode,
                    )
                else:
                    data, _ = export_cell_bytes(
                        cell,
                        fmt,
                        plot_kwargs=p_kwargs,
                        color_mode=color_mode,
                    )
                zf.writestr(f"{file_stem}_{idx}.{fmt}", data)
            if want_bundle_data:
                bundle_entries.append(
                    {
                        "index": idx,
                        "seed": seed,
                        "status": status,
                        "cell": cell.to_dict(),
                    }
                )

        if want_bundle_img and stacked_imgs:
            arr = np.stack(stacked_imgs, axis=0)
            if "npy" in export_fmts:
                npy_buf = io.BytesIO()
                np.save(npy_buf, arr)
                zf.writestr(f"{prefix}.npy", npy_buf.getvalue())
            if "npz" in export_fmts:
                npz_buf = io.BytesIO()
                np.savez_compressed(npz_buf, images=arr)
                zf.writestr(f"{prefix}.npz", npz_buf.getvalue())

        if want_bundle_data and bundle_entries:
            if "jsonl" in export_fmts:
                lines = [
                    json.dumps(entry, separators=(",", ":"))
                    for entry in bundle_entries
                ]
                zf.writestr(f"{prefix}.jsonl", "\n".join(lines) + "\n")
            if any(f in ("json", "yaml", "yml", "pkl", "pickle") for f in export_fmts):
                payload = {
                    "dimension": items[0][3].dimension,
                    "num_cells": len(bundle_entries),
                    "cells": bundle_entries,
                }
                if "json" in export_fmts:
                    zf.writestr(
                        f"{prefix}.json",
                        json.dumps(payload, separators=(",", ":")),
                    )
                if "yaml" in export_fmts or "yml" in export_fmts:
                    ext = "yaml" if "yaml" in export_fmts else "yml"
                    zf.writestr(
                        f"{prefix}.{ext}",
                        yaml.safe_dump(payload, sort_keys=False),
                    )
                if "pkl" in export_fmts or "pickle" in export_fmts:
                    ext = "pkl" if "pkl" in export_fmts else "pickle"
                    zf.writestr(f"{prefix}.{ext}", pickle.dumps(payload))

    final_items = [
        (rec.index, rec.seed, rec.optimisation_result.status, rec.final_cell)
        for rec in records
    ]
    init_items = [
        (rec.index, rec.seed, "initial", rec.initial_cell)
        for rec in records
        if rec.initial_cell is not None
    ]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config.yaml", yaml_text)
        _write_cell_group(zf, final_items, prefix="batch", file_stem="final")
        if save_initial and init_items:
            _write_cell_group(
                zf, init_items, prefix="initial_batch", file_stem="initial"
            )
        if save_convergence_plot:
            for rec in records:
                conv_bytes = render_convergence_png_bytes(rec.optimisation_result)
                zf.writestr(f"fg_variation_{rec.index}.png", conv_bytes)
    return buf.getvalue()


def load_cells_from_bytes(
    filename: str,
    content: bytes,
    custom_shape_filename: str | None = None,
    custom_shape_code: str | None = None,
) -> list[dict[str, Any]]:
    """
    Deserialize one or more saved ``Cell`` instances from uploaded file bytes.

    Supports single-cell ``.json``, ``.yaml``, ``.yml``, ``.pkl``, ``.pickle``
    files as well as multi-cell ``batch.jsonl`` files.

    Returns
    -------
    list of dict
        Each entry contains ``{"index", "seed", "status", "cell"}``.
    """
    from ..batch import iter_batch_jsonl

    ext = Path(filename).suffix.lower() or ".json"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        _materialize_custom_shapes(
            tmp_dir,
            custom_shape_filename=custom_shape_filename,
            custom_shape_code=custom_shape_code,
        )
        file_path = tmp_dir / f"uploaded{ext}"
        file_path.write_bytes(content)
        if ext == ".jsonl":
            entries: list[dict[str, Any]] = []
            for pos, rec in enumerate(iter_batch_jsonl(file_path)):
                if isinstance(rec, dict) and "cell" in rec and "domain" not in rec:
                    entries.append(
                        {
                            "index": int(rec.get("index", pos)),
                            "seed": rec.get("seed"),
                            "status": rec.get("status"),
                            "cell": Cell.from_dict(rec["cell"]),
                        }
                    )
                else:
                    entries.append(
                        {
                            "index": pos,
                            "seed": None,
                            "status": None,
                            "cell": Cell.from_dict(rec),
                        }
                    )
            if not entries:
                raise ValueError(f"JSONL file '{filename}' is empty.")
            return entries
        return [
            {
                "index": 0,
                "seed": None,
                "status": None,
                "cell": Cell.load(file_path),
            }
        ]


def load_cell_from_bytes(
    filename: str,
    content: bytes,
    custom_shape_filename: str | None = None,
    custom_shape_code: str | None = None,
) -> Cell:
    """
    Deserialize a saved Cell from uploaded file bytes.
    """
    return load_cells_from_bytes(
        filename,
        content,
        custom_shape_filename=custom_shape_filename,
        custom_shape_code=custom_shape_code,
    )[0]["cell"]


def load_cells_from_path(
    file_path: str | Path,
    *,
    custom_shapes: Sequence[str | Path] | None = None,
    custom_shape_filename: str | None = None,
    custom_shape_code: str | None = None,
) -> list[dict[str, Any]]:
    """
    Load one or more saved ``Cell`` instances from a local file path.

    Supports ``.json``, ``.jsonl``, ``.yaml``, ``.yml``, ``.pkl``, and ``.pickle``.
    """
    from ..batch import iter_batch_jsonl

    path = Path(str(file_path).strip()).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    for cs_path in custom_shapes or ():
        cs = Path(str(cs_path).strip()).expanduser()
        if cs.is_file():
            ShapeRegistry.load_file(cs)

    if custom_shape_code and custom_shape_code.strip():
        with tempfile.TemporaryDirectory() as tmp:
            _materialize_custom_shapes(
                Path(tmp),
                custom_shape_filename=custom_shape_filename,
                custom_shape_code=custom_shape_code,
            )

    ext = path.suffix.lower()
    if ext == ".jsonl":
        entries: list[dict[str, Any]] = []
        for pos, rec in enumerate(iter_batch_jsonl(path)):
            if isinstance(rec, dict) and "cell" in rec and "domain" not in rec:
                entries.append(
                    {
                        "index": int(rec.get("index", pos)),
                        "seed": rec.get("seed"),
                        "status": rec.get("status"),
                        "cell": Cell.from_dict(rec["cell"]),
                    }
                )
            else:
                entries.append(
                    {
                        "index": pos,
                        "seed": None,
                        "status": None,
                        "cell": Cell.from_dict(rec),
                    }
                )
        if not entries:
            raise ValueError(f"JSONL file '{path}' is empty.")
        return entries

    return [
        {
            "index": 0,
            "seed": None,
            "status": None,
            "cell": Cell.load(path),
        }
    ]


def inspect_export_source(
    input_path: str | Path, *, key: str = "images"
) -> dict[str, Any]:
    """
    Inspect a local ``.npz``, ``.npy``, or ``.jsonl`` file without loading image data.
    """
    from ..batch import _inspect_batch_image_header, count_jsonl_records

    path = Path(str(input_path).strip()).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    ext = path.suffix.lower()
    if ext == ".jsonl":
        count = count_jsonl_records(path)
        return {
            "kind": "jsonl",
            "count": count,
            "shape": None,
            "message": f"JSONL batch: {count} cell record(s) (vector geometry — can re-render to any size/mode).",
        }
    if ext in (".npz", ".npy"):
        n, c, h, w = _inspect_batch_image_header(path, key=key)
        mode_hint = "rgb" if c == 3 else "grayscale/binary"
        return {
            "kind": ext.lstrip("."),
            "count": n,
            "shape": (n, c, h, w),
            "message": f"{ext.upper().lstrip('.')} image archive: shape=({n}, {c}, {h}, {w}), uint8 ({mode_hint}).",
        }
    raise ValueError(
        f"Unsupported input format '{ext}'. Expected '.npz', '.npy', or '.jsonl'."
    )


def build_export_cli_command(
    *,
    input_path: str,
    output_path: str = "",
    fmt: str = "png",
    prefix: str = "",
    key: str = "images",
    selection_mode: str = "all",
    selection_value: str = "",
    size_w: int = 512,
    size_h: int = 512,
    color_mode: str = "rgb",
    background: int = 0,
    facecolor: int = 255,
    dpi: int = 100,
    custom_shapes_path: str = "",
    workers: int = 1,
    compress_level: int = 3,
    quality: int = 95,
    overwrite: bool = False,
    progress: bool = True,
) -> str:
    """Build the shell-quoted ``kanam export ...`` command matching the UI options."""
    import shlex

    in_str = input_path.strip() or "path/to/batch.npz"
    is_jsonl = Path(in_str).suffix.lower() == ".jsonl"
    parts = ["kanam", "export", shlex.quote(in_str)]

    if output_path.strip():
        parts.extend(["-o", shlex.quote(output_path.strip())])
    parts.extend(["-f", fmt])

    if prefix.strip():
        parts.extend(["--prefix", shlex.quote(prefix.strip())])
    if not is_jsonl and Path(in_str).suffix.lower() == ".npz" and key.strip() and key.strip() != "images":
        parts.extend(["--key", shlex.quote(key.strip())])

    if is_jsonl:
        parts.extend(["--size", str(int(size_w)), str(int(size_h))])
        if color_mode != "rgb":
            parts.extend(["--color-mode", color_mode])
        if int(background) != 0:
            parts.extend(["--background", str(int(background))])
        if int(facecolor) != 255:
            parts.extend(["--facecolor", str(int(facecolor))])
        if int(dpi) != 100:
            parts.extend(["--dpi", str(int(dpi))])
        if custom_shapes_path.strip():
            parts.extend(["--custom-shapes", shlex.quote(custom_shapes_path.strip())])

    if selection_mode == "range" and selection_value.strip():
        parts.extend(["--range", shlex.quote(selection_value.strip())])
    elif selection_mode == "indices" and selection_value.strip():
        parts.extend(["--indices", shlex.quote(selection_value.strip())])

    if int(workers) != 1:
        parts.extend(["--workers", str(int(workers))])
    if is_jsonl and progress:
        parts.append("--progress")
    if fmt == "png" and int(compress_level) != 3:
        parts.extend(["--compress-level", str(int(compress_level))])
    if fmt in ("jpg", "jpeg", "webp") and int(quality) != 95:
        parts.extend(["--quality", str(int(quality))])
    if overwrite:
        parts.append("--overwrite")

    return " ".join(parts)


def _format_file_size(num_bytes: int) -> str:
    """Format a byte count into a short human-readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def list_dir_entries(
    directory: str | Path | None = None,
    *,
    extensions: Sequence[str] | None = None,
    dirs_only: bool = False,
) -> dict[str, Any]:
    """
    List subdirectories and optionally extension-filtered files for the in-app
    file browser dialog (works everywhere without tkinter/zenity).
    """
    target = (
        Path(str(directory)).expanduser()
        if directory and str(directory).strip()
        else Path.cwd()
    )
    if target.is_file():
        target = target.parent
    resolved = target.resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(f"Directory not found: {resolved}")

    ext_set = (
        {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
        if extensions
        else None
    )
    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    for entry in resolved.iterdir():
        try:
            is_dir = entry.is_dir()
        except OSError:
            continue
        if is_dir:
            dirs.append(
                {
                    "name": entry.name,
                    "path": str(entry),
                    "is_dir": True,
                    "size_str": "",
                }
            )
        elif not dirs_only:
            if ext_set is not None and entry.suffix.lower() not in ext_set:
                continue
            try:
                size_str = _format_file_size(entry.stat().st_size)
            except OSError:
                size_str = ""
            files.append(
                {
                    "name": entry.name,
                    "path": str(entry),
                    "is_dir": False,
                    "size_str": size_str,
                }
            )

    dirs.sort(key=lambda d: d["name"].lower())
    files.sort(key=lambda f: f["name"].lower())
    parent_dir = str(resolved.parent) if resolved.parent != resolved else None
    return {
        "current_dir": str(resolved),
        "parent_dir": parent_dir,
        "entries": dirs + files,
    }

