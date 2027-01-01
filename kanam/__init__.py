"""
Kanam: Microstructure and Representative Volume Element (RVE) Generation.
==============================================================================

Kanam is a high-performance Python package for generating 2D and 3D
geometric domains packed with inclusions of arbitrary shapes, sizes, and
orientations according to prescribed volume fractions and statistical distributions.

Features
--------
- Flexible shape definitions: built-in 2D ``Circle`` / ``Ellipse`` (via ``gbox``),
  3D ``Sphere`` (via :class:`~kanam.shapes_3d.Sphere`), and user-defined custom
  2D/3D shapes via ``@register_shape``.
- Advanced spatial initialisation: uniform, Latin Hypercube Sampling (LHS), and
  Sobol low-discrepancy sequences.
- Robust overlap resolution: Non-monotone Spectral Projected Gradient (NM-SPG)
  optimization with Barzilai-Borwein step lengths, $k$-d tree accelerated contact
  potential calculations, and 5-DOF / 6-DOF 3D kinematics.
- Strict periodic boundary conditions (PBC) with automatic boundary wrapping and
  2D (8-neighbor) / 3D (26-neighbor) ghost shape generation.
- Integrated 2D (Matplotlib) and 3D (PyVista, including 2D-to-3D extrusion)
  visualization, profiling, and serialization (JSON, YAML, Pickle, NPZ, VTK, VTU, STL).
- Optional Trame + Vuetify 3 interactive web UI (``kanam[ui]`` / ``kanam-ui``)
  for live YAML validation, asynchronous 2D/3D optimization, interactive PyVista
  rendering, 2D extrusion, multi-cell inspection, and exports.

Exported Symbols
----------------
Cell : class
    Host microstructure cell containing 2D or 3D domain bounds and inclusions.
CellDomain2D : class
    2D rectangular spatial bounding domain for unit cells.
CellDomain3D : class
    3D cuboid spatial bounding domain for unit cells.
Bounds3DCuboid : class
    3D axis-aligned cuboid bounds container.
Shape3D : class
    Abstract base class for 3D inclusion geometries.
Sphere : class
    3D spherical inclusion shape.
generate_cell : function
    Alias for :func:`generate_cell_2d` dispatching both 2D and 3D configs.
generate_cell_2d : function
    Programmatic API entry point to generate 2D (or configured 3D) cells.
generate_cell_3d : function
    Programmatic API entry point for 3D unit cells.
KanamConfig : class
    Validated data container for complete task configurations.
CellPlotter : class
    2D Matplotlib visualization engine supporting native and custom shapes.
CellPlotter3D : class
    3D PyVista visualization and mesh export engine (including 2D extrusion).
Profiler : class
    Context manager for performance profiling and hotspot analysis.
profile_function : function
    Decorator for targeted function execution profiling.
ShapeRegistry : class
    Global registry for built-in and user-defined 2D/3D shape classes.
register_shape : function
    Decorator to register a custom shape class with Kanam.

Examples
--------
Programmatically generate a periodic unit cell:

>>> from kanam import generate_cell
>>> cells = generate_cell("config.yaml")
>>> initial_cell, final_cell = cells[0]
>>> final_cell.plot("microstructure.png")
"""

from .batch import (
    count_jsonl_records,
    export_batch_images,
    iter_batch_images,
    iter_batch_jsonl,
    load_batch_cells,
    load_batch_images,
    load_batch_jsonl,
    render_batch_jsonl,
)
from .cell import Cell, CellDomain2D, CellDomain3D
from .config import KanamConfig
from .main import (
    CellSummary,
    generate_batch,
    generate_cell,
    generate_cell_2d,
    generate_cell_3d,
)
from .plotter import CellPlotter, CellPlotter3D
from .profiler import Profiler, profile_function
from .registry import ShapeRegistry, register_shape
from .shapes_3d import Bounds3DCuboid, Shape3D, Sphere
from .stats import (
    BatchStatistics,
    CellStatistics,
    compute_batch_statistics,
    compute_cell_statistics,
    plot_batch_statistics,
    plot_cell_statistics,
)

__all__ = [
    "BatchStatistics",
    "Bounds3DCuboid",
    "Cell",
    "CellDomain2D",
    "CellDomain3D",
    "CellPlotter",
    "CellPlotter3D",
    "CellStatistics",
    "CellSummary",
    "KanamConfig",
    "Profiler",
    "Shape3D",
    "ShapeRegistry",
    "Sphere",
    "compute_batch_statistics",
    "compute_cell_statistics",
    "count_jsonl_records",
    "export_batch_images",
    "generate_batch",
    "generate_cell",
    "generate_cell_2d",
    "generate_cell_3d",
    "iter_batch_images",
    "iter_batch_jsonl",
    "load_batch_cells",
    "load_batch_images",
    "load_batch_jsonl",
    "plot_batch_statistics",
    "plot_cell_statistics",
    "profile_function",
    "register_shape",
    "render_batch_jsonl",
]
