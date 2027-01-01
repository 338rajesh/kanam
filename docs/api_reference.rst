.. _api_reference:

=============
API Reference
=============

This document details the complete public Python API of Kanam. All classes and functions are fully documented with NumPy style docstrings and type annotations.

Modules Overview
================

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Module
     - Description
   * - :doc:`api/top_level`
     - Core high-level package exports: :class:`~kanam.cell.Cell`, :class:`~kanam.cell.CellDomain2D`, :class:`~kanam.cell_3d.CellDomain3D`, :class:`~kanam.shapes_3d.Sphere`, :func:`~kanam.main.generate_cell_2d`, :func:`~kanam.main.generate_cell_3d`, and :class:`~kanam.config.KanamConfig`.
   * - :doc:`api/cell`
     - 2D domain bounds, inclusion containers, position samplers, and unified 2D/3D :class:`~kanam.cell.Cell` representation.
   * - :doc:`api/shapes_3d`
     - 3D cuboid bounds, Euler XYZ 6-DOF poses, :class:`~kanam.shapes_3d.Shape3D`, and :class:`~kanam.shapes_3d.Sphere`.
   * - :doc:`api/cell_3d`
     - 3D cuboid domains, 3D inclusion containers, QMC/stochastic samplers, and 26-neighbor periodic boundary utilities.
   * - :doc:`api/config`
     - Configuration schemas, dataclasses, and YAML/JSON deserializers.
   * - :doc:`api/optim`
     - Optimization problem formulations and the Non-monotone Spectral Projected Gradient (:func:`~kanam.optim.nmspg`) solver.
   * - :doc:`api/overlap_optim`
     - 2D/3D overlap potential formulation, broad-phase $k$-d tree accelerated search, and 5-DOF / 6-DOF analytic gradients.
   * - :doc:`api/plotter`
     - 2D Matplotlib and 3D PyVista rendering engines (including 2D-to-3D extrusion and VTK/VTU/STL mesh export).
   * - :doc:`api/stats`
     - Single-cell and combined multi-RVE statistical validation metrics (Voronoi CV, NND, orientation CDF, Ripley's $K/L$, RDF $G(r)$).
   * - :doc:`api/registry`
     - Dynamic custom shape registry and loader for 2D and 3D shapes.
   * - :doc:`api/profiler`
     - Deterministic profiling context managers, runtime reports, and stats dumpers.
   * - :doc:`api/utils`
     - Statistical distribution samplers, signature parsers, and convergence plotting helpers.
   * - :doc:`api/main`
     - CLI parsing, 2D/3D workflow pipeline orchestration, and multi-format exporters.
   * - :doc:`api/ui`
     - Interactive Trame web studio launcher, presets, PyVista/2D viewport components, and UI backend helpers.

.. toctree::
   :maxdepth: 1
   :caption: API Modules
   :hidden:

   api/top_level
   api/cell
   api/shapes_3d
   api/cell_3d
   api/config
   api/optim
   api/overlap_optim
   api/plotter
   api/stats
   api/registry
   api/profiler
   api/utils
   api/main
   api/ui
