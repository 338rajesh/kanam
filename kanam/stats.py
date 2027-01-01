"""
Statistical Validation & Spatial Metrics for Microstructure Cells / RVEs.
=========================================================================

Implements the single-RVE and multi-RVE ensemble statistical validation metrics
described in Nakka et al. (2022) and Nakka (2023):

1. **Voronoi Tessellation & Region Area / Volume Variation** ($c_{va}$ in 2D,
   $c_{vv}$ in 3D) measuring immediate-neighborhood spatial homogeneity.
2. **Nearest Neighbour Distance Distributions** ($\\mathrm{NND}_1$,
   $\\mathrm{NND}_2$) with Gaussian KDE PDFs (Scott's bandwidth).
3. **Nearest Neighbour Orientation CDF** (azimuthal $\\theta \\in [0^\\circ, 360^\\circ)$
   in 2D/3D and polar $\\phi \\in [0^\\circ, 180^\\circ]$ in 3D) compared against
   Complete Spatial Randomness (CSR) via empirical CDF and Kolmogorov-Smirnov tests.
4. **Ripley's $K(r)$ and Residual Ripley's $K$ Function $L(r)$** with exact
   periodic boundary replication or non-periodic translation edge correction.
5. **Radial Distribution Function (Pair Correlation Function) $G(r)$** measuring
   local pair density relative to CSR ($G(r) \\to 1$ at long range).

All metrics support both 2D and 3D cells, periodic and non-periodic boundary
conditions, single-cell diagnostics, and combined multi-RVE ensembles.
"""

from __future__ import annotations

import csv
import io
import json
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gbox as gb
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle as MplCircle
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Rectangle as MplRectangle
from scipy import stats
from scipy.spatial import ConvexHull, Delaunay, HalfspaceIntersection, Voronoi, cKDTree

from .cell import Cell, get_shape_circles
from .cell_3d import get_shape_spheres
from .utils import PI

ALL_STAT_METRICS: tuple[str, ...] = (
    "voronoi",
    "nnd",
    "orientation",
    "ripley",
    "rdf",
)

_STATS_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_MAX_EXACT_KDE_POINTS = 50_000


# ============================================================================
# JSON & Summary Helpers
# ============================================================================


def _clean_float(val: Any) -> float | None:
    """Convert numeric scalar to finite Python float, mapping NaN/Inf to None."""
    if val is None:
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def _arr_to_list(arr: np.ndarray | None) -> list[float | None] | None:
    """Convert 1D NumPy array into JSON-safe list of finite floats / None."""
    if arr is None:
        return None
    return [_clean_float(v) for v in np.asarray(arr, dtype=float).ravel()]


def _summary_scalars(arr: np.ndarray) -> dict[str, float]:
    """Compute descriptive summary scalars for a 1D numeric array."""
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "cv": float("nan"),
            "min": float("nan"),
            "q25": float("nan"),
            "median": float("nan"),
            "q75": float("nan"),
            "max": float("nan"),
        }
    mean = float(np.mean(a))
    std = float(np.std(a, ddof=0)) if len(a) > 1 else 0.0
    cv = float(std / mean) if mean > 1e-15 else 0.0
    q25, med, q75 = np.percentile(a, [25.0, 50.0, 75.0])
    return {
        "mean": mean,
        "std": std,
        "cv": cv,
        "min": float(np.min(a)),
        "q25": float(q25),
        "median": float(med),
        "q75": float(q75),
        "max": float(np.max(a)),
    }


def _normalize_metric_selection(
    metrics: Sequence[str] | None,
) -> set[str]:
    """Normalize metric names, defaulting to all metrics."""
    if metrics is None:
        return set(ALL_STAT_METRICS)
    selected: set[str] = set()
    for m in metrics:
        m_low = str(m).strip().lower()
        if m_low == "all":
            return set(ALL_STAT_METRICS)
        if m_low not in ALL_STAT_METRICS:
            raise ValueError(
                f"Unknown metric '{m}'. Allowed metrics: {('all', *ALL_STAT_METRICS)}"
            )
        selected.add(m_low)
    if "rdf" in selected:
        selected.add("ripley")
    return selected or set(ALL_STAT_METRICS)


# ============================================================================
# Result Dataclasses
# ============================================================================


@dataclass(frozen=True, slots=True)
class VoronoiStats:
    """
    Voronoi tessellation area (2D) or volume (3D) distribution statistics.
    """

    measures: np.ndarray
    mean: float
    std: float
    cv: float
    min: float
    q25: float
    median: float
    q75: float
    max: float
    total_measure: float
    polygons: list[np.ndarray] | None = None

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mean": _clean_float(self.mean),
            "std": _clean_float(self.std),
            "cv": _clean_float(self.cv),
            "min": _clean_float(self.min),
            "q25": _clean_float(self.q25),
            "median": _clean_float(self.median),
            "q75": _clean_float(self.q75),
            "max": _clean_float(self.max),
            "total_measure": _clean_float(self.total_measure),
        }
        if include_arrays:
            out["measures"] = _arr_to_list(self.measures)
        return out


@dataclass(frozen=True, slots=True)
class NNDStats:
    """
    First and second nearest-neighbour distance statistics and KDE PDFs.
    """

    nnd1: np.ndarray
    nnd2: np.ndarray
    nnd1_norm: np.ndarray
    nnd2_norm: np.ndarray
    nnd1_mean: float
    nnd1_std: float
    nnd1_cv: float
    nnd1_min: float
    nnd1_median: float
    nnd1_max: float
    nnd2_mean: float
    nnd2_std: float
    nnd2_cv: float
    nnd2_min: float
    nnd2_median: float
    nnd2_max: float
    nnd1_norm_mean: float
    nnd1_norm_std: float
    nnd2_norm_mean: float
    nnd2_norm_std: float
    kde_r_norm: np.ndarray
    kde_nnd1_pdf: np.ndarray
    kde_nnd2_pdf: np.ndarray

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "nnd1_mean": _clean_float(self.nnd1_mean),
            "nnd1_std": _clean_float(self.nnd1_std),
            "nnd1_cv": _clean_float(self.nnd1_cv),
            "nnd1_min": _clean_float(self.nnd1_min),
            "nnd1_median": _clean_float(self.nnd1_median),
            "nnd1_max": _clean_float(self.nnd1_max),
            "nnd2_mean": _clean_float(self.nnd2_mean),
            "nnd2_std": _clean_float(self.nnd2_std),
            "nnd2_cv": _clean_float(self.nnd2_cv),
            "nnd2_min": _clean_float(self.nnd2_min),
            "nnd2_median": _clean_float(self.nnd2_median),
            "nnd2_max": _clean_float(self.nnd2_max),
            "nnd1_norm_mean": _clean_float(self.nnd1_norm_mean),
            "nnd1_norm_std": _clean_float(self.nnd1_norm_std),
            "nnd2_norm_mean": _clean_float(self.nnd2_norm_mean),
            "nnd2_norm_std": _clean_float(self.nnd2_norm_std),
        }
        if include_arrays:
            out["kde_r_norm"] = _arr_to_list(self.kde_r_norm)
            out["kde_nnd1_pdf"] = _arr_to_list(self.kde_nnd1_pdf)
            out["kde_nnd2_pdf"] = _arr_to_list(self.kde_nnd2_pdf)
            out["nnd1"] = _arr_to_list(self.nnd1)
            out["nnd2"] = _arr_to_list(self.nnd2)
            out["nnd1_norm"] = _arr_to_list(self.nnd1_norm)
            out["nnd2_norm"] = _arr_to_list(self.nnd2_norm)
        return out


@dataclass(frozen=True, slots=True)
class OrientationStats:
    """
    Nearest-neighbour orientation CDF and CSR goodness-of-fit statistics.
    """

    theta_deg: np.ndarray
    theta_grid_deg: np.ndarray
    theta_cdf: np.ndarray
    theta_csr_cdf: np.ndarray
    theta_ks_stat: float
    theta_ks_pvalue: float
    phi_deg: np.ndarray | None = None
    phi_grid_deg: np.ndarray | None = None
    phi_cdf: np.ndarray | None = None
    phi_csr_cdf: np.ndarray | None = None
    phi_ks_stat: float | None = None
    phi_ks_pvalue: float | None = None

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "theta_ks_stat": _clean_float(self.theta_ks_stat),
            "theta_ks_pvalue": _clean_float(self.theta_ks_pvalue),
            "phi_ks_stat": _clean_float(self.phi_ks_stat),
            "phi_ks_pvalue": _clean_float(self.phi_ks_pvalue),
        }
        if include_arrays:
            out["theta_grid_deg"] = _arr_to_list(self.theta_grid_deg)
            out["theta_cdf"] = _arr_to_list(self.theta_cdf)
            out["theta_csr_cdf"] = _arr_to_list(self.theta_csr_cdf)
            out["theta_deg"] = _arr_to_list(self.theta_deg)
            if self.phi_grid_deg is not None:
                out["phi_grid_deg"] = _arr_to_list(self.phi_grid_deg)
                out["phi_cdf"] = _arr_to_list(self.phi_cdf)
                out["phi_csr_cdf"] = _arr_to_list(self.phi_csr_cdf)
                out["phi_deg"] = _arr_to_list(self.phi_deg)
        return out


@dataclass(frozen=True, slots=True)
class RadialStats:
    """
    Ripley's $K(r)$, residual Ripley's $L(r)$, and radial distribution $G(r)$.
    """

    r_edges: np.ndarray
    r: np.ndarray
    r_norm: np.ndarray
    r_mid: np.ndarray
    r_mid_norm: np.ndarray
    k_r: np.ndarray
    l_r: np.ndarray
    l_r_norm: np.ndarray
    g_r: np.ndarray
    l_max_abs_norm: float
    l_tail_mean_norm: float
    g_peak: float
    g_peak_r_norm: float
    g_tail_mean: float

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "l_max_abs_norm": _clean_float(self.l_max_abs_norm),
            "l_tail_mean_norm": _clean_float(self.l_tail_mean_norm),
            "g_peak": _clean_float(self.g_peak),
            "g_peak_r_norm": _clean_float(self.g_peak_r_norm),
            "g_tail_mean": _clean_float(self.g_tail_mean),
        }
        if include_arrays:
            out["r"] = _arr_to_list(self.r)
            out["r_norm"] = _arr_to_list(self.r_norm)
            out["r_mid"] = _arr_to_list(self.r_mid)
            out["r_mid_norm"] = _arr_to_list(self.r_mid_norm)
            out["k_r"] = _arr_to_list(self.k_r)
            out["l_r"] = _arr_to_list(self.l_r)
            out["l_r_norm"] = _arr_to_list(self.l_r_norm)
            out["g_r"] = _arr_to_list(self.g_r)
        return out


@dataclass(frozen=True, slots=True)
class CellStatistics:
    """
    Complete statistical metrics container for a single 2D or 3D unit cell / RVE.
    """

    dimension: int
    periodic: bool
    domain_bounds: tuple[float, ...]
    domain_measure: float
    num_primary: int
    num_periodic_copies: int
    num_total: int
    realized_vf: float
    reference_radius: float
    equiv_radius_std: float
    phase_counts: dict[str, int]
    shape_factor_mean: float | None
    shape_factor_std: float | None
    min_surface_gap: float | None
    overlap_pair_count: int
    voronoi: VoronoiStats | None = None
    nnd: NNDStats | None = None
    orientation: OrientationStats | None = None
    radial: RadialStats | None = None
    index: int | None = None
    seed: int | None = None
    status: str | None = None

    def summary_dict(self) -> dict[str, Any]:
        """Return a flat dictionary of key scalar metrics suitable for tables/CSV."""
        row: dict[str, Any] = {
            "index": self.index,
            "seed": self.seed,
            "status": self.status,
            "dimension": self.dimension,
            "periodic": self.periodic,
            "domain_measure": _clean_float(self.domain_measure),
            "num_primary": self.num_primary,
            "num_periodic_copies": self.num_periodic_copies,
            "num_total": self.num_total,
            "realized_vf": _clean_float(self.realized_vf),
            "reference_radius": _clean_float(self.reference_radius),
            "equiv_radius_std": _clean_float(self.equiv_radius_std),
            "shape_factor_mean": _clean_float(self.shape_factor_mean),
            "shape_factor_std": _clean_float(self.shape_factor_std),
            "min_surface_gap": _clean_float(self.min_surface_gap),
            "overlap_pair_count": self.overlap_pair_count,
            "voronoi_cv": _clean_float(self.voronoi.cv) if self.voronoi else None,
            "voronoi_mean": _clean_float(self.voronoi.mean) if self.voronoi else None,
            "voronoi_std": _clean_float(self.voronoi.std) if self.voronoi else None,
            "nnd1_norm_mean": _clean_float(self.nnd.nnd1_norm_mean) if self.nnd else None,
            "nnd1_norm_std": _clean_float(self.nnd.nnd1_norm_std) if self.nnd else None,
            "nnd2_norm_mean": _clean_float(self.nnd.nnd2_norm_mean) if self.nnd else None,
            "nnd2_norm_std": _clean_float(self.nnd.nnd2_norm_std) if self.nnd else None,
            "theta_ks_stat": _clean_float(self.orientation.theta_ks_stat)
            if self.orientation
            else None,
            "theta_ks_pvalue": _clean_float(self.orientation.theta_ks_pvalue)
            if self.orientation
            else None,
            "phi_ks_stat": _clean_float(self.orientation.phi_ks_stat)
            if self.orientation
            else None,
            "phi_ks_pvalue": _clean_float(self.orientation.phi_ks_pvalue)
            if self.orientation
            else None,
            "l_tail_mean_norm": _clean_float(self.radial.l_tail_mean_norm)
            if self.radial
            else None,
            "g_peak": _clean_float(self.radial.g_peak) if self.radial else None,
            "g_peak_r_norm": _clean_float(self.radial.g_peak_r_norm)
            if self.radial
            else None,
            "g_tail_mean": _clean_float(self.radial.g_tail_mean)
            if self.radial
            else None,
        }
        return row

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        """Serialize single-cell statistics to a JSON-compatible dictionary."""
        return {
            "scope": "cell",
            "index": self.index,
            "seed": self.seed,
            "status": self.status,
            "dimension": self.dimension,
            "periodic": self.periodic,
            "domain_bounds": [_clean_float(v) for v in self.domain_bounds],
            "domain_measure": _clean_float(self.domain_measure),
            "num_primary": self.num_primary,
            "num_periodic_copies": self.num_periodic_copies,
            "num_total": self.num_total,
            "realized_vf": _clean_float(self.realized_vf),
            "reference_radius": _clean_float(self.reference_radius),
            "equiv_radius_std": _clean_float(self.equiv_radius_std),
            "phase_counts": dict(self.phase_counts),
            "shape_factor_mean": _clean_float(self.shape_factor_mean),
            "shape_factor_std": _clean_float(self.shape_factor_std),
            "min_surface_gap": _clean_float(self.min_surface_gap),
            "overlap_pair_count": self.overlap_pair_count,
            "voronoi": (
                self.voronoi.to_dict(include_arrays=include_arrays)
                if self.voronoi is not None
                else None
            ),
            "nnd": (
                self.nnd.to_dict(include_arrays=include_arrays)
                if self.nnd is not None
                else None
            ),
            "orientation": (
                self.orientation.to_dict(include_arrays=include_arrays)
                if self.orientation is not None
                else None
            ),
            "radial": (
                self.radial.to_dict(include_arrays=include_arrays)
                if self.radial is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class BatchStatistics:
    """
    Combined ensemble statistical metrics across multiple RVEs / unit cells.
    """

    num_cells: int
    dimension: int
    periodic: bool
    reference_radius_mean: float
    reference_radius_std: float
    realized_vf_mean: float
    realized_vf_std: float
    realized_vf_min: float
    realized_vf_max: float
    num_primary_mean: float
    num_primary_std: float
    num_primary_min: int
    num_primary_max: int
    shape_factor_mean: float | None
    shape_factor_std: float | None
    min_surface_gap_min: float | None
    cells_with_overlaps: int
    # Voronoi
    voronoi_cv_values: np.ndarray | None = None
    voronoi_cv_mean: float | None = None
    voronoi_cv_std: float | None = None
    voronoi_cv_median: float | None = None
    voronoi_cv_q25: float | None = None
    voronoi_cv_q75: float | None = None
    voronoi_cv_min: float | None = None
    voronoi_cv_max: float | None = None
    voronoi_pooled_cv: float | None = None
    # NND
    nnd1_mean: float | None = None
    nnd1_std: float | None = None
    nnd2_mean: float | None = None
    nnd2_std: float | None = None
    nnd1_norm_mean: float | None = None
    nnd1_norm_std: float | None = None
    nnd1_norm_cv: float | None = None
    nnd1_norm_median: float | None = None
    nnd2_norm_mean: float | None = None
    nnd2_norm_std: float | None = None
    nnd2_norm_cv: float | None = None
    nnd2_norm_median: float | None = None
    per_rve_nnd1_norm_mean: float | None = None
    per_rve_nnd1_norm_std: float | None = None
    per_rve_nnd2_norm_mean: float | None = None
    per_rve_nnd2_norm_std: float | None = None
    kde_r_norm: np.ndarray | None = None
    kde_nnd1_pdf: np.ndarray | None = None
    kde_nnd2_pdf: np.ndarray | None = None
    # Orientation
    theta_grid_deg: np.ndarray | None = None
    theta_cdf_pooled: np.ndarray | None = None
    theta_cdf_rve_mean: np.ndarray | None = None
    theta_cdf_rve_std: np.ndarray | None = None
    theta_csr_cdf: np.ndarray | None = None
    theta_ks_stat: float | None = None
    theta_ks_pvalue: float | None = None
    phi_grid_deg: np.ndarray | None = None
    phi_cdf_pooled: np.ndarray | None = None
    phi_cdf_rve_mean: np.ndarray | None = None
    phi_cdf_rve_std: np.ndarray | None = None
    phi_csr_cdf: np.ndarray | None = None
    phi_ks_stat: float | None = None
    phi_ks_pvalue: float | None = None
    # Ripley K/L & RDF G
    r_edges: np.ndarray | None = None
    r: np.ndarray | None = None
    r_norm: np.ndarray | None = None
    r_mid: np.ndarray | None = None
    r_mid_norm: np.ndarray | None = None
    k_r_mean: np.ndarray | None = None
    k_r_std: np.ndarray | None = None
    l_r_mean: np.ndarray | None = None
    l_r_std: np.ndarray | None = None
    l_r_norm_mean: np.ndarray | None = None
    l_r_norm_std: np.ndarray | None = None
    g_r_mean: np.ndarray | None = None
    g_r_std: np.ndarray | None = None
    l_tail_mean_norm: float | None = None
    g_peak: float | None = None
    g_peak_r_norm: float | None = None
    g_tail_mean: float | None = None
    # Per-cell summaries / objects
    per_cell_summaries: tuple[dict[str, Any], ...] = ()
    per_cell: tuple[CellStatistics, ...] = ()

    def summary_dict(self) -> dict[str, Any]:
        """Return a flat dictionary of combined ensemble metrics."""
        return {
            "num_cells": self.num_cells,
            "dimension": self.dimension,
            "periodic": self.periodic,
            "reference_radius_mean": _clean_float(self.reference_radius_mean),
            "reference_radius_std": _clean_float(self.reference_radius_std),
            "realized_vf_mean": _clean_float(self.realized_vf_mean),
            "realized_vf_std": _clean_float(self.realized_vf_std),
            "realized_vf_min": _clean_float(self.realized_vf_min),
            "realized_vf_max": _clean_float(self.realized_vf_max),
            "num_primary_mean": _clean_float(self.num_primary_mean),
            "num_primary_std": _clean_float(self.num_primary_std),
            "num_primary_min": self.num_primary_min,
            "num_primary_max": self.num_primary_max,
            "shape_factor_mean": _clean_float(self.shape_factor_mean),
            "shape_factor_std": _clean_float(self.shape_factor_std),
            "min_surface_gap_min": _clean_float(self.min_surface_gap_min),
            "cells_with_overlaps": self.cells_with_overlaps,
            "voronoi_cv_mean": _clean_float(self.voronoi_cv_mean),
            "voronoi_cv_std": _clean_float(self.voronoi_cv_std),
            "voronoi_cv_median": _clean_float(self.voronoi_cv_median),
            "voronoi_cv_q25": _clean_float(self.voronoi_cv_q25),
            "voronoi_cv_q75": _clean_float(self.voronoi_cv_q75),
            "voronoi_cv_min": _clean_float(self.voronoi_cv_min),
            "voronoi_cv_max": _clean_float(self.voronoi_cv_max),
            "voronoi_pooled_cv": _clean_float(self.voronoi_pooled_cv),
            "nnd1_norm_mean": _clean_float(self.nnd1_norm_mean),
            "nnd1_norm_std": _clean_float(self.nnd1_norm_std),
            "nnd1_norm_cv": _clean_float(self.nnd1_norm_cv),
            "nnd1_norm_median": _clean_float(self.nnd1_norm_median),
            "nnd2_norm_mean": _clean_float(self.nnd2_norm_mean),
            "nnd2_norm_std": _clean_float(self.nnd2_norm_std),
            "nnd2_norm_cv": _clean_float(self.nnd2_norm_cv),
            "nnd2_norm_median": _clean_float(self.nnd2_norm_median),
            "theta_ks_stat": _clean_float(self.theta_ks_stat),
            "theta_ks_pvalue": _clean_float(self.theta_ks_pvalue),
            "phi_ks_stat": _clean_float(self.phi_ks_stat),
            "phi_ks_pvalue": _clean_float(self.phi_ks_pvalue),
            "l_tail_mean_norm": _clean_float(self.l_tail_mean_norm),
            "g_peak": _clean_float(self.g_peak),
            "g_peak_r_norm": _clean_float(self.g_peak_r_norm),
            "g_tail_mean": _clean_float(self.g_tail_mean),
        }

    def to_dict(
        self,
        *,
        include_arrays: bool = True,
        include_per_cell: bool = False,
    ) -> dict[str, Any]:
        """Serialize combined multi-RVE statistics to a JSON-compatible dict."""
        voronoi_dict: dict[str, Any] | None = None
        if self.voronoi_cv_mean is not None:
            voronoi_dict = {
                "cv_mean": _clean_float(self.voronoi_cv_mean),
                "cv_std": _clean_float(self.voronoi_cv_std),
                "cv_median": _clean_float(self.voronoi_cv_median),
                "cv_q25": _clean_float(self.voronoi_cv_q25),
                "cv_q75": _clean_float(self.voronoi_cv_q75),
                "cv_min": _clean_float(self.voronoi_cv_min),
                "cv_max": _clean_float(self.voronoi_cv_max),
                "pooled_cv": _clean_float(self.voronoi_pooled_cv),
            }
            if include_arrays:
                voronoi_dict["cv_values"] = _arr_to_list(self.voronoi_cv_values)

        nnd_dict: dict[str, Any] | None = None
        if self.nnd1_norm_mean is not None:
            nnd_dict = {
                "nnd1_mean": _clean_float(self.nnd1_mean),
                "nnd1_std": _clean_float(self.nnd1_std),
                "nnd2_mean": _clean_float(self.nnd2_mean),
                "nnd2_std": _clean_float(self.nnd2_std),
                "nnd1_norm_mean": _clean_float(self.nnd1_norm_mean),
                "nnd1_norm_std": _clean_float(self.nnd1_norm_std),
                "nnd1_norm_cv": _clean_float(self.nnd1_norm_cv),
                "nnd1_norm_median": _clean_float(self.nnd1_norm_median),
                "nnd2_norm_mean": _clean_float(self.nnd2_norm_mean),
                "nnd2_norm_std": _clean_float(self.nnd2_norm_std),
                "nnd2_norm_cv": _clean_float(self.nnd2_norm_cv),
                "nnd2_norm_median": _clean_float(self.nnd2_norm_median),
                "per_rve_nnd1_norm_mean": _clean_float(self.per_rve_nnd1_norm_mean),
                "per_rve_nnd1_norm_std": _clean_float(self.per_rve_nnd1_norm_std),
                "per_rve_nnd2_norm_mean": _clean_float(self.per_rve_nnd2_norm_mean),
                "per_rve_nnd2_norm_std": _clean_float(self.per_rve_nnd2_norm_std),
            }
            if include_arrays:
                nnd_dict["kde_r_norm"] = _arr_to_list(self.kde_r_norm)
                nnd_dict["kde_nnd1_pdf"] = _arr_to_list(self.kde_nnd1_pdf)
                nnd_dict["kde_nnd2_pdf"] = _arr_to_list(self.kde_nnd2_pdf)

        ori_dict: dict[str, Any] | None = None
        if self.theta_ks_stat is not None:
            ori_dict = {
                "theta_ks_stat": _clean_float(self.theta_ks_stat),
                "theta_ks_pvalue": _clean_float(self.theta_ks_pvalue),
                "phi_ks_stat": _clean_float(self.phi_ks_stat),
                "phi_ks_pvalue": _clean_float(self.phi_ks_pvalue),
            }
            if include_arrays:
                ori_dict["theta_grid_deg"] = _arr_to_list(self.theta_grid_deg)
                ori_dict["theta_cdf_pooled"] = _arr_to_list(self.theta_cdf_pooled)
                ori_dict["theta_cdf_rve_mean"] = _arr_to_list(self.theta_cdf_rve_mean)
                ori_dict["theta_cdf_rve_std"] = _arr_to_list(self.theta_cdf_rve_std)
                ori_dict["theta_csr_cdf"] = _arr_to_list(self.theta_csr_cdf)
                if self.phi_grid_deg is not None:
                    ori_dict["phi_grid_deg"] = _arr_to_list(self.phi_grid_deg)
                    ori_dict["phi_cdf_pooled"] = _arr_to_list(self.phi_cdf_pooled)
                    ori_dict["phi_cdf_rve_mean"] = _arr_to_list(self.phi_cdf_rve_mean)
                    ori_dict["phi_cdf_rve_std"] = _arr_to_list(self.phi_cdf_rve_std)
                    ori_dict["phi_csr_cdf"] = _arr_to_list(self.phi_csr_cdf)

        radial_dict: dict[str, Any] | None = None
        if self.r is not None:
            radial_dict = {
                "l_tail_mean_norm": _clean_float(self.l_tail_mean_norm),
                "g_peak": _clean_float(self.g_peak),
                "g_peak_r_norm": _clean_float(self.g_peak_r_norm),
                "g_tail_mean": _clean_float(self.g_tail_mean),
            }
            if include_arrays:
                radial_dict["r"] = _arr_to_list(self.r)
                radial_dict["r_norm"] = _arr_to_list(self.r_norm)
                radial_dict["r_mid"] = _arr_to_list(self.r_mid)
                radial_dict["r_mid_norm"] = _arr_to_list(self.r_mid_norm)
                radial_dict["k_r_mean"] = _arr_to_list(self.k_r_mean)
                radial_dict["k_r_std"] = _arr_to_list(self.k_r_std)
                radial_dict["l_r_mean"] = _arr_to_list(self.l_r_mean)
                radial_dict["l_r_std"] = _arr_to_list(self.l_r_std)
                radial_dict["l_r_norm_mean"] = _arr_to_list(self.l_r_norm_mean)
                radial_dict["l_r_norm_std"] = _arr_to_list(self.l_r_norm_std)
                radial_dict["g_r_mean"] = _arr_to_list(self.g_r_mean)
                radial_dict["g_r_std"] = _arr_to_list(self.g_r_std)

        out: dict[str, Any] = {
            "scope": "combined",
            "num_cells": self.num_cells,
            "dimension": self.dimension,
            "periodic": self.periodic,
            "reference_radius_mean": _clean_float(self.reference_radius_mean),
            "reference_radius_std": _clean_float(self.reference_radius_std),
            "realized_vf_mean": _clean_float(self.realized_vf_mean),
            "realized_vf_std": _clean_float(self.realized_vf_std),
            "realized_vf_min": _clean_float(self.realized_vf_min),
            "realized_vf_max": _clean_float(self.realized_vf_max),
            "num_primary_mean": _clean_float(self.num_primary_mean),
            "num_primary_std": _clean_float(self.num_primary_std),
            "num_primary_min": self.num_primary_min,
            "num_primary_max": self.num_primary_max,
            "shape_factor_mean": _clean_float(self.shape_factor_mean),
            "shape_factor_std": _clean_float(self.shape_factor_std),
            "min_surface_gap_min": _clean_float(self.min_surface_gap_min),
            "cells_with_overlaps": self.cells_with_overlaps,
            "voronoi": voronoi_dict,
            "nnd": nnd_dict,
            "orientation": ori_dict,
            "radial": radial_dict,
        }
        if include_per_cell:
            out["per_cell"] = list(self.per_cell_summaries)
        return out


# ============================================================================
# Geometry & Surface Gap Extraction
# ============================================================================


def _shape_factor_2d(shape: Any) -> float | None:
    """Compute 2D shape factor $\\beta = P / \\sqrt{4 \\pi A}$ if perimeter is available."""
    area = float(shape.area)
    if area <= 0.0:
        return None
    perim: float | None = None
    if hasattr(shape, "perimeter"):
        try:
            perim = float(shape.perimeter)
        except Exception:
            perim = None
    if perim is None:
        for attr in ("boundary_points", "get_boundary_points"):
            if hasattr(shape, attr):
                pts_attr = getattr(shape, attr)
                pts = pts_attr() if callable(pts_attr) else pts_attr
                if pts is not None:
                    arr = np.asarray(pts, dtype=float)
                    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
                        diffs = np.roll(arr, -1, axis=0) - arr
                        perim = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
                        break
    if perim is None or perim <= 0.0:
        return None
    return float(perim / np.sqrt(4.0 * PI * area))


def _shape_factor_3d(shape: Any) -> float | None:
    """Compute 3D inverse sphericity $\\beta_{3D} = A_s / (36 \\pi V^2)^{1/3}$ if available."""
    vol = float(shape.volume)
    if vol <= 0.0 or not hasattr(shape, "surface_area"):
        return None
    try:
        sa = float(shape.surface_area)
    except Exception:
        return None
    if sa <= 0.0:
        return None
    return float(sa / np.cbrt(36.0 * PI * (vol**2)))


def _compute_surface_gap_and_overlaps(
    primaries: Sequence[Any],
    dim: int,
    bounds_min: np.ndarray,
    lengths: np.ndarray,
    periodic: bool,
) -> tuple[float | None, int]:
    """
    Fast $O(N \\log N)$ minimum surface gap and overlapping pair count over UnS primitives.
    """
    if len(primaries) < 2:
        return None, 0

    sub_centers: list[tuple[float, ...]] = []
    sub_radii: list[float] = []
    sub_shape_idx: list[int] = []
    subs_per_shape: list[int] = []

    for s_idx, shape in enumerate(primaries):
        if dim == 3:
            prims = get_shape_spheres(shape)
            subs_per_shape.append(len(prims))
            for cx, cy, cz, r in prims:
                sub_centers.append((float(cx), float(cy), float(cz)))
                sub_radii.append(float(r))
                sub_shape_idx.append(s_idx)
        else:
            prims2 = get_shape_circles(shape)
            subs_per_shape.append(len(prims2))
            for cx, cy, r in prims2:
                sub_centers.append((float(cx), float(cy)))
                sub_radii.append(float(r))
                sub_shape_idx.append(s_idx)

    if len(sub_centers) < 2:
        return None, 0

    pts = np.asarray(sub_centers, dtype=float)
    radii = np.asarray(sub_radii, dtype=float)
    shape_idx = np.asarray(sub_shape_idx, dtype=int)

    if periodic:
        pts_tree = np.clip(
            np.mod(pts - bounds_min, lengths),
            0.0,
            np.nextafter(lengths, 0.0),
        )
        tree = cKDTree(pts_tree, boxsize=lengths)
    else:
        pts_tree = pts
        tree = cKDTree(pts_tree)

    max_r = float(np.max(radii))
    overlap_pairs: set[tuple[int, int]] = set()
    cand_pairs = tree.query_pairs(r=2.0 * max_r + 1e-9, output_type="ndarray")
    if len(cand_pairs) > 0:
        i = cand_pairs[:, 0]
        j = cand_pairs[:, 1]
        diff_mask = shape_idx[i] != shape_idx[j]
        if diff_mask.any():
            i = i[diff_mask]
            j = j[diff_mask]
            delta = pts_tree[i] - pts_tree[j]
            if periodic:
                delta = delta - lengths * np.round(delta / lengths)
            dists = np.linalg.norm(delta, axis=1)
            gaps = dists - (radii[i] + radii[j])
            ov = gaps < -1e-6
            for a, b in zip(shape_idx[i[ov]], shape_idx[j[ov]]):
                si, sj = (int(a), int(b)) if a < b else (int(b), int(a))
                overlap_pairs.add((si, sj))

    # Minimum surface-to-surface gap across distinct shapes
    max_subs = max(subs_per_shape) if subs_per_shape else 1
    n_sub = len(pts_tree)
    k_query = min(n_sub, max_subs + 8)
    min_gap = float("inf")

    while True:
        dists_k, idx_k = tree.query(pts_tree, k=k_query)
        if k_query == 1:
            break
        self_shapes = shape_idx[:, None]
        nbr_shapes = shape_idx[idx_k]
        valid = nbr_shapes != self_shapes
        has_other = np.any(valid, axis=1)
        if np.all(has_other) or k_query >= n_sub:
            if np.any(valid):
                row_idx, col_idx = np.where(valid)
                nbr_sub = idx_k[row_idx, col_idx]
                gaps_all = dists_k[row_idx, col_idx] - (
                    radii[row_idx] + radii[nbr_sub]
                )
                min_gap = float(np.min(gaps_all))
            break
        k_query = min(n_sub, max(k_query * 2, k_query + 16))

    return (min_gap if np.isfinite(min_gap) else None), len(overlap_pairs)


def _extract_cell_geometry(
    cell: Cell,
    *,
    periodic: bool | None = None,
) -> dict[str, Any]:
    """Extract normalized primary centers, bounds, radii, and packing scalars."""
    dim = cell.dimension
    is_periodic = (
        (len(cell.periodic_shapes) > 0) if periodic is None else bool(periodic)
    )
    primaries = list(cell.primary_shapes)
    if not primaries and len(cell.shapes) > 0:
        primaries = list(cell.shapes)

    x_min, x_max = cell.domain.x_bounds
    y_min, y_max = cell.domain.y_bounds
    if dim == 3:
        z_min, z_max = cell.domain.z_bounds
        bounds_min = np.array([x_min, y_min, z_min], dtype=float)
        bounds_max = np.array([x_max, y_max, z_max], dtype=float)
        bounds_tuple: tuple[float, ...] = (
            float(x_min),
            float(y_min),
            float(z_min),
            float(x_max),
            float(y_max),
            float(z_max),
        )
        domain_measure = float(cell.domain.volume)
    else:
        bounds_min = np.array([x_min, y_min], dtype=float)
        bounds_max = np.array([x_max, y_max], dtype=float)
        bounds_tuple = (
            float(x_min),
            float(y_min),
            float(x_max),
            float(y_max),
        )
        domain_measure = float(cell.domain.area)

    lengths = bounds_max - bounds_min
    phase_counts: dict[str, int] = defaultdict(int)
    centers_list: list[tuple[float, ...]] = []
    eq_radii_list: list[float] = []
    shape_factors: list[float] = []
    total_inc_measure = 0.0

    for shape in primaries:
        phase_counts[type(shape).__name__] += 1
        pos = shape.position
        if dim == 3:
            centers_list.append((float(pos.x), float(pos.y), float(pos.z)))
            vol = float(shape.volume)
            total_inc_measure += vol
            eq_radii_list.append(float(np.cbrt(3.0 * vol / (4.0 * PI))))
            sf = _shape_factor_3d(shape)
        else:
            centers_list.append((float(pos.x), float(pos.y)))
            area = float(shape.area)
            total_inc_measure += area
            eq_radii_list.append(float(np.sqrt(area / PI)))
            sf = _shape_factor_2d(shape)
        if sf is not None:
            shape_factors.append(sf)

    if centers_list:
        centers_raw = np.asarray(centers_list, dtype=float)
        if is_periodic:
            centers = bounds_min + np.mod(centers_raw - bounds_min, lengths)
            centers = np.clip(
                centers,
                bounds_min,
                np.nextafter(bounds_max, bounds_min),
            )
        else:
            centers = centers_raw
        eq_radii = np.asarray(eq_radii_list, dtype=float)
    else:
        centers = np.zeros((0, dim), dtype=float)
        eq_radii = np.zeros((0,), dtype=float)

    realized_vf = float(total_inc_measure / domain_measure) if domain_measure > 0 else 0.0
    ref_radius = float(np.mean(eq_radii)) if len(eq_radii) > 0 else 0.0
    eq_radius_std = float(np.std(eq_radii, ddof=0)) if len(eq_radii) > 1 else 0.0
    sf_mean = float(np.mean(shape_factors)) if shape_factors else None
    sf_std = (
        float(np.std(shape_factors, ddof=0))
        if len(shape_factors) > 1
        else (0.0 if shape_factors else None)
    )

    min_gap, overlap_count = _compute_surface_gap_and_overlaps(
        primaries, dim, bounds_min, lengths, is_periodic
    )

    return {
        "dimension": dim,
        "periodic": is_periodic,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "lengths": lengths,
        "bounds_tuple": bounds_tuple,
        "domain_measure": domain_measure,
        "num_primary": len(primaries),
        "num_periodic_copies": len(cell.periodic_shapes),
        "num_total": len(cell.shapes),
        "centers": centers,
        "eq_radii": eq_radii,
        "reference_radius": ref_radius,
        "equiv_radius_std": eq_radius_std,
        "realized_vf": realized_vf,
        "phase_counts": dict(phase_counts),
        "shape_factor_mean": sf_mean,
        "shape_factor_std": sf_std,
        "min_surface_gap": min_gap,
        "overlap_pair_count": overlap_count,
    }


# ============================================================================
# Voronoi Tessellation & Measures
# ============================================================================


def _deduplicate_points(
    points: np.ndarray, tol: float = 1e-11
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Group nearly identical points so Voronoi/Delaunay never fails on duplicates.

    Returns ``(unique_points, inverse_idx, counts)``.
    """
    n = len(points)
    if n == 0:
        return points, np.zeros((0,), dtype=int), np.zeros((0,), dtype=int)

    tree = cKDTree(points)
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    if len(pairs) == 0:
        return points, np.arange(n, dtype=int), np.ones(n, dtype=int)

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = _find(int(a)), _find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = [_find(i) for i in range(n)]
    unique_roots: list[int] = []
    root_to_uid: dict[int, int] = {}
    inverse = np.zeros(n, dtype=int)
    counts_list: list[int] = []
    for i, r in enumerate(roots):
        if r not in root_to_uid:
            uid = len(unique_roots)
            root_to_uid[r] = uid
            unique_roots.append(r)
            counts_list.append(1)
        else:
            counts_list[root_to_uid[r]] += 1
        inverse[i] = root_to_uid[r]

    return points[unique_roots], inverse, np.asarray(counts_list, dtype=int)


def _polygon_area_2d(verts: np.ndarray) -> float:
    """Compute area of a 2D polygon given vertices ordered around the boundary."""
    if len(verts) < 3:
        return 0.0
    x = verts[:, 0]
    y = verts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _sort_ccw_2d(verts: np.ndarray) -> np.ndarray:
    """Order 2D convex polygon vertices counter-clockwise around their centroid."""
    if len(verts) < 3:
        return verts
    centroid = np.mean(verts, axis=0)
    angles = np.arctan2(verts[:, 1] - centroid[1], verts[:, 0] - centroid[0])
    return verts[np.argsort(angles)]


def _clip_polygon_halfplane_2d(
    poly: np.ndarray, normal: np.ndarray, offset: float
) -> np.ndarray:
    """
    Clip a convex 2D polygon by the half-plane ``normal . x <= offset``
    using Sutherland-Hodgman.
    """
    if len(poly) == 0:
        return poly
    d = poly @ normal - offset
    out: list[np.ndarray] = []
    n_v = len(poly)
    eps = 1e-12
    for idx in range(n_v):
        curr_p = poly[idx]
        prev_p = poly[idx - 1]
        curr_d = d[idx]
        prev_d = d[idx - 1]
        curr_in = curr_d <= eps
        prev_in = prev_d <= eps
        if curr_in:
            if not prev_in:
                denom = prev_d - curr_d
                t = prev_d / denom if abs(denom) > 1e-15 else 0.0
                out.append(prev_p + t * (curr_p - prev_p))
            out.append(curr_p)
        elif prev_in:
            denom = prev_d - curr_d
            t = prev_d / denom if abs(denom) > 1e-15 else 0.0
            out.append(prev_p + t * (curr_p - prev_p))
    if not out:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(out, dtype=float)


def _voronoi_2d_clipped_polygons(
    points: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> list[np.ndarray]:
    """
    Compute exact Voronoi polygons clipped to the 2D rectangular domain for all points.
    """
    x0, y0 = float(bounds_min[0]), float(bounds_min[1])
    x1, y1 = float(bounds_max[0]), float(bounds_max[1])
    box_poly = np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float
    )
    n = len(points)
    if n == 0:
        return []
    if n == 1:
        return [box_poly]

    tree = cKDTree(points)
    polygons: list[np.ndarray] = []
    for i in range(n):
        pi = points[i]
        # Query neighbors sorted by distance; stop early once bisectors cannot intersect
        dists, nbrs = tree.query(pi, k=n)
        poly = box_poly
        pi_sq = float(np.dot(pi, pi))
        for d_ij, j in zip(dists[1:], nbrs[1:]):
            if len(poly) == 0:
                break
            max_v_dist = float(np.max(np.linalg.norm(poly - pi, axis=1)))
            if float(d_ij) > 2.0 * max_v_dist + 1e-9:
                break
            pj = points[int(j)]
            normal = pj - pi
            if float(np.linalg.norm(normal)) <= 1e-14:
                continue
            offset = 0.5 * (float(np.dot(pj, pj)) - pi_sq)
            poly = _clip_polygon_halfplane_2d(poly, normal, offset)
        polygons.append(poly)
    return polygons


def _voronoi_halfspace_3d_measure(
    pi: np.ndarray,
    nbr_points: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> float:
    """Compute exact 3D Voronoi cell volume intersected with a cuboid via HalfspaceIntersection."""
    box_hs = []
    for k in range(3):
        lo = np.zeros(4, dtype=float)
        lo[k] = -1.0
        lo[3] = bounds_min[k]
        hi = np.zeros(4, dtype=float)
        hi[k] = 1.0
        hi[3] = -bounds_max[k]
        box_hs.append(lo)
        box_hs.append(hi)
    hs_list = [np.asarray(box_hs, dtype=float)]

    if len(nbr_points) > 0:
        diff = nbr_points - pi
        norms = np.linalg.norm(diff, axis=1)
        valid = norms > 1e-14
        if np.any(valid):
            diff_v = diff[valid]
            pj_v = nbr_points[valid]
            rhs = 0.5 * (np.sum(pj_v * pj_v, axis=1) - float(np.dot(pi, pi)))
            hs_list.append(np.column_stack([diff_v, -rhs]))

    hs = np.vstack(hs_list)
    lengths = bounds_max - bounds_min
    eps_margin = 1e-9 * np.maximum(lengths, 1.0)
    interior = np.clip(pi, bounds_min + eps_margin, bounds_max - eps_margin)
    if np.any(hs[:, :3] @ interior + hs[:, 3] >= -1e-12):
        from scipy.optimize import linprog

        a_ub = np.column_stack([hs[:, :3], np.linalg.norm(hs[:, :3], axis=1)])
        b_ub = -hs[:, 3]
        c = np.array([0.0, 0.0, 0.0, -1.0], dtype=float)
        res = linprog(
            c,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=[(None, None), (None, None), (None, None), (0.0, None)],
            method="highs",
        )
        if not res.success or res.x is None or res.x[3] <= 1e-14:
            return 0.0
        interior = res.x[:3]

    hi = HalfspaceIntersection(hs, interior)
    return float(ConvexHull(hi.intersections).volume)


def compute_voronoi_stats(
    centers: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    *,
    periodic: bool = True,
    include_polygons: bool = False,
) -> VoronoiStats:
    """
    Compute Voronoi cell areas (2D) or volumes (3D) and coefficient of variation.

    For periodic domains, seeds are replicated across the $3 \\times 3$ (2D) or
    $3 \\times 3 \\times 3$ (3D) periodic neighborhood so boundary cells are exact.
    For non-periodic domains, Voronoi cells are clipped cleanly to the domain box.

    Parameters
    ----------
    centers : np.ndarray
        Primary inclusion centers of shape ``(N, 2)`` or ``(N, 3)``.
    bounds_min : np.ndarray
        Domain minimum coordinates ``[x_min, y_min(, z_min)]``.
    bounds_max : np.ndarray
        Domain maximum coordinates ``[x_max, y_max(, z_max)]``.
    periodic : bool, optional
        Whether periodic boundary conditions apply (default: True).
    include_polygons : bool, optional
        For 2D, whether to retain ordered Voronoi polygon vertices for plotting.

    Returns
    -------
    VoronoiStats
        Voronoi measure summary and coefficient of variation ($c_{va}$ or $c_{vv}$).
    """
    pts = np.asarray(centers, dtype=float)
    n = len(pts)
    lengths = bounds_max - bounds_min
    domain_measure = float(np.prod(lengths))

    if n == 0:
        return VoronoiStats(
            measures=np.zeros((0,), dtype=float),
            mean=float("nan"),
            std=float("nan"),
            cv=float("nan"),
            min=float("nan"),
            q25=float("nan"),
            median=float("nan"),
            q75=float("nan"),
            max=float("nan"),
            total_measure=0.0,
            polygons=[] if include_polygons else None,
        )

    dim = pts.shape[1]
    min_len = float(np.min(lengths))
    u_pts, inv, dup_counts = _deduplicate_points(pts, tol=1e-11 * max(min_len, 1.0))
    n_u = len(u_pts)

    if n_u == 1:
        u_measures = np.array([domain_measure], dtype=float)
        if dim == 2 and include_polygons:
            x0, y0 = float(bounds_min[0]), float(bounds_min[1])
            x1, y1 = float(bounds_max[0]), float(bounds_max[1])
            u_polys: list[np.ndarray] | None = [
                np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
            ]
        else:
            u_polys = None
    elif dim == 2:
        if periodic:
            shifts = np.array(
                [
                    (dx * lengths[0], dy * lengths[1])
                    for dx in (-1.0, 0.0, 1.0)
                    for dy in (-1.0, 0.0, 1.0)
                ],
                dtype=float,
            )
            tiled = (u_pts[None, :, :] + shifts[:, None, :]).reshape(-1, 2)
            center_offset = 4 * n_u
            u_measures = np.zeros(n_u, dtype=float)
            u_polys = [] if include_polygons else None
            try:
                vor = Voronoi(tiled)
                for i in range(n_u):
                    reg = vor.regions[vor.point_region[center_offset + i]]
                    if not reg or -1 in reg:
                        raise RuntimeError("Unbounded central Voronoi cell.")
                    verts = _sort_ccw_2d(vor.vertices[reg])
                    u_measures[i] = _polygon_area_2d(verts)
                    if u_polys is not None:
                        u_polys.append(verts)
            except Exception:
                # Robust geometric fallback via exact half-plane clipping against 3x3 periodic tiles
                u_measures = np.zeros(n_u, dtype=float)
                if u_polys is not None:
                    u_polys.clear()
                pad_min = bounds_min - lengths
                pad_max = bounds_max + lengths
                box_poly = np.array(
                    [
                        [pad_min[0], pad_min[1]],
                        [pad_max[0], pad_min[1]],
                        [pad_max[0], pad_max[1]],
                        [pad_min[0], pad_max[1]],
                    ],
                    dtype=float,
                )
                tree_t = cKDTree(tiled)
                for i in range(n_u):
                    pi = u_pts[i]
                    dists, nbrs = tree_t.query(pi, k=len(tiled))
                    poly = box_poly
                    pi_sq = float(np.dot(pi, pi))
                    for d_ij, idx_j in zip(dists[1:], nbrs[1:]):
                        if len(poly) == 0:
                            break
                        max_v_dist = float(np.max(np.linalg.norm(poly - pi, axis=1)))
                        if float(d_ij) > 2.0 * max_v_dist + 1e-9:
                            break
                        pj = tiled[int(idx_j)]
                        normal = pj - pi
                        if float(np.linalg.norm(normal)) <= 1e-14:
                            continue
                        offset = 0.5 * (float(np.dot(pj, pj)) - pi_sq)
                        poly = _clip_polygon_halfplane_2d(poly, normal, offset)
                    u_measures[i] = _polygon_area_2d(poly)
                    if u_polys is not None:
                        u_polys.append(poly)
        else:
            polys = _voronoi_2d_clipped_polygons(u_pts, bounds_min, bounds_max)
            u_measures = np.array([_polygon_area_2d(p) for p in polys], dtype=float)
            u_polys = polys if include_polygons else None
    else:
        u_polys = None
        if periodic:
            shifts3 = np.array(
                [
                    (dx * lengths[0], dy * lengths[1], dz * lengths[2])
                    for dx in (-1.0, 0.0, 1.0)
                    for dy in (-1.0, 0.0, 1.0)
                    for dz in (-1.0, 0.0, 1.0)
                ],
                dtype=float,
            )
            tiled3 = (u_pts[None, :, :] + shifts3[:, None, :]).reshape(-1, 3)
            center_offset = 13 * n_u
            u_measures = np.zeros(n_u, dtype=float)
            try:
                vor3 = Voronoi(tiled3)
                for i in range(n_u):
                    reg = vor3.regions[vor3.point_region[center_offset + i]]
                    if not reg or -1 in reg:
                        raise RuntimeError("Unbounded 3D central Voronoi cell.")
                    u_measures[i] = float(ConvexHull(vor3.vertices[reg]).volume)
            except Exception:
                # Robust HalfspaceIntersection fallback
                pad_min3 = bounds_min - lengths
                pad_max3 = bounds_max + lengths
                for i in range(n_u):
                    center_idx = center_offset + i
                    nbrs = np.delete(tiled3, center_idx, axis=0)
                    u_measures[i] = _voronoi_halfspace_3d_measure(
                        u_pts[i], nbrs, pad_min3, pad_max3
                    )
        else:
            neighbors3: list[np.ndarray] | None = None
            if n_u >= 5:
                try:
                    tri = Delaunay(u_pts)
                    indptr, indices = tri.vertex_neighbor_vertices
                    neighbors3 = [
                        indices[indptr[i] : indptr[i + 1]] for i in range(n_u)
                    ]
                except Exception:
                    neighbors3 = None
            u_measures = np.zeros(n_u, dtype=float)
            for i in range(n_u):
                if neighbors3 is not None:
                    nbr_pts = u_pts[neighbors3[i]]
                else:
                    nbr_pts = np.delete(u_pts, i, axis=0)
                u_measures[i] = _voronoi_halfspace_3d_measure(
                    u_pts[i], nbr_pts, bounds_min, bounds_max
                )

    measures = u_measures[inv] / dup_counts[inv]
    polys_out: list[np.ndarray] | None = (
        [u_polys[int(u_idx)] for u_idx in inv]
        if include_polygons and u_polys is not None
        else None
    )
    stats_dict = _summary_scalars(measures)
    return VoronoiStats(
        measures=measures,
        mean=stats_dict["mean"],
        std=stats_dict["std"],
        cv=stats_dict["cv"],
        min=stats_dict["min"],
        q25=stats_dict["q25"],
        median=stats_dict["median"],
        q75=stats_dict["q75"],
        max=stats_dict["max"],
        total_measure=float(np.sum(measures)),
        polygons=polys_out,
    )


# ============================================================================
# Nearest Neighbour Distances (NND1, NND2) & Orientations
# ============================================================================


def _evaluate_scott_kde(
    values: np.ndarray,
    *,
    grid: np.ndarray | None = None,
    n_grid: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate Gaussian KDE with Scott's bandwidth, gracefully handling degenerate samples.
    """
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        empty = np.zeros((0,), dtype=float)
        return (grid if grid is not None else empty), empty

    if len(vals) > _MAX_EXACT_KDE_POINTS:
        step = max(1, len(vals) // _MAX_EXACT_KDE_POINTS)
        vals = np.sort(vals)[::step]

    v_min = float(np.min(vals))
    v_max = float(np.max(vals))
    span = v_max - v_min

    if grid is None:
        pad = max(0.08 * span, 0.05 * max(abs(v_min), 1.0), 1e-3)
        grid = np.linspace(max(0.0, v_min - pad), v_max + pad, n_grid)

    if len(vals) < 2 or float(np.std(vals)) <= 1e-12:
        # Sharp peak for monodisperse / regular lattice
        center = float(vals[0])
        sigma = max(1e-3, 0.01 * max(abs(center), 1.0))
        pdf = stats.norm.pdf(grid, loc=center, scale=sigma)
        return grid, np.asarray(pdf, dtype=float)

    try:
        kde = stats.gaussian_kde(vals, bw_method="scott")
        pdf = kde(grid)
    except np.linalg.LinAlgError:
        center = float(np.mean(vals))
        sigma = max(1e-3, 0.01 * max(abs(center), 1.0))
        pdf = stats.norm.pdf(grid, loc=center, scale=sigma)
    return grid, np.asarray(pdf, dtype=float)


def _compute_nn_tree_query(
    centers: np.ndarray,
    bounds_min: np.ndarray,
    lengths: np.ndarray,
    periodic: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Query up to first 2 nearest neighbors for all primary centers.

    Returns ``(nnd1, nnd2, deltas_to_nn1)``.
    """
    n = len(centers)
    dim = centers.shape[1] if n > 0 else len(lengths)
    if n < 2:
        return (
            np.zeros((0,), dtype=float),
            np.zeros((0,), dtype=float),
            np.zeros((0, dim), dtype=float),
        )

    if periodic:
        pts_tree = np.clip(
            np.mod(centers - bounds_min, lengths),
            0.0,
            np.nextafter(lengths, 0.0),
        )
        tree = cKDTree(pts_tree, boxsize=lengths)
    else:
        pts_tree = centers
        tree = cKDTree(pts_tree)

    k = min(3, n)
    dists, idx = tree.query(pts_tree, k=k)
    nnd1 = np.asarray(dists[:, 1], dtype=float)
    nnd2 = np.asarray(dists[:, 2], dtype=float) if k >= 3 else np.zeros((0,), dtype=float)

    nn1_idx = np.asarray(idx[:, 1], dtype=int)
    deltas = pts_tree[nn1_idx] - pts_tree
    if periodic:
        deltas = deltas - lengths * np.round(deltas / lengths)
    return nnd1, nnd2, deltas


def compute_nnd_stats(
    nnd1: np.ndarray,
    nnd2: np.ndarray,
    *,
    reference_radius: float = 1.0,
    n_kde_grid: int = 200,
) -> NNDStats:
    """
    Compute summary statistics and Scott-bandwidth KDE PDFs for NND1 and NND2.
    """
    r_ref = float(reference_radius) if reference_radius > 1e-15 else 1.0
    d1 = np.asarray(nnd1, dtype=float)
    d2 = np.asarray(nnd2, dtype=float)
    d1_norm = d1 / r_ref
    d2_norm = d2 / r_ref

    s1 = _summary_scalars(d1)
    s2 = _summary_scalars(d2)
    s1n = _summary_scalars(d1_norm)
    s2n = _summary_scalars(d2_norm)

    combined = np.concatenate([d1_norm, d2_norm]) if (len(d1_norm) or len(d2_norm)) else np.zeros((0,))
    if len(combined) > 0:
        c_min = float(np.min(combined))
        c_max = float(np.max(combined))
        span = c_max - c_min
        pad = max(0.08 * span, 0.05 * max(abs(c_min), 1.0), 1e-3)
        grid = np.linspace(max(0.0, c_min - pad), c_max + pad, n_kde_grid)
    else:
        grid = np.zeros((0,), dtype=float)

    _, pdf1 = _evaluate_scott_kde(d1_norm, grid=grid)
    _, pdf2 = _evaluate_scott_kde(d2_norm, grid=grid)

    return NNDStats(
        nnd1=d1,
        nnd2=d2,
        nnd1_norm=d1_norm,
        nnd2_norm=d2_norm,
        nnd1_mean=s1["mean"],
        nnd1_std=s1["std"],
        nnd1_cv=s1["cv"],
        nnd1_min=s1["min"],
        nnd1_median=s1["median"],
        nnd1_max=s1["max"],
        nnd2_mean=s2["mean"],
        nnd2_std=s2["std"],
        nnd2_cv=s2["cv"],
        nnd2_min=s2["min"],
        nnd2_median=s2["median"],
        nnd2_max=s2["max"],
        nnd1_norm_mean=s1n["mean"],
        nnd1_norm_std=s1n["std"],
        nnd2_norm_mean=s2n["mean"],
        nnd2_norm_std=s2n["std"],
        kde_r_norm=grid,
        kde_nnd1_pdf=pdf1,
        kde_nnd2_pdf=pdf2,
    )


def _empirical_cdf_on_grid(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Evaluate empirical CDF $F_n(x) = \\frac{1}{n} \\sum I(X_i \\le x)$ on ``grid``."""
    vals = np.sort(np.asarray(samples, dtype=float))
    if len(vals) == 0:
        return np.full_like(grid, np.nan, dtype=float)
    counts = np.searchsorted(vals, grid, side="right")
    return counts.astype(float) / float(len(vals))


def compute_orientation_stats(
    deltas: np.ndarray,
    *,
    dimension: int,
    n_grid: int = 181,
) -> OrientationStats:
    """
    Compute nearest-neighbour orientation angle distributions and CSR KS tests.

    Evaluates azimuthal angle $\\theta = \\operatorname{atan2}(\\Delta y, \\Delta x) \\bmod 2\\pi$
    in $[0^\\circ, 360^\\circ)$ for both 2D and 3D, and polar angle
    $\\phi = \\arccos(\\Delta z / \\|\\Delta \\mathbf{x}\\|) \\in [0^\\circ, 180^\\circ]$ for 3D.
    """
    theta_grid = np.linspace(0.0, 360.0, n_grid)
    theta_csr = theta_grid / 360.0
    phi_grid = np.linspace(0.0, 180.0, n_grid) if dimension == 3 else None
    phi_csr = (
        0.5 * (1.0 - np.cos(np.deg2rad(phi_grid))) if phi_grid is not None else None
    )

    if len(deltas) == 0:
        return OrientationStats(
            theta_deg=np.zeros((0,), dtype=float),
            theta_grid_deg=theta_grid,
            theta_cdf=np.full_like(theta_grid, np.nan),
            theta_csr_cdf=theta_csr,
            theta_ks_stat=float("nan"),
            theta_ks_pvalue=float("nan"),
            phi_deg=np.zeros((0,), dtype=float) if dimension == 3 else None,
            phi_grid_deg=phi_grid,
            phi_cdf=np.full_like(phi_grid, np.nan) if phi_grid is not None else None,
            phi_csr_cdf=phi_csr,
            phi_ks_stat=float("nan") if dimension == 3 else None,
            phi_ks_pvalue=float("nan") if dimension == 3 else None,
        )

    norms = np.linalg.norm(deltas, axis=1)
    valid = norms > 1e-14
    d_valid = deltas[valid]
    norms_valid = norms[valid]

    if len(d_valid) == 0:
        return OrientationStats(
            theta_deg=np.zeros((0,), dtype=float),
            theta_grid_deg=theta_grid,
            theta_cdf=np.full_like(theta_grid, np.nan),
            theta_csr_cdf=theta_csr,
            theta_ks_stat=float("nan"),
            theta_ks_pvalue=float("nan"),
            phi_deg=np.zeros((0,), dtype=float) if dimension == 3 else None,
            phi_grid_deg=phi_grid,
            phi_cdf=np.full_like(phi_grid, np.nan) if phi_grid is not None else None,
            phi_csr_cdf=phi_csr,
            phi_ks_stat=float("nan") if dimension == 3 else None,
            phi_ks_pvalue=float("nan") if dimension == 3 else None,
        )

    theta_rad = np.mod(np.arctan2(d_valid[:, 1], d_valid[:, 0]), 2.0 * PI)
    theta_deg = np.rad2deg(theta_rad)
    theta_cdf = _empirical_cdf_on_grid(theta_deg, theta_grid)
    ks_theta = stats.kstest(theta_deg / 360.0, "uniform")

    if dimension == 3:
        cos_phi = np.clip(d_valid[:, 2] / norms_valid, -1.0, 1.0)
        phi_rad = np.arccos(cos_phi)
        phi_deg = np.rad2deg(phi_rad)
        assert phi_grid is not None
        phi_cdf = _empirical_cdf_on_grid(phi_deg, phi_grid)
        ks_phi = stats.kstest(0.5 * (1.0 - cos_phi), "uniform")
        phi_ks_stat = float(ks_phi.statistic)
        phi_ks_pval = float(ks_phi.pvalue)
    else:
        phi_deg = None
        phi_cdf = None
        phi_ks_stat = None
        phi_ks_pval = None

    return OrientationStats(
        theta_deg=theta_deg,
        theta_grid_deg=theta_grid,
        theta_cdf=theta_cdf,
        theta_csr_cdf=theta_csr,
        theta_ks_stat=float(ks_theta.statistic),
        theta_ks_pvalue=float(ks_theta.pvalue),
        phi_deg=phi_deg,
        phi_grid_deg=phi_grid,
        phi_cdf=phi_cdf,
        phi_csr_cdf=phi_csr,
        phi_ks_stat=phi_ks_stat,
        phi_ks_pvalue=phi_ks_pval,
    )


# ============================================================================
# Ripley's K(r), Residual L(r), and Radial Distribution Function G(r)
# ============================================================================


def compute_radial_stats(
    centers: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    *,
    periodic: bool = True,
    r_max: float | None = None,
    n_bins: int = 60,
    reference_radius: float = 1.0,
) -> RadialStats:
    """
    Compute Ripley's $K(r)$, residual $L(r)$, and radial distribution function $G(r)$.

    When ``periodic=True``, avoids boundary edge effects by replicating the
    primary unit cell across periodic image tiles covering ``r_max``.
    When ``periodic=False``, uses exact box translation edge correction
    $w_{ij} = |\\Omega| / \\prod_k (L_k - |\\Delta_k|)$.
    """
    pts = np.asarray(centers, dtype=float)
    n = len(pts)
    lengths = bounds_max - bounds_min
    dim = len(lengths)
    domain_measure = float(np.prod(lengths))
    min_len = float(np.min(lengths))
    r_ref = float(reference_radius) if reference_radius > 1e-15 else 1.0

    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")

    eff_r_max = float(0.5 * min_len) if r_max is None else float(r_max)
    if eff_r_max <= 0.0:
        raise ValueError(f"r_max must be positive, got {eff_r_max}.")
    if not periodic and eff_r_max >= min_len:
        raise ValueError(
            f"For non-periodic domains, r_max ({eff_r_max:g}) must be strictly "
            f"less than the shortest domain side ({min_len:g})."
        )

    r_edges = np.linspace(0.0, eff_r_max, int(n_bins) + 1)
    r_eval = r_edges[1:]
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    r_norm = r_eval / r_ref
    r_mid_norm = r_mid / r_ref

    if dim == 2:
        shell_measure = PI * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    else:
        shell_measure = (4.0 / 3.0) * PI * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)

    if n < 2:
        k_r = np.zeros_like(r_eval)
        l_r = -r_eval.copy()
        g_r = np.zeros_like(r_mid)
    else:
        if periodic:
            pts_wrap = np.clip(
                np.mod(pts - bounds_min, lengths),
                0.0,
                np.nextafter(lengths, 0.0),
            )
            tile_ranges = [
                range(-int(np.ceil(eff_r_max / lk)), int(np.ceil(eff_r_max / lk)) + 1)
                for lk in lengths
            ]
            if dim == 2:
                shifts = np.array(
                    [
                        (mx * lengths[0], my * lengths[1])
                        for mx in tile_ranges[0]
                        for my in tile_ranges[1]
                    ],
                    dtype=float,
                )
            else:
                shifts = np.array(
                    [
                        (mx * lengths[0], my * lengths[1], mz * lengths[2])
                        for mx in tile_ranges[0]
                        for my in tile_ranges[1]
                        for mz in tile_ranges[2]
                    ],
                    dtype=float,
                )
            tiled = (pts_wrap[None, :, :] + shifts[:, None, :]).reshape(-1, dim)
            tree_p = cKDTree(pts_wrap)
            tree_t = cKDTree(tiled)
            counts_le = tree_p.count_neighbors(tree_t, r_edges).astype(float)
            cum_counts = np.maximum(0.0, counts_le[1:] - float(n))
            annulus_counts = np.maximum(0.0, np.diff(counts_le))
            scale = domain_measure / float(n * n)
            k_r = scale * cum_counts
            dk_r = scale * annulus_counts
        else:
            tree = cKDTree(pts)
            pairs = tree.query_pairs(eff_r_max, output_type="ndarray")
            if len(pairs) > 0:
                diff = np.abs(pts[pairs[:, 0]] - pts[pairs[:, 1]])
                dists = np.linalg.norm(diff, axis=1)
                overlap_box = np.prod(
                    np.maximum(lengths - diff, 1e-12 * lengths), axis=1
                )
                weights = 2.0 * (domain_measure / overlap_box)
                annulus_w, _ = np.histogram(dists, bins=r_edges, weights=weights)
            else:
                annulus_w = np.zeros(len(r_eval), dtype=float)
            scale = domain_measure / float(n * n)
            dk_r = scale * annulus_w
            k_r = np.cumsum(dk_r)

        if dim == 2:
            l_r = np.sqrt(np.maximum(k_r, 0.0) / PI) - r_eval
        else:
            l_r = np.cbrt(3.0 * np.maximum(k_r, 0.0) / (4.0 * PI)) - r_eval
        g_r = dk_r / shell_measure

    l_r_norm = l_r / r_ref
    l_max_abs_norm = float(np.max(np.abs(l_r_norm))) if len(l_r_norm) else float("nan")
    tail_mask = r_eval >= 0.5 * eff_r_max
    l_tail_mean_norm = (
        float(np.mean(l_r_norm[tail_mask])) if np.any(tail_mask) else float("nan")
    )
    if len(g_r):
        pk_idx = int(np.argmax(g_r))
        g_peak = float(g_r[pk_idx])
        g_peak_r_norm = float(r_mid_norm[pk_idx])
    else:
        g_peak = float("nan")
        g_peak_r_norm = float("nan")
    mid_tail_mask = r_mid >= 0.5 * eff_r_max
    g_tail_mean = (
        float(np.mean(g_r[mid_tail_mask]))
        if np.any(mid_tail_mask)
        else float("nan")
    )

    return RadialStats(
        r_edges=r_edges,
        r=r_eval,
        r_norm=r_norm,
        r_mid=r_mid,
        r_mid_norm=r_mid_norm,
        k_r=k_r,
        l_r=l_r,
        l_r_norm=l_r_norm,
        g_r=g_r,
        l_max_abs_norm=l_max_abs_norm,
        l_tail_mean_norm=l_tail_mean_norm,
        g_peak=g_peak,
        g_peak_r_norm=g_peak_r_norm,
        g_tail_mean=g_tail_mean,
    )


# ============================================================================
# Single-Cell & Multi-RVE Entry Points
# ============================================================================


def _compute_cell_statistics_from_geom(
    geom: dict[str, Any],
    *,
    selected_metrics: set[str],
    r_max: float | None = None,
    n_bins: int = 60,
    reference_radius: float | None = None,
    include_voronoi_polygons: bool = False,
    index: int | None = None,
    seed: int | None = None,
    status: str | None = None,
) -> CellStatistics:
    """Compute requested statistical metrics from pre-extracted cell geometry."""
    dim = int(geom["dimension"])
    is_periodic = bool(geom["periodic"])
    centers = geom["centers"]
    bounds_min = geom["bounds_min"]
    bounds_max = geom["bounds_max"]
    lengths = geom["lengths"]
    ref_r = (
        float(reference_radius)
        if reference_radius is not None and reference_radius > 0.0
        else float(geom["reference_radius"])
    )
    if ref_r <= 0.0:
        ref_r = 1.0

    vor_stats = (
        compute_voronoi_stats(
            centers,
            bounds_min,
            bounds_max,
            periodic=is_periodic,
            include_polygons=include_voronoi_polygons,
        )
        if "voronoi" in selected_metrics
        else None
    )

    nnd_stats = None
    ori_stats = None
    if "nnd" in selected_metrics or "orientation" in selected_metrics:
        nnd1, nnd2, deltas = _compute_nn_tree_query(
            centers, bounds_min, lengths, is_periodic
        )
        if "nnd" in selected_metrics:
            nnd_stats = compute_nnd_stats(
                nnd1, nnd2, reference_radius=ref_r
            )
        if "orientation" in selected_metrics:
            ori_stats = compute_orientation_stats(deltas, dimension=dim)

    radial_stats = (
        compute_radial_stats(
            centers,
            bounds_min,
            bounds_max,
            periodic=is_periodic,
            r_max=r_max,
            n_bins=n_bins,
            reference_radius=ref_r,
        )
        if "ripley" in selected_metrics or "rdf" in selected_metrics
        else None
    )

    return CellStatistics(
        index=index,
        seed=seed,
        status=status,
        dimension=dim,
        periodic=is_periodic,
        domain_bounds=geom["bounds_tuple"],
        domain_measure=float(geom["domain_measure"]),
        num_primary=int(geom["num_primary"]),
        num_periodic_copies=int(geom["num_periodic_copies"]),
        num_total=int(geom["num_total"]),
        realized_vf=float(geom["realized_vf"]),
        reference_radius=float(geom["reference_radius"]),
        equiv_radius_std=float(geom["equiv_radius_std"]),
        phase_counts=dict(geom["phase_counts"]),
        shape_factor_mean=geom["shape_factor_mean"],
        shape_factor_std=geom["shape_factor_std"],
        min_surface_gap=geom["min_surface_gap"],
        overlap_pair_count=int(geom["overlap_pair_count"]),
        voronoi=vor_stats,
        nnd=nnd_stats,
        orientation=ori_stats,
        radial=radial_stats,
    )


def compute_cell_statistics(
    cell: Cell,
    *,
    periodic: bool | None = None,
    r_max: float | None = None,
    n_bins: int = 60,
    reference_radius: float | None = None,
    include_voronoi_polygons: bool = False,
    metrics: Sequence[str] | None = None,
    index: int | None = None,
    seed: int | None = None,
    status: str | None = None,
) -> CellStatistics:
    """
    Compute statistical validation metrics for a single 2D or 3D ``Cell``.

    Parameters
    ----------
    cell : Cell
        Target 2D or 3D unit cell / RVE.
    periodic : bool or None, optional
        Whether to treat the cell as periodic. If ``None``, auto-detects from
        the presence of periodic ghost copies (``len(cell.periodic_shapes) > 0``).
    r_max : float or None, optional
        Maximum radial search distance for Ripley's $K(r)/L(r)$ and RDF $G(r)$.
        Defaults to ``0.5 * min(L_x, L_y[, L_z])``.
    n_bins : int, optional
        Number of radial bins for Ripley's $K/L$ and RDF $G$ (default: ``60``).
    reference_radius : float or None, optional
        Normalizing characteristic radius $R$. Defaults to mean equivalent radius
        of primary inclusions.
    include_voronoi_polygons : bool, optional
        If True and 2D, retains Voronoi polygon vertices for tessellation plotting.
    metrics : sequence of str or None, optional
        Subset of metrics to compute (``'voronoi'``, ``'nnd'``, ``'orientation'``,
        ``'ripley'``, ``'rdf'``, or ``'all'``). Defaults to all metrics.
    index : int or None, optional
        Optional cell index metadata.
    seed : int or None, optional
        Optional RNG seed metadata.
    status : str or None, optional
        Optional solver status metadata.

    Returns
    -------
    CellStatistics
        Complete computed statistical validation metrics for ``cell``.
    """
    selected = _normalize_metric_selection(metrics)
    geom = _extract_cell_geometry(cell, periodic=periodic)
    return _compute_cell_statistics_from_geom(
        geom,
        selected_metrics=selected,
        r_max=r_max,
        n_bins=n_bins,
        reference_radius=reference_radius,
        include_voronoi_polygons=include_voronoi_polygons,
        index=index,
        seed=seed,
        status=status,
    )


def _init_stats_worker(custom_shape_paths: tuple[str, ...]) -> None:
    """Initialize a parallel stats worker process once."""
    for env_key in _STATS_THREAD_ENV_VARS:
        os.environ.setdefault(env_key, "1")
    if custom_shape_paths:
        from .registry import ShapeRegistry

        for p_str in custom_shape_paths:
            ShapeRegistry.load_file(p_str)


def _stats_worker_task(
    cell_dict: dict[str, Any],
    *,
    periodic: bool | None,
    r_max: float | None,
    n_bins: int,
    reference_radius: float | None,
    selected_metrics: tuple[str, ...],
    index: int,
    seed: int | None,
    status: str | None,
) -> CellStatistics:
    """Top-level picklable worker evaluating stats for one serialized cell."""
    cell = Cell.from_dict(cell_dict)
    return compute_cell_statistics(
        cell,
        periodic=periodic,
        r_max=r_max,
        n_bins=n_bins,
        reference_radius=reference_radius,
        include_voronoi_polygons=False,
        metrics=selected_metrics,
        index=index,
        seed=seed,
        status=status,
    )


def _jsonl_stats_worker_task(
    raw_line: str,
    pos: int,
    *,
    periodic: bool | None,
    r_max: float | None,
    n_bins: int,
    reference_radius: float | None,
    selected_metrics: tuple[str, ...],
) -> CellStatistics:
    """Top-level picklable worker evaluating stats for one JSONL line."""
    rec = json.loads(raw_line)
    if isinstance(rec, dict) and "cell" in rec and "domain" not in rec:
        cell_dict = rec["cell"]
        idx = int(rec.get("index", pos))
        seed = rec.get("seed")
        status = rec.get("status")
    else:
        cell_dict = rec
        idx = pos
        seed = None
        status = None
    cell = Cell.from_dict(cell_dict)
    return compute_cell_statistics(
        cell,
        periodic=periodic,
        r_max=r_max,
        n_bins=n_bins,
        reference_radius=reference_radius,
        include_voronoi_polygons=False,
        metrics=selected_metrics,
        index=idx,
        seed=seed,
        status=status,
    )


class _WelfordAccumulator:
    """Online mean and population variance accumulator in $O(1)$ memory."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.count = 0
        self.mean = np.zeros(shape, dtype=float)
        self.m2 = np.zeros(shape, dtype=float)

    def update(self, arr: np.ndarray) -> None:
        self.count += 1
        delta = arr - self.mean
        self.mean += delta / float(self.count)
        delta2 = arr - self.mean
        self.m2 += delta * delta2

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        if self.count == 0:
            return self.mean.copy(), np.zeros_like(self.mean)
        if self.count == 1:
            return self.mean.copy(), np.zeros_like(self.mean)
        var = np.maximum(self.m2 / float(self.count), 0.0)
        return self.mean.copy(), np.sqrt(var)


def _strip_cell_arrays(cs: CellStatistics) -> CellStatistics:
    """Return a copy of CellStatistics with heavy per-inclusion arrays cleared."""
    return CellStatistics(
        index=cs.index,
        seed=cs.seed,
        status=cs.status,
        dimension=cs.dimension,
        periodic=cs.periodic,
        domain_bounds=cs.domain_bounds,
        domain_measure=cs.domain_measure,
        num_primary=cs.num_primary,
        num_periodic_copies=cs.num_periodic_copies,
        num_total=cs.num_total,
        realized_vf=cs.realized_vf,
        reference_radius=cs.reference_radius,
        equiv_radius_std=cs.equiv_radius_std,
        phase_counts=cs.phase_counts,
        shape_factor_mean=cs.shape_factor_mean,
        shape_factor_std=cs.shape_factor_std,
        min_surface_gap=cs.min_surface_gap,
        overlap_pair_count=cs.overlap_pair_count,
        voronoi=None,
        nnd=None,
        orientation=None,
        radial=None,
    )


def _aggregate_cell_statistics(
    cell_stats_iter: Iterable[CellStatistics],
    *,
    selected_metrics: set[str],
    store_per_cell: bool,
    reference_radius_override: float | None = None,
) -> BatchStatistics:
    """Aggregate a sequence/stream of aligned CellStatistics into BatchStatistics."""
    per_cell_objs: list[CellStatistics] = []
    per_cell_summaries: list[dict[str, Any]] = []

    dim: int | None = None
    periodic_flags: list[bool] = []
    vfs: list[float] = []
    n_primaries: list[int] = []
    ref_radii: list[float] = []
    sf_means: list[float] = []
    min_gaps: list[float] = []
    cells_with_overlaps = 0

    vor_cvs: list[float] = []
    vor_norm_measures: list[np.ndarray] = []

    nnd1_all: list[np.ndarray] = []
    nnd2_all: list[np.ndarray] = []
    nnd1_rve_means: list[float] = []
    nnd2_rve_means: list[float] = []

    theta_all: list[np.ndarray] = []
    phi_all: list[np.ndarray] = []
    theta_grid_deg: np.ndarray | None = None
    theta_csr_cdf: np.ndarray | None = None
    phi_grid_deg: np.ndarray | None = None
    phi_csr_cdf: np.ndarray | None = None
    theta_cdf_acc: _WelfordAccumulator | None = None
    phi_cdf_acc: _WelfordAccumulator | None = None

    r_edges: np.ndarray | None = None
    r_eval: np.ndarray | None = None
    r_mid: np.ndarray | None = None
    k_acc: _WelfordAccumulator | None = None
    l_acc: _WelfordAccumulator | None = None
    g_acc: _WelfordAccumulator | None = None

    for cs in cell_stats_iter:
        if dim is None:
            dim = cs.dimension
        elif cs.dimension != dim:
            raise ValueError(
                f"Cannot combine cells of mixed dimensions ({dim}D and {cs.dimension}D)."
            )

        periodic_flags.append(cs.periodic)
        vfs.append(cs.realized_vf)
        n_primaries.append(cs.num_primary)
        if cs.num_primary > 0:
            ref_radii.append(cs.reference_radius)
        if cs.shape_factor_mean is not None:
            sf_means.append(cs.shape_factor_mean)
        if cs.min_surface_gap is not None:
            min_gaps.append(cs.min_surface_gap)
        if cs.overlap_pair_count > 0:
            cells_with_overlaps += 1

        if cs.voronoi is not None:
            if np.isfinite(cs.voronoi.cv):
                vor_cvs.append(cs.voronoi.cv)
            if np.isfinite(cs.voronoi.mean) and cs.voronoi.mean > 1e-15:
                vor_norm_measures.append(cs.voronoi.measures / cs.voronoi.mean)

        if cs.nnd is not None:
            if len(cs.nnd.nnd1) > 0:
                nnd1_all.append(cs.nnd.nnd1)
                nnd1_rve_means.append(cs.nnd.nnd1_mean)
            if len(cs.nnd.nnd2) > 0:
                nnd2_all.append(cs.nnd.nnd2)
                nnd2_rve_means.append(cs.nnd.nnd2_mean)

        if cs.orientation is not None:
            if theta_grid_deg is None:
                theta_grid_deg = cs.orientation.theta_grid_deg
                theta_csr_cdf = cs.orientation.theta_csr_cdf
                theta_cdf_acc = _WelfordAccumulator(theta_grid_deg.shape)
            if len(cs.orientation.theta_deg) > 0:
                theta_all.append(cs.orientation.theta_deg)
                assert theta_cdf_acc is not None
                theta_cdf_acc.update(cs.orientation.theta_cdf)

            if dim == 3 and cs.orientation.phi_grid_deg is not None:
                if phi_grid_deg is None:
                    phi_grid_deg = cs.orientation.phi_grid_deg
                    phi_csr_cdf = cs.orientation.phi_csr_cdf
                    phi_cdf_acc = _WelfordAccumulator(phi_grid_deg.shape)
                if cs.orientation.phi_deg is not None and len(cs.orientation.phi_deg) > 0:
                    phi_all.append(cs.orientation.phi_deg)
                    assert phi_cdf_acc is not None and cs.orientation.phi_cdf is not None
                    phi_cdf_acc.update(cs.orientation.phi_cdf)

        if cs.radial is not None:
            if r_edges is None:
                r_edges = cs.radial.r_edges
                r_eval = cs.radial.r
                r_mid = cs.radial.r_mid
                k_acc = _WelfordAccumulator(r_eval.shape)
                l_acc = _WelfordAccumulator(r_eval.shape)
                g_acc = _WelfordAccumulator(r_mid.shape)
            assert k_acc is not None and l_acc is not None and g_acc is not None
            k_acc.update(cs.radial.k_r)
            l_acc.update(cs.radial.l_r)
            g_acc.update(cs.radial.g_r)

        per_cell_summaries.append(cs.summary_dict())
        if store_per_cell:
            per_cell_objs.append(cs)

    num_cells = len(per_cell_summaries)
    if num_cells == 0 or dim is None:
        raise ValueError("Cannot compute batch statistics for an empty sequence of cells.")

    if reference_radius_override is not None and reference_radius_override > 0.0:
        ref_r_mean = float(reference_radius_override)
        ref_r_std = 0.0
    elif ref_radii:
        weights = np.asarray(
            [n for n in n_primaries if n > 0], dtype=float
        )
        r_arr = np.asarray(ref_radii, dtype=float)
        ref_r_mean = float(np.average(r_arr, weights=weights))
        ref_r_std = float(np.std(r_arr, ddof=0)) if len(r_arr) > 1 else 0.0
    else:
        ref_r_mean = 1.0
        ref_r_std = 0.0

    r_norm_denom = ref_r_mean if ref_r_mean > 1e-15 else 1.0

    vf_s = _summary_scalars(np.asarray(vfs, dtype=float))
    np_arr = np.asarray(n_primaries, dtype=float)
    np_mean = float(np.mean(np_arr))
    np_std = float(np.std(np_arr, ddof=0)) if len(np_arr) > 1 else 0.0

    sf_mean_out = float(np.mean(sf_means)) if sf_means else None
    sf_std_out = (
        float(np.std(sf_means, ddof=0))
        if len(sf_means) > 1
        else (0.0 if sf_means else None)
    )
    min_gap_out = float(np.min(min_gaps)) if min_gaps else None

    # Voronoi aggregation
    vor_cv_arr: np.ndarray | None = None
    vor_cv_stats: dict[str, float] | None = None
    vor_pooled_cv: float | None = None
    if "voronoi" in selected_metrics and vor_cvs:
        vor_cv_arr = np.asarray(vor_cvs, dtype=float)
        vor_cv_stats = _summary_scalars(vor_cv_arr)
        if vor_norm_measures:
            pooled_norm = np.concatenate(vor_norm_measures)
            vor_pooled_cv = _summary_scalars(pooled_norm)["cv"]

    # NND aggregation
    nnd_kwargs: dict[str, Any] = {}
    if "nnd" in selected_metrics and nnd1_all:
        pooled_1 = np.concatenate(nnd1_all)
        pooled_2 = np.concatenate(nnd2_all) if nnd2_all else np.zeros((0,), dtype=float)
        nnd_combined = compute_nnd_stats(
            pooled_1, pooled_2, reference_radius=r_norm_denom
        )
        rve1_norm = np.asarray(nnd1_rve_means, dtype=float) / r_norm_denom
        rve2_norm = (
            np.asarray(nnd2_rve_means, dtype=float) / r_norm_denom
            if nnd2_rve_means
            else np.zeros((0,), dtype=float)
        )
        rve1_s = _summary_scalars(rve1_norm)
        rve2_s = _summary_scalars(rve2_norm)
        nnd_kwargs = {
            "nnd1_mean": nnd_combined.nnd1_mean,
            "nnd1_std": nnd_combined.nnd1_std,
            "nnd2_mean": nnd_combined.nnd2_mean,
            "nnd2_std": nnd_combined.nnd2_std,
            "nnd1_norm_mean": nnd_combined.nnd1_norm_mean,
            "nnd1_norm_std": nnd_combined.nnd1_norm_std,
            "nnd1_norm_cv": nnd_combined.nnd1_cv,
            "nnd1_norm_median": nnd_combined.nnd1_median / r_norm_denom,
            "nnd2_norm_mean": nnd_combined.nnd2_norm_mean,
            "nnd2_norm_std": nnd_combined.nnd2_norm_std,
            "nnd2_norm_cv": nnd_combined.nnd2_cv,
            "nnd2_norm_median": nnd_combined.nnd2_median / r_norm_denom,
            "per_rve_nnd1_norm_mean": rve1_s["mean"],
            "per_rve_nnd1_norm_std": rve1_s["std"],
            "per_rve_nnd2_norm_mean": rve2_s["mean"],
            "per_rve_nnd2_norm_std": rve2_s["std"],
            "kde_r_norm": nnd_combined.kde_r_norm,
            "kde_nnd1_pdf": nnd_combined.kde_nnd1_pdf,
            "kde_nnd2_pdf": nnd_combined.kde_nnd2_pdf,
        }

    # Orientation aggregation
    ori_kwargs: dict[str, Any] = {}
    if "orientation" in selected_metrics and theta_grid_deg is not None:
        pooled_th = (
            np.concatenate(theta_all) if theta_all else np.zeros((0,), dtype=float)
        )
        th_cdf_pooled = _empirical_cdf_on_grid(pooled_th, theta_grid_deg)
        if theta_cdf_acc is not None and theta_cdf_acc.count > 0:
            th_rve_mean, th_rve_std = theta_cdf_acc.finalize()
        else:
            th_rve_mean = np.full_like(theta_grid_deg, np.nan)
            th_rve_std = np.full_like(theta_grid_deg, np.nan)
        if len(pooled_th) > 0:
            ks_th = stats.kstest(pooled_th / 360.0, "uniform")
            th_ks_stat, th_ks_p = float(ks_th.statistic), float(ks_th.pvalue)
        else:
            th_ks_stat, th_ks_p = float("nan"), float("nan")

        ori_kwargs.update(
            {
                "theta_grid_deg": theta_grid_deg,
                "theta_cdf_pooled": th_cdf_pooled,
                "theta_cdf_rve_mean": th_rve_mean,
                "theta_cdf_rve_std": th_rve_std,
                "theta_csr_cdf": theta_csr_cdf,
                "theta_ks_stat": th_ks_stat,
                "theta_ks_pvalue": th_ks_p,
            }
        )

        if dim == 3 and phi_grid_deg is not None:
            pooled_ph = (
                np.concatenate(phi_all) if phi_all else np.zeros((0,), dtype=float)
            )
            ph_cdf_pooled = _empirical_cdf_on_grid(pooled_ph, phi_grid_deg)
            if phi_cdf_acc is not None and phi_cdf_acc.count > 0:
                ph_rve_mean, ph_rve_std = phi_cdf_acc.finalize()
            else:
                ph_rve_mean = np.full_like(phi_grid_deg, np.nan)
                ph_rve_std = np.full_like(phi_grid_deg, np.nan)
            if len(pooled_ph) > 0:
                ks_ph = stats.kstest(
                    0.5 * (1.0 - np.cos(np.deg2rad(pooled_ph))), "uniform"
                )
                ph_ks_stat, ph_ks_p = float(ks_ph.statistic), float(ks_ph.pvalue)
            else:
                ph_ks_stat, ph_ks_p = float("nan"), float("nan")

            ori_kwargs.update(
                {
                    "phi_grid_deg": phi_grid_deg,
                    "phi_cdf_pooled": ph_cdf_pooled,
                    "phi_cdf_rve_mean": ph_rve_mean,
                    "phi_cdf_rve_std": ph_rve_std,
                    "phi_csr_cdf": phi_csr_cdf,
                    "phi_ks_stat": ph_ks_stat,
                    "phi_ks_pvalue": ph_ks_p,
                }
            )

    # Radial (Ripley & RDF) aggregation
    radial_kwargs: dict[str, Any] = {}
    if (
        ("ripley" in selected_metrics or "rdf" in selected_metrics)
        and r_edges is not None
        and r_eval is not None
        and r_mid is not None
        and k_acc is not None
        and l_acc is not None
        and g_acc is not None
    ):
        k_mean, k_std = k_acc.finalize()
        l_mean, l_std = l_acc.finalize()
        g_mean, g_std = g_acc.finalize()

        r_norm = r_eval / r_norm_denom
        r_mid_norm = r_mid / r_norm_denom
        l_norm_mean = l_mean / r_norm_denom
        l_norm_std = l_std / r_norm_denom

        eff_r_max = float(r_edges[-1])
        tail_mask = r_eval >= 0.5 * eff_r_max
        l_tail_mean_norm = (
            float(np.mean(l_norm_mean[tail_mask]))
            if np.any(tail_mask)
            else float("nan")
        )
        if len(g_mean):
            pk_idx = int(np.argmax(g_mean))
            g_peak = float(g_mean[pk_idx])
            g_peak_r_norm = float(r_mid_norm[pk_idx])
        else:
            g_peak = float("nan")
            g_peak_r_norm = float("nan")
        mid_tail_mask = r_mid >= 0.5 * eff_r_max
        g_tail_mean = (
            float(np.mean(g_mean[mid_tail_mask]))
            if np.any(mid_tail_mask)
            else float("nan")
        )

        radial_kwargs.update(
            {
                "r_edges": r_edges,
                "r": r_eval,
                "r_norm": r_norm,
                "r_mid": r_mid,
                "r_mid_norm": r_mid_norm,
                "k_r_mean": k_mean,
                "k_r_std": k_std,
                "l_r_mean": l_mean,
                "l_r_std": l_std,
                "l_r_norm_mean": l_norm_mean,
                "l_r_norm_std": l_norm_std,
                "g_r_mean": g_mean,
                "g_r_std": g_std,
                "l_tail_mean_norm": l_tail_mean_norm,
                "g_peak": g_peak,
                "g_peak_r_norm": g_peak_r_norm,
                "g_tail_mean": g_tail_mean,
            }
        )

    return BatchStatistics(
        num_cells=num_cells,
        dimension=dim,
        periodic=all(periodic_flags),
        reference_radius_mean=ref_r_mean,
        reference_radius_std=ref_r_std,
        realized_vf_mean=vf_s["mean"],
        realized_vf_std=vf_s["std"],
        realized_vf_min=vf_s["min"],
        realized_vf_max=vf_s["max"],
        num_primary_mean=np_mean,
        num_primary_std=np_std,
        num_primary_min=int(np.min(n_primaries)),
        num_primary_max=int(np.max(n_primaries)),
        shape_factor_mean=sf_mean_out,
        shape_factor_std=sf_std_out,
        min_surface_gap_min=min_gap_out,
        cells_with_overlaps=cells_with_overlaps,
        voronoi_cv_values=vor_cv_arr,
        voronoi_cv_mean=vor_cv_stats["mean"] if vor_cv_stats else None,
        voronoi_cv_std=vor_cv_stats["std"] if vor_cv_stats else None,
        voronoi_cv_median=vor_cv_stats["median"] if vor_cv_stats else None,
        voronoi_cv_q25=vor_cv_stats["q25"] if vor_cv_stats else None,
        voronoi_cv_q75=vor_cv_stats["q75"] if vor_cv_stats else None,
        voronoi_cv_min=vor_cv_stats["min"] if vor_cv_stats else None,
        voronoi_cv_max=vor_cv_stats["max"] if vor_cv_stats else None,
        voronoi_pooled_cv=vor_pooled_cv,
        **nnd_kwargs,
        **ori_kwargs,
        **radial_kwargs,
        per_cell_summaries=tuple(per_cell_summaries),
        per_cell=tuple(per_cell_objs),
    )


def compute_batch_statistics(
    cells: Sequence[Cell],
    *,
    periodic: bool | None = None,
    r_max: float | None = None,
    n_bins: int = 60,
    reference_radius: float | None = None,
    metrics: Sequence[str] | None = None,
    num_workers: int = 1,
    store_per_cell: bool = True,
    indices: Sequence[int] | None = None,
    seeds: Sequence[int | None] | None = None,
    statuses: Sequence[str | None] | None = None,
    custom_shapes: Sequence[str | Path] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> BatchStatistics:
    """
    Compute combined and per-cell statistical validation metrics across multiple RVEs.

    Parameters
    ----------
    cells : Sequence[Cell]
        Non-empty sequence of 2D or 3D cells of uniform spatial dimension.
    periodic : bool or None, optional
        Override periodicity detection across all cells (``None`` = auto per cell).
    r_max : float or None, optional
        Common radial cutoff for Ripley's $K/L$ and RDF $G$. If ``None``, uses
        ``0.5 * min(L_min)`` across all cells so curves align on an identical grid.
    n_bins : int, optional
        Number of radial bins (default: ``60``).
    reference_radius : float or None, optional
        Normalizing characteristic radius $R$. Defaults to pooled mean equivalent radius.
    metrics : sequence of str or None, optional
        Subset of metrics to evaluate (default: all).
    num_workers : int, optional
        Parallel worker processes (``1`` = sequential, ``0`` / ``-1`` = all CPUs).
    store_per_cell : bool, optional
        Whether to retain full :class:`CellStatistics` objects in ``per_cell``
        (default: ``True``). Set ``False`` for very large batches to save RAM.
    indices : sequence of int or None, optional
        Optional cell index labels matching ``cells``.
    seeds : sequence of (int or None) or None, optional
        Optional RNG seeds matching ``cells``.
    statuses : sequence of (str or None) or None, optional
        Optional solver status strings matching ``cells``.
    custom_shapes : sequence of (str or Path) or None, optional
        Optional custom shape Python files needed by parallel worker processes.
    on_progress : callable, optional
        Optional ``(done, total)`` progress callback.

    Returns
    -------
    BatchStatistics
        Aggregated ensemble statistics and per-cell summaries.
    """
    cell_list = list(cells)
    n_cells = len(cell_list)
    if n_cells == 0:
        raise ValueError("cells must be a non-empty sequence of Cell objects.")

    selected = _normalize_metric_selection(metrics)
    dims = {c.dimension for c in cell_list}
    if len(dims) != 1:
        raise ValueError(
            f"All cells in a batch must share the same dimension, got {sorted(dims)}."
        )

    # Compute common radial cutoff r_max if needed so radial curves align exactly
    eff_r_max = r_max
    if eff_r_max is None and ("ripley" in selected or "rdf" in selected):
        min_sides: list[float] = []
        for c in cell_list:
            lx = c.domain.x_bounds[1] - c.domain.x_bounds[0]
            ly = c.domain.y_bounds[1] - c.domain.y_bounds[0]
            if c.dimension == 3:
                lz = c.domain.z_bounds[1] - c.domain.z_bounds[0]
                min_sides.append(min(lx, ly, lz))
            else:
                min_sides.append(min(lx, ly))
        eff_r_max = 0.5 * min(min_sides)

    resolved_workers = (os.cpu_count() or 1) if num_workers <= 0 else num_workers
    effective_workers = max(1, min(resolved_workers, n_cells))
    cs_paths = tuple(str(Path(p).resolve()) for p in (custom_shapes or ()))

    cell_indices = (
        list(indices) if indices is not None else list(range(n_cells))
    )
    cell_seeds = list(seeds) if seeds is not None else [None] * n_cells
    cell_statuses = (
        list(statuses) if statuses is not None else [None] * n_cells
    )

    per_cell_results: list[CellStatistics | None] = [None] * n_cells
    sel_tuple = tuple(sorted(selected))

    if effective_workers == 1:
        for pos, cell in enumerate(cell_list):
            per_cell_results[pos] = compute_cell_statistics(
                cell,
                periodic=periodic,
                r_max=eff_r_max,
                n_bins=n_bins,
                reference_radius=reference_radius,
                include_voronoi_polygons=False,
                metrics=sel_tuple,
                index=cell_indices[pos],
                seed=cell_seeds[pos],
                status=cell_statuses[pos],
            )
            if on_progress is not None:
                on_progress(pos + 1, n_cells)
    else:
        max_in_flight = effective_workers * 3
        in_flight: dict[Future[CellStatistics], int] = {}
        done_count = 0

        with ProcessPoolExecutor(
            max_workers=effective_workers,
            initializer=_init_stats_worker,
            initargs=(cs_paths,),
        ) as executor:
            for pos, cell in enumerate(cell_list):
                fut = executor.submit(
                    _stats_worker_task,
                    cell.to_dict(),
                    periodic=periodic,
                    r_max=eff_r_max,
                    n_bins=n_bins,
                    reference_radius=reference_radius,
                    selected_metrics=sel_tuple,
                    index=cell_indices[pos],
                    seed=cell_seeds[pos],
                    status=cell_statuses[pos],
                )
                in_flight[fut] = pos
                if len(in_flight) >= max_in_flight:
                    done_futs, _ = wait(
                        in_flight.keys(), return_when=FIRST_COMPLETED
                    )
                    for df in done_futs:
                        p = in_flight.pop(df)
                        per_cell_results[p] = df.result()
                        done_count += 1
                        if on_progress is not None:
                            on_progress(done_count, n_cells)
            while in_flight:
                done_futs, _ = wait(
                    in_flight.keys(), return_when=FIRST_COMPLETED
                )
                for df in done_futs:
                    p = in_flight.pop(df)
                    per_cell_results[p] = df.result()
                    done_count += 1
                    if on_progress is not None:
                        on_progress(done_count, n_cells)

    ordered = [r for r in per_cell_results if r is not None]
    return _aggregate_cell_statistics(
        ordered,
        selected_metrics=selected,
        store_per_cell=store_per_cell,
        reference_radius_override=reference_radius,
    )


def _compute_jsonl_streaming_stats(
    jsonl_path: Path,
    *,
    indices: Sequence[int] | None = None,
    periodic: bool | None = None,
    r_max: float | None = None,
    n_bins: int = 60,
    reference_radius: float | None = None,
    metrics: Sequence[str] | None = None,
    num_workers: int = 1,
    store_per_cell: bool = False,
    custom_shapes: Sequence[str | Path] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> CellStatistics | BatchStatistics:
    """
    Stream a ``batch.jsonl`` file with bounded RAM to compute cell or ensemble stats.
    """
    from .batch import count_jsonl_records

    selected = _normalize_metric_selection(metrics)
    n_total = count_jsonl_records(jsonl_path)
    if n_total == 0:
        raise ValueError(f"JSONL file {jsonl_path} contains no records.")

    if indices is not None:
        selected_indices = sorted(set(int(i) for i in indices))
        for idx in selected_indices:
            if idx < 0 or idx >= n_total:
                raise IndexError(
                    f"Record index {idx} out of bounds for JSONL of length {n_total}."
                )
        if not selected_indices:
            raise ValueError("Selected index subset is empty.")
        selected_set: set[int] | None = set(selected_indices)
        n_target = len(selected_indices)
    else:
        selected_set = None
        n_target = n_total

    # First lightweight scan: compute global minimum domain side for common r_max if needed
    eff_r_max = r_max
    if eff_r_max is None and n_target > 1 and ("ripley" in selected or "rdf" in selected):
        min_side = float("inf")
        line_pos = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for raw in f:
                stripped = raw.strip()
                if not stripped:
                    continue
                if selected_set is None or line_pos in selected_set:
                    rec = json.loads(stripped)
                    c_dict = (
                        rec["cell"]
                        if isinstance(rec, dict)
                        and "cell" in rec
                        and "domain" not in rec
                        else rec
                    )
                    b = c_dict["domain"]["bounds"]
                    lx = float(b["x_max"]) - float(b["x_min"])
                    ly = float(b["y_max"]) - float(b["y_min"])
                    if "z_min" in b and "z_max" in b:
                        lz = float(b["z_max"]) - float(b["z_min"])
                        min_side = min(min_side, lx, ly, lz)
                    else:
                        min_side = min(min_side, lx, ly)
                line_pos += 1
        eff_r_max = 0.5 * min_side

    cs_paths = tuple(str(Path(p).resolve()) for p in (custom_shapes or ()))
    if cs_paths:
        from .registry import ShapeRegistry

        for p_str in cs_paths:
            ShapeRegistry.load_file(p_str)

    def _iter_lines() -> Iterable[tuple[int, str]]:
        pos = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for raw in f:
                stripped = raw.strip()
                if not stripped:
                    continue
                if selected_set is None or pos in selected_set:
                    yield pos, stripped
                pos += 1

    # Single selected record from JSONL -> return CellStatistics directly if only 1 record
    if n_target == 1:
        pos, raw_line = next(iter(_iter_lines()))
        rec = json.loads(raw_line)
        if isinstance(rec, dict) and "cell" in rec and "domain" not in rec:
            cell = Cell.from_dict(rec["cell"])
            idx = int(rec.get("index", pos))
            seed = rec.get("seed")
            status = rec.get("status")
        else:
            cell = Cell.from_dict(rec)
            idx, seed, status = pos, None, None
        cs = compute_cell_statistics(
            cell,
            periodic=periodic,
            r_max=eff_r_max,
            n_bins=n_bins,
            reference_radius=reference_radius,
            include_voronoi_polygons=(cell.dimension == 2),
            metrics=tuple(sorted(selected)),
            index=idx,
            seed=seed,
            status=status,
        )
        if on_progress is not None:
            on_progress(1, 1)
        return cs

    resolved_workers = (os.cpu_count() or 1) if num_workers <= 0 else num_workers
    effective_workers = max(1, min(resolved_workers, n_target))
    sel_tuple = tuple(sorted(selected))

    def _stream_results() -> Iterable[CellStatistics]:
        done_count = 0
        if effective_workers == 1:
            for pos, raw_line in _iter_lines():
                cs = _jsonl_stats_worker_task(
                    raw_line,
                    pos,
                    periodic=periodic,
                    r_max=eff_r_max,
                    n_bins=n_bins,
                    reference_radius=reference_radius,
                    selected_metrics=sel_tuple,
                )
                done_count += 1
                if on_progress is not None:
                    on_progress(done_count, n_target)
                yield cs
        else:
            max_in_flight = effective_workers * 4
            pending: list[Future[CellStatistics]] = []
            with ProcessPoolExecutor(
                max_workers=effective_workers,
                initializer=_init_stats_worker,
                initargs=(cs_paths,),
            ) as executor:
                for pos, raw_line in _iter_lines():
                    fut = executor.submit(
                        _jsonl_stats_worker_task,
                        raw_line,
                        pos,
                        periodic=periodic,
                        r_max=eff_r_max,
                        n_bins=n_bins,
                        reference_radius=reference_radius,
                        selected_metrics=sel_tuple,
                    )
                    pending.append(fut)
                    if len(pending) >= max_in_flight:
                        ready = pending.pop(0)
                        cs = ready.result()
                        done_count += 1
                        if on_progress is not None:
                            on_progress(done_count, n_target)
                        yield cs
                for ready in pending:
                    cs = ready.result()
                    done_count += 1
                    if on_progress is not None:
                        on_progress(done_count, n_target)
                    yield cs

    return _aggregate_cell_statistics(
        _stream_results(),
        selected_metrics=selected,
        store_per_cell=store_per_cell,
        reference_radius_override=reference_radius,
    )


def _load_bundle_entries(
    path: Path,
) -> list[tuple[int, int | None, str | None, Cell]]:
    """Load single or multi-cell JSON/YAML/Pickle bundle files."""
    import pickle
    import yaml

    ext = path.suffix.lower()
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif ext in (".yaml", ".yml"):
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    elif ext in (".pkl", ".pickle"):
        with open(path, "rb") as f:
            data = pickle.load(f)
    else:
        raise ValueError(f"Unsupported cell bundle format: {ext}")

    if isinstance(data, Cell):
        return [(0, None, None, data)]

    if isinstance(data, dict) and "cells" in data and isinstance(data["cells"], list):
        entries: list[tuple[int, int | None, str | None, Cell]] = []
        for pos, rec in enumerate(data["cells"]):
            if isinstance(rec, dict) and "cell" in rec and "domain" not in rec:
                entries.append(
                    (
                        int(rec.get("index", pos)),
                        rec.get("seed"),
                        rec.get("status"),
                        Cell.from_dict(rec["cell"]),
                    )
                )
            else:
                entries.append((pos, None, None, Cell.from_dict(rec)))
        return entries

    if isinstance(data, dict) and "cell" in data and "domain" not in data:
        return [
            (
                int(data.get("index", 0)),
                data.get("seed"),
                data.get("status"),
                Cell.from_dict(data["cell"]),
            )
        ]

    return [(0, None, None, Cell.from_dict(data))]


def compute_statistics_from_paths(
    inputs: Sequence[str | Path],
    *,
    indices: Sequence[int] | None = None,
    custom_shapes: Sequence[str | Path] | None = None,
    periodic: bool | None = None,
    r_max: float | None = None,
    n_bins: int = 60,
    reference_radius: float | None = None,
    metrics: Sequence[str] | None = None,
    num_workers: int = 1,
    store_per_cell: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> CellStatistics | BatchStatistics:
    """
    Compute single-cell or combined multi-RVE statistics from file or directory paths.

    Supports:
    - A ``batch.jsonl`` file (streamed with ``num_workers`` and ``indices`` subset).
    - Single or bundled ``.json``, ``.yaml``, ``.yml``, ``.pkl``, ``.pickle`` files.
    - Multiple explicit cell files passed together.
    - A directory containing ``batch.jsonl`` / ``batch.json`` / ``final_*.json`` etc.
    """
    if not inputs:
        raise ValueError("At least one input file or directory path is required.")

    cs_paths = [str(Path(p).resolve()) for p in (custom_shapes or ())]
    if cs_paths:
        from .registry import ShapeRegistry

        for p_str in cs_paths:
            ShapeRegistry.load_file(p_str)

    resolved_paths = [Path(p).expanduser() for p in inputs]
    if len(resolved_paths) == 1:
        p = resolved_paths[0]
        if p.is_dir():
            for candidate_name in (
                "batch.jsonl",
                "batch.json",
                "batch.yaml",
                "batch.yml",
                "batch.pkl",
            ):
                cand = p / candidate_name
                if cand.is_file():
                    p = cand
                    resolved_paths = [cand]
                    break
            else:
                cell_files: list[Path] = []
                for ext in (".json", ".yaml", ".yml", ".pkl", ".pickle"):
                    cell_files.extend(sorted(p.glob(f"final_*{ext}")))
                if not cell_files:
                    for ext in (".json", ".yaml", ".yml", ".pkl", ".pickle"):
                        cell_files.extend(sorted(p.glob(f"*{ext}")))
                cell_files = [
                    cf for cf in cell_files if cf.name != "config.yaml"
                ]
                if not cell_files:
                    raise FileNotFoundError(
                        f"No Kanam cell or batch files found in directory: {p}"
                    )
                resolved_paths = cell_files
        if len(resolved_paths) == 1 and p.is_file() and p.suffix.lower() == ".jsonl":
            return _compute_jsonl_streaming_stats(
                p,
                indices=indices,
                periodic=periodic,
                r_max=r_max,
                n_bins=n_bins,
                reference_radius=reference_radius,
                metrics=metrics,
                num_workers=num_workers,
                store_per_cell=store_per_cell,
                custom_shapes=cs_paths,
                on_progress=on_progress,
            )

    entries: list[tuple[int, int | None, str | None, Cell]] = []
    for p in resolved_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Input file not found: {p}")
        if p.suffix.lower() == ".jsonl":
            from .batch import iter_batch_jsonl

            for pos, rec in enumerate(iter_batch_jsonl(p)):
                if isinstance(rec, dict) and "cell" in rec and "domain" not in rec:
                    entries.append(
                        (
                            int(rec.get("index", pos)),
                            rec.get("seed"),
                            rec.get("status"),
                            Cell.from_dict(rec["cell"]),
                        )
                    )
                else:
                    entries.append((pos, None, None, Cell.from_dict(rec)))
        else:
            loaded = _load_bundle_entries(p)
            if len(resolved_paths) > 1 and len(loaded) == 1:
                idx, seed, status, cell = loaded[0]
                entries.append((len(entries), seed, status, cell))
            else:
                entries.extend(loaded)

    if not entries:
        raise ValueError("No cells found in provided input(s).")

    if indices is not None:
        selected_entries = []
        for idx in indices:
            if idx < 0 or idx >= len(entries):
                raise IndexError(
                    f"Cell index {idx} out of bounds for {len(entries)} cell(s)."
                )
            selected_entries.append(entries[idx])
        entries = selected_entries

    if not entries:
        raise ValueError("No cells remaining after applying index selection.")

    if len(entries) == 1:
        idx, seed, status, cell = entries[0]
        res = compute_cell_statistics(
            cell,
            periodic=periodic,
            r_max=r_max,
            n_bins=n_bins,
            reference_radius=reference_radius,
            include_voronoi_polygons=(cell.dimension == 2),
            metrics=metrics,
            index=idx,
            seed=seed,
            status=status,
        )
        if on_progress is not None:
            on_progress(1, 1)
        return res

    return compute_batch_statistics(
        [e[3] for e in entries],
        periodic=periodic,
        r_max=r_max,
        n_bins=n_bins,
        reference_radius=reference_radius,
        metrics=metrics,
        num_workers=num_workers,
        store_per_cell=store_per_cell,
        indices=[e[0] for e in entries],
        seeds=[e[1] for e in entries],
        statuses=[e[2] for e in entries],
        custom_shapes=cs_paths,
        on_progress=on_progress,
    )


# ============================================================================
# Matplotlib Statistical Plots (OO / Thread-Safe)
# ============================================================================


def _draw_voronoi_panel(
    ax: Any,
    stats_obj: CellStatistics | BatchStatistics,
    *,
    cell: Cell | None = None,
    show_particles: bool = True,
    show_grid: bool = True,
    show_legend: bool = True,
) -> None:
    """Plot 2D Voronoi tessellation / 3D volume histogram (single) or CV boxplot (batch)."""
    if isinstance(stats_obj, CellStatistics):
        vor = stats_obj.voronoi
        if vor is None or len(vor.measures) == 0:
            ax.text(
                0.5,
                0.5,
                "Voronoi unavailable",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Voronoi Tessellation")
            return

        if stats_obj.dimension == 2 and vor.polygons is not None:
            x0, y0, x1, y1 = stats_obj.domain_bounds
            lx, ly = x1 - x0, y1 - y0
            if cell is not None and show_particles:
                display_cell = (
                    cell.make_periodic()
                    if (stats_obj.periodic and len(cell.periodic_shapes) == 0)
                    else cell
                )
                for s in display_cell.shapes:
                    if isinstance(s, gb.Circle):
                        ax.add_patch(
                            MplCircle(
                                (float(s.position.x), float(s.position.y)),
                                float(s.radius),
                                facecolor="#cbd5e1",
                                edgecolor="#64748b",
                                linewidth=0.5,
                                alpha=0.55,
                                zorder=1,
                            )
                        )
                    else:
                        try:
                            from .plotter import CellPlotter

                            for p in CellPlotter()._to_patches(s):
                                p.set_facecolor("#cbd5e1")
                                p.set_edgecolor("#64748b")
                                p.set_linewidth(0.5)
                                p.set_alpha(0.55)
                                p.set_zorder(1)
                                ax.add_patch(p)
                        except Exception:
                            pass

            for poly in vor.polygons:
                if len(poly) >= 3:
                    ax.add_patch(
                        MplPolygon(
                            poly,
                            closed=True,
                            fill=False,
                            edgecolor="#1e293b",
                            linewidth=0.85,
                            zorder=2,
                        )
                    )
            ax.add_patch(
                MplRectangle(
                    (x0, y0),
                    lx,
                    ly,
                    fill=False,
                    edgecolor="#dc2626",
                    linewidth=1.6,
                    zorder=3,
                )
            )
            if cell is not None and show_particles:
                prim = list(cell.primary_shapes) or list(cell.shapes)
                if prim:
                    cx = [float(s.position.x) for s in prim]
                    cy = [float(s.position.y) for s in prim]
                    ax.scatter(cx, cy, s=10, color="#2563eb", zorder=4)
            pad_x = 0.12 * lx
            pad_y = 0.12 * ly
            ax.set_xlim(x0 - pad_x, x1 + pad_x)
            ax.set_ylim(y0 - pad_y, y1 + pad_y)
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            if show_grid:
                ax.grid(True, alpha=0.2)
            ax.set_title(f"Voronoi Tessellation ($c_{{va}}$ = {vor.cv:.4f})")
        else:
            norm_m = (
                vor.measures / vor.mean if vor.mean > 1e-15 else vor.measures
            )
            label = "Area" if stats_obj.dimension == 2 else "Volume"
            cv_sym = "c_{va}" if stats_obj.dimension == 2 else "c_{vv}"
            ax.hist(
                norm_m,
                bins=min(30, max(8, int(np.sqrt(len(norm_m)) * 2))),
                color="#3b82f6",
                alpha=0.75,
                edgecolor="#1e3a8a",
                density=True,
            )
            ax.axvline(1.0, color="#0f172a", linestyle="--", lw=1.2, label="Mean (1.0)")
            ax.set_xlabel(f"Normalized Voronoi {label}")
            ax.set_ylabel("Density")
            ax.set_title(f"Voronoi {label} (${cv_sym}$ = {vor.cv:.4f})")
            if show_legend:
                ax.legend(framealpha=0.9)
            if show_grid:
                ax.grid(True, alpha=0.25)
        return

    # BatchStatistics
    cv_vals = stats_obj.voronoi_cv_values
    cv_sym = "c_{va}" if stats_obj.dimension == 2 else "c_{vv}"
    if cv_vals is None or len(cv_vals) == 0:
        ax.text(
            0.5,
            0.5,
            "Voronoi CV unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title(f"Voronoi ${cv_sym}$ Distribution")
        return

    bp = ax.boxplot(
        cv_vals,
        orientation="horizontal",
        patch_artist=True,
        widths=0.45,
        boxprops={"facecolor": "#bfdbfe", "edgecolor": "#1d4ed8", "linewidth": 1.3},
        medianprops={"color": "#dc2626", "linewidth": 1.8},
        whiskerprops={"color": "#1e3a8a"},
        capprops={"color": "#1e3a8a"},
    )
    _ = bp
    if show_particles:
        rng = np.random.default_rng(0)
        jitter = 1.0 + rng.uniform(-0.12, 0.12, size=len(cv_vals))
        ax.scatter(
            cv_vals,
            jitter,
            s=18,
            alpha=0.65,
            color="#1d4ed8",
            zorder=3,
            label=f"RVEs (n={len(cv_vals)})",
        )
    ax.set_yticks([])
    ax.set_xlabel(f"Voronoi Coefficient of Variation (${cv_sym}$)")
    ax.set_title(
        f"Voronoi ${cv_sym}$ across {stats_obj.num_cells} RVEs "
        f"(mean={stats_obj.voronoi_cv_mean:.4f} ± {stats_obj.voronoi_cv_std:.4f})"
    )
    if show_grid:
        ax.grid(True, axis="x", alpha=0.25)
    if show_legend and show_particles:
        ax.legend(loc="upper right", framealpha=0.9)


def _draw_nnd_panel(
    ax: Any,
    stats_obj: CellStatistics | BatchStatistics,
    *,
    show_nnd2: bool = True,
    show_grid: bool = True,
    show_legend: bool = True,
) -> None:
    """Plot NND1 and NND2 KDE PDF curves vs normalized radius r/R."""
    if isinstance(stats_obj, CellStatistics):
        nnd = stats_obj.nnd
        grid = nnd.kde_r_norm if nnd is not None else None
        pdf1 = nnd.kde_nnd1_pdf if nnd is not None else None
        pdf2 = nnd.kde_nnd2_pdf if nnd is not None else None
        m1 = nnd.nnd1_norm_mean if nnd is not None else float("nan")
        m2 = nnd.nnd2_norm_mean if nnd is not None else float("nan")
    else:
        grid = stats_obj.kde_r_norm
        pdf1 = stats_obj.kde_nnd1_pdf
        pdf2 = stats_obj.kde_nnd2_pdf
        m1 = (
            stats_obj.nnd1_norm_mean
            if stats_obj.nnd1_norm_mean is not None
            else float("nan")
        )
        m2 = (
            stats_obj.nnd2_norm_mean
            if stats_obj.nnd2_norm_mean is not None
            else float("nan")
        )

    if grid is None or len(grid) == 0 or pdf1 is None or len(pdf1) == 0:
        ax.text(
            0.5,
            0.5,
            "Insufficient inclusions for NND",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Nearest Neighbour Distance PDF")
        return

    ax.plot(grid, pdf1, color="#2563eb", lw=1.8, label=f"NND1 (mean={m1:.3f})")
    ax.fill_between(grid, 0.0, pdf1, color="#2563eb", alpha=0.12)
    if show_nnd2 and pdf2 is not None and len(pdf2) == len(grid):
        ax.plot(
            grid,
            pdf2,
            color="#ea580c",
            lw=1.8,
            linestyle="--",
            label=f"NND2 (mean={m2:.3f})",
        )
        ax.fill_between(grid, 0.0, pdf2, color="#ea580c", alpha=0.10)
    ax.set_xlabel("r / R")
    ax.set_ylabel("PDF")
    ax.set_title("Nearest Neighbour Distance Distribution")
    if show_grid:
        ax.grid(True, alpha=0.25)
    if show_legend:
        ax.legend(framealpha=0.9)


def _draw_orientation_panel(
    ax_theta: Any,
    stats_obj: CellStatistics | BatchStatistics,
    *,
    ax_phi: Any | None = None,
    show_csr: bool = True,
    show_grid: bool = True,
    show_legend: bool = True,
) -> None:
    """Plot nearest-neighbour orientation CDF(s) compared against CSR."""
    if isinstance(stats_obj, CellStatistics):
        ori = stats_obj.orientation
        if ori is None or len(ori.theta_deg) == 0:
            ax_theta.text(
                0.5,
                0.5,
                "Insufficient inclusions for orientation",
                ha="center",
                va="center",
                transform=ax_theta.transAxes,
            )
            ax_theta.set_title("NN Orientation CDF")
            return

        ax_theta.plot(
            ori.theta_grid_deg,
            ori.theta_cdf,
            color="#0284c7",
            lw=1.8,
            label=f"Observed (KS p={ori.theta_ks_pvalue:.3f})",
        )
        if show_csr:
            ax_theta.plot(
                ori.theta_grid_deg,
                ori.theta_csr_cdf,
                color="#0f172a",
                lw=1.3,
                linestyle="--",
                label="CSR",
            )
        ax_theta.set_xlim(0.0, 360.0)
        ax_theta.set_xticks([0, 60, 120, 180, 240, 300, 360])
        ax_theta.set_ylim(0.0, 1.02)
        ax_theta.set_xlabel(r"$\theta$ (degrees)")
        ax_theta.set_ylabel("CDF")
        ax_theta.set_title(r"NN Azimuthal Orientation ($\theta$)")
        if show_grid:
            ax_theta.grid(True, alpha=0.25)
        if show_legend:
            ax_theta.legend(loc="upper left", framealpha=0.9)

        if ax_phi is not None and ori.phi_grid_deg is not None and ori.phi_cdf is not None:
            ax_phi.plot(
                ori.phi_grid_deg,
                ori.phi_cdf,
                color="#7c3aed",
                lw=1.8,
                label=f"Observed (KS p={ori.phi_ks_pvalue:.3f})",
            )
            if show_csr:
                ax_phi.plot(
                    ori.phi_grid_deg,
                    ori.phi_csr_cdf,
                    color="#0f172a",
                    lw=1.3,
                    linestyle="--",
                    label="CSR",
                )
            ax_phi.set_xlim(0.0, 180.0)
            ax_phi.set_xticks([0, 30, 60, 90, 120, 150, 180])
            ax_phi.set_ylim(0.0, 1.02)
            ax_phi.set_xlabel(r"$\phi$ (degrees)")
            ax_phi.set_ylabel("CDF")
            ax_phi.set_title(r"NN Polar Orientation ($\phi$)")
            if show_grid:
                ax_phi.grid(True, alpha=0.25)
            if show_legend:
                ax_phi.legend(loc="upper left", framealpha=0.9)
        return

    # BatchStatistics
    if stats_obj.theta_grid_deg is None or stats_obj.theta_cdf_pooled is None:
        ax_theta.text(
            0.5,
            0.5,
            "Orientation CDF unavailable",
            ha="center",
            va="center",
            transform=ax_theta.transAxes,
        )
        ax_theta.set_title("NN Orientation CDF")
        return

    t_grid = stats_obj.theta_grid_deg
    if stats_obj.theta_cdf_rve_mean is not None and stats_obj.theta_cdf_rve_std is not None:
        lo = np.clip(stats_obj.theta_cdf_rve_mean - stats_obj.theta_cdf_rve_std, 0.0, 1.0)
        hi = np.clip(stats_obj.theta_cdf_rve_mean + stats_obj.theta_cdf_rve_std, 0.0, 1.0)
        ax_theta.fill_between(
            t_grid, lo, hi, color="#0284c7", alpha=0.16, label="RVE ±1σ"
        )
    ks_p = stats_obj.theta_ks_pvalue if stats_obj.theta_ks_pvalue is not None else float("nan")
    ax_theta.plot(
        t_grid,
        stats_obj.theta_cdf_pooled,
        color="#0284c7",
        lw=1.8,
        label=f"Pooled (KS p={ks_p:.3f})",
    )
    if show_csr:
        ax_theta.plot(
            t_grid,
            stats_obj.theta_csr_cdf,
            color="#0f172a",
            lw=1.3,
            linestyle="--",
            label="CSR",
        )
    ax_theta.set_xlim(0.0, 360.0)
    ax_theta.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax_theta.set_ylim(0.0, 1.02)
    ax_theta.set_xlabel(r"$\theta$ (degrees)")
    ax_theta.set_ylabel("CDF")
    ax_theta.set_title(r"NN Azimuthal Orientation ($\theta$)")
    if show_grid:
        ax_theta.grid(True, alpha=0.25)
    if show_legend:
        ax_theta.legend(loc="upper left", framealpha=0.9)

    if (
        ax_phi is not None
        and stats_obj.phi_grid_deg is not None
        and stats_obj.phi_cdf_pooled is not None
    ):
        p_grid = stats_obj.phi_grid_deg
        if stats_obj.phi_cdf_rve_mean is not None and stats_obj.phi_cdf_rve_std is not None:
            lo_p = np.clip(stats_obj.phi_cdf_rve_mean - stats_obj.phi_cdf_rve_std, 0.0, 1.0)
            hi_p = np.clip(stats_obj.phi_cdf_rve_mean + stats_obj.phi_cdf_rve_std, 0.0, 1.0)
            ax_phi.fill_between(
                p_grid, lo_p, hi_p, color="#7c3aed", alpha=0.16, label="RVE ±1σ"
            )
        p_ks = stats_obj.phi_ks_pvalue if stats_obj.phi_ks_pvalue is not None else float("nan")
        ax_phi.plot(
            p_grid,
            stats_obj.phi_cdf_pooled,
            color="#7c3aed",
            lw=1.8,
            label=f"Pooled (KS p={p_ks:.3f})",
        )
        if show_csr:
            ax_phi.plot(
                p_grid,
                stats_obj.phi_csr_cdf,
                color="#0f172a",
                lw=1.3,
                linestyle="--",
                label="CSR",
            )
        ax_phi.set_xlim(0.0, 180.0)
        ax_phi.set_xticks([0, 30, 60, 90, 120, 150, 180])
        ax_phi.set_ylim(0.0, 1.02)
        ax_phi.set_xlabel(r"$\phi$ (degrees)")
        ax_phi.set_ylabel("CDF")
        ax_phi.set_title(r"NN Polar Orientation ($\phi$)")
        if show_grid:
            ax_phi.grid(True, alpha=0.25)
        if show_legend:
            ax_phi.legend(loc="upper left", framealpha=0.9)


def _draw_ripley_panel(
    ax: Any,
    stats_obj: CellStatistics | BatchStatistics,
    *,
    show_csr: bool = True,
    show_grid: bool = True,
    show_legend: bool = True,
) -> None:
    """Plot Residual Ripley's K function L(r)/R vs r/R."""
    if isinstance(stats_obj, CellStatistics):
        rad = stats_obj.radial
        if rad is None or len(rad.r_norm) == 0:
            ax.text(
                0.5,
                0.5,
                "Ripley L(r) unavailable",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Residual Ripley's K Function L(r)/R")
            return
        if show_csr:
            ax.axhline(0.0, color="#0f172a", linestyle="--", lw=1.2, label="CSR (L=0)")
        ax.plot(rad.r_norm, rad.l_r_norm, color="#dc2626", lw=1.7, label="Observed L(r)/R")
        ax.set_xlabel("r / R")
        ax.set_ylabel("L(r) / R")
        ax.set_title("Residual Ripley's K Function")
        if show_grid:
            ax.grid(True, alpha=0.25)
        if show_legend:
            ax.legend(loc="upper right", framealpha=0.9)
        return

    if stats_obj.r_norm is None or stats_obj.l_r_norm_mean is None:
        ax.text(
            0.5,
            0.5,
            "Ripley L(r) unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Residual Ripley's K Function L(r)/R")
        return

    r_n = stats_obj.r_norm
    l_m = stats_obj.l_r_norm_mean
    l_s = (
        stats_obj.l_r_norm_std
        if stats_obj.l_r_norm_std is not None
        else np.zeros_like(l_m)
    )
    if show_csr:
        ax.axhline(0.0, color="#0f172a", linestyle="--", lw=1.2, label="CSR (L=0)")
    ax.fill_between(r_n, l_m - l_s, l_m + l_s, color="#dc2626", alpha=0.18, label="±1σ")
    ax.plot(r_n, l_m, color="#dc2626", lw=1.8, label="Mean L(r)/R")
    ax.set_xlabel("r / R")
    ax.set_ylabel("L(r) / R")
    ax.set_title(f"Residual Ripley's K Function ({stats_obj.num_cells} RVEs)")
    if show_grid:
        ax.grid(True, alpha=0.25)
    if show_legend:
        ax.legend(loc="upper right", framealpha=0.9)


def _draw_rdf_panel(
    ax: Any,
    stats_obj: CellStatistics | BatchStatistics,
    *,
    show_csr: bool = True,
    show_grid: bool = True,
    show_legend: bool = True,
) -> None:
    """Plot Radial Distribution Function G(r) vs r/R."""
    if isinstance(stats_obj, CellStatistics):
        rad = stats_obj.radial
        if rad is None or len(rad.r_mid_norm) == 0:
            ax.text(
                0.5,
                0.5,
                "RDF G(r) unavailable",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Radial Distribution Function G(r)")
            return
        if show_csr:
            ax.axhline(1.0, color="#0f172a", linestyle="--", lw=1.2, label="CSR (G=1)")
        ax.plot(rad.r_mid_norm, rad.g_r, color="#059669", lw=1.7, label="Observed G(r)")
        ax.set_xlabel("r / R")
        ax.set_ylabel("G(r)")
        ax.set_title("Radial Distribution Function")
        if show_grid:
            ax.grid(True, alpha=0.25)
        if show_legend:
            ax.legend(loc="upper right", framealpha=0.9)
        return

    if stats_obj.r_mid_norm is None or stats_obj.g_r_mean is None:
        ax.text(
            0.5,
            0.5,
            "RDF G(r) unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Radial Distribution Function G(r)")
        return

    r_mn = stats_obj.r_mid_norm
    g_m = stats_obj.g_r_mean
    g_s = stats_obj.g_r_std if stats_obj.g_r_std is not None else np.zeros_like(g_m)
    if show_csr:
        ax.axhline(1.0, color="#0f172a", linestyle="--", lw=1.2, label="CSR (G=1)")
    ax.fill_between(
        r_mn,
        np.maximum(0.0, g_m - g_s),
        g_m + g_s,
        color="#059669",
        alpha=0.18,
        label="±1σ",
    )
    ax.plot(r_mn, g_m, color="#059669", lw=1.8, label="Mean G(r)")
    ax.set_xlabel("r / R")
    ax.set_ylabel("G(r)")
    ax.set_title(f"Radial Distribution Function ({stats_obj.num_cells} RVEs)")
    if show_grid:
        ax.grid(True, alpha=0.25)
    if show_legend:
        ax.legend(loc="upper right", framealpha=0.9)


STAT_PLOT_KEYS: tuple[str, ...] = (
    "voronoi",
    "nnd",
    "orientation",
    "ripley",
    "rdf",
)


def _figure_to_bytes(fig: Figure, *, fmt: str = "png", dpi: int = 130) -> bytes:
    """Render an OO Matplotlib Figure to bytes in the requested format."""
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def render_single_stat_plot(
    stats_obj: CellStatistics | BatchStatistics,
    plot_key: str,
    *,
    cell: Cell | None = None,
    fmt: str = "png",
    dpi: int = 130,
    show_grid: bool = True,
    show_legend: bool = True,
    show_particles: bool = True,
    show_nnd2: bool = True,
    show_csr: bool = True,
) -> bytes:
    """
    Render a single statistical validation figure in ``png``, ``pdf``, or ``svg``.
    """
    key = str(plot_key).strip().lower()
    if key not in STAT_PLOT_KEYS:
        raise ValueError(
            f"Unknown statistical plot key '{plot_key}'. Expected one of {STAT_PLOT_KEYS}."
        )
    fmt_l = str(fmt).lower().lstrip(".")
    if fmt_l not in ("png", "pdf", "svg"):
        raise ValueError(
            f"Unsupported plot format '{fmt}'. Expected 'png', 'pdf', or 'svg'."
        )

    is_3d = stats_obj.dimension == 3
    if key == "voronoi":
        figsize = (5.4, 4.4)
    elif key == "orientation" and is_3d:
        figsize = (9.0, 4.1)
    else:
        figsize = (5.4, 4.2)

    fig = Figure(figsize=figsize, dpi=dpi, facecolor="#ffffff")
    FigureCanvasAgg(fig)
    if key == "voronoi":
        ax = fig.add_subplot(1, 1, 1)
        _draw_voronoi_panel(
            ax,
            stats_obj,
            cell=cell,
            show_particles=show_particles,
            show_grid=show_grid,
            show_legend=show_legend,
        )
    elif key == "nnd":
        ax = fig.add_subplot(1, 1, 1)
        _draw_nnd_panel(
            ax,
            stats_obj,
            show_nnd2=show_nnd2,
            show_grid=show_grid,
            show_legend=show_legend,
        )
    elif key == "orientation":
        if is_3d:
            ax_th = fig.add_subplot(1, 2, 1)
            ax_ph = fig.add_subplot(1, 2, 2)
            _draw_orientation_panel(
                ax_th,
                stats_obj,
                ax_phi=ax_ph,
                show_csr=show_csr,
                show_grid=show_grid,
                show_legend=show_legend,
            )
        else:
            ax_th = fig.add_subplot(1, 1, 1)
            _draw_orientation_panel(
                ax_th,
                stats_obj,
                show_csr=show_csr,
                show_grid=show_grid,
                show_legend=show_legend,
            )
    elif key == "ripley":
        ax = fig.add_subplot(1, 1, 1)
        _draw_ripley_panel(
            ax,
            stats_obj,
            show_csr=show_csr,
            show_grid=show_grid,
            show_legend=show_legend,
        )
    else:  # rdf
        ax = fig.add_subplot(1, 1, 1)
        _draw_rdf_panel(
            ax,
            stats_obj,
            show_csr=show_csr,
            show_grid=show_grid,
            show_legend=show_legend,
        )

    fig.tight_layout()
    return _figure_to_bytes(fig, fmt=fmt_l, dpi=dpi)


def render_individual_stat_plots(
    stats_obj: CellStatistics | BatchStatistics,
    *,
    cell: Cell | None = None,
    dpi: int = 130,
    plot_options: dict[str, dict[str, Any]] | None = None,
) -> dict[str, bytes]:
    """
    Render individual PNG chart bytes for each statistical validation panel.

    Returns a dictionary with keys ``'voronoi'``, ``'nnd'``, ``'orientation'``,
    ``'ripley'``, and ``'rdf'``.
    """
    opts_map = plot_options or {}
    plots: dict[str, bytes] = {}
    for key in STAT_PLOT_KEYS:
        opts = opts_map.get(key) or {}
        plots[key] = render_single_stat_plot(
            stats_obj,
            key,
            cell=cell,
            fmt="png",
            dpi=int(opts.get("dpi", dpi)),
            show_grid=bool(opts.get("show_grid", True)),
            show_legend=bool(opts.get("show_legend", True)),
            show_particles=bool(opts.get("show_particles", True)),
            show_nnd2=bool(opts.get("show_nnd2", True)),
            show_csr=bool(opts.get("show_csr", True)),
        )
    return plots


def _build_summary_figure(
    stats_obj: CellStatistics | BatchStatistics,
    *,
    cell: Cell | None = None,
    dpi: int = 150,
) -> Figure:
    """Build a combined multi-panel statistical validation Matplotlib Figure."""
    is_3d = stats_obj.dimension == 3
    fig = Figure(
        figsize=(15.5, 9.2) if is_3d else (15.0, 9.2),
        dpi=dpi,
        facecolor="#ffffff",
    )
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.28)

    ax_vor = fig.add_subplot(gs[0, 0])
    ax_nnd = fig.add_subplot(gs[0, 1])
    ax_th = fig.add_subplot(gs[0, 2])
    ax_rip = fig.add_subplot(gs[1, 0])
    ax_rdf = fig.add_subplot(gs[1, 1])
    ax_extra = fig.add_subplot(gs[1, 2])

    _draw_voronoi_panel(ax_vor, stats_obj, cell=cell)
    _draw_nnd_panel(ax_nnd, stats_obj)
    if is_3d:
        _draw_orientation_panel(ax_th, stats_obj, ax_phi=ax_extra)
    else:
        _draw_orientation_panel(ax_th, stats_obj)
        ax_extra.axis("off")
        s = stats_obj.summary_dict()
        if isinstance(stats_obj, CellStatistics):
            lines = [
                f"Dimension: {s['dimension']}D ({'Periodic' if s['periodic'] else 'Non-periodic'})",
                f"Inclusions (primary / total): {s['num_primary']} / {s['num_total']}",
                f"Realized VF: {s['realized_vf']:.4f}",
                f"Reference radius R: {s['reference_radius']:.4f}",
                f"Min surface gap: {s['min_surface_gap']:.4f}"
                if s["min_surface_gap"] is not None
                else "Min surface gap: N/A",
                f"Voronoi c_va: {s['voronoi_cv']:.4f}"
                if s["voronoi_cv"] is not None
                else "Voronoi c_va: N/A",
                f"NND1 / R: {s['nnd1_norm_mean']:.4f} ± {s['nnd1_norm_std']:.4f}"
                if s["nnd1_norm_mean"] is not None
                else "NND1 / R: N/A",
                f"NND2 / R: {s['nnd2_norm_mean']:.4f} ± {s['nnd2_norm_std']:.4f}"
                if s["nnd2_norm_mean"] is not None
                else "NND2 / R: N/A",
                f"Orientation KS p-value: {s['theta_ks_pvalue']:.4f}"
                if s["theta_ks_pvalue"] is not None
                else "Orientation KS p-value: N/A",
                f"Tail G(r): {s['g_tail_mean']:.4f}"
                if s["g_tail_mean"] is not None
                else "Tail G(r): N/A",
            ]
        else:
            lines = [
                f"Ensemble: {s['num_cells']} RVEs ({s['dimension']}D, "
                f"{'Periodic' if s['periodic'] else 'Non-periodic'})",
                f"Realized VF: {s['realized_vf_mean']:.4f} ± {s['realized_vf_std']:.4f}",
                f"Primary / cell: {s['num_primary_mean']:.1f} ± {s['num_primary_std']:.1f}",
                f"Reference R: {s['reference_radius_mean']:.4f}",
                f"Voronoi c_va: {s['voronoi_cv_mean']:.4f} ± {s['voronoi_cv_std']:.4f}"
                if s["voronoi_cv_mean"] is not None
                else "Voronoi c_va: N/A",
                f"Pooled NND1 / R: {s['nnd1_norm_mean']:.4f} ± {s['nnd1_norm_std']:.4f}"
                if s["nnd1_norm_mean"] is not None
                else "Pooled NND1 / R: N/A",
                f"Pooled NND2 / R: {s['nnd2_norm_mean']:.4f} ± {s['nnd2_norm_std']:.4f}"
                if s["nnd2_norm_mean"] is not None
                else "Pooled NND2 / R: N/A",
                f"Orientation KS p-value: {s['theta_ks_pvalue']:.4f}"
                if s["theta_ks_pvalue"] is not None
                else "Orientation KS p-value: N/A",
                f"Tail L(r)/R: {s['l_tail_mean_norm']:.4f}"
                if s["l_tail_mean_norm"] is not None
                else "Tail L(r)/R: N/A",
                f"Tail G(r): {s['g_tail_mean']:.4f}"
                if s["g_tail_mean"] is not None
                else "Tail G(r): N/A",
            ]
        ax_extra.text(
            0.05,
            0.92,
            "Summary Metrics\n" + "-" * 28 + "\n" + "\n".join(lines),
            va="top",
            ha="left",
            fontsize=10,
            family="monospace",
            transform=ax_extra.transAxes,
            bbox={
                "boxstyle": "round,pad=0.6",
                "facecolor": "#f8fafc",
                "edgecolor": "#cbd5e1",
            },
        )

    _draw_ripley_panel(ax_rip, stats_obj)
    _draw_rdf_panel(ax_rdf, stats_obj)

    if isinstance(stats_obj, CellStatistics):
        title = (
            f"Kanam Statistical Validation — Single {stats_obj.dimension}D RVE"
            + (f" (Cell {stats_obj.index})" if stats_obj.index is not None else "")
        )
    else:
        title = (
            f"Kanam Statistical Validation — Combined {stats_obj.num_cells} "
            f"{stats_obj.dimension}D RVEs"
        )
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    return fig


def plot_cell_statistics(
    stats_obj: CellStatistics,
    f_path: str | Path | None = None,
    *,
    cell: Cell | None = None,
    fmt: str = "png",
    dpi: int = 150,
) -> bytes | Path:
    """
    Render or save the combined multi-panel statistical validation figure for one cell.
    """
    fig = _build_summary_figure(stats_obj, cell=cell, dpi=dpi)
    if f_path is not None:
        dest = Path(f_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=dpi, bbox_inches="tight")
        return dest
    return _figure_to_bytes(fig, fmt=fmt, dpi=dpi)


def plot_batch_statistics(
    batch_stats: BatchStatistics,
    f_path: str | Path | None = None,
    *,
    fmt: str = "png",
    dpi: int = 150,
) -> bytes | Path:
    """
    Render or save the combined multi-panel statistical validation figure for multiple RVEs.
    """
    fig = _build_summary_figure(batch_stats, cell=None, dpi=dpi)
    if f_path is not None:
        dest = Path(f_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=dpi, bbox_inches="tight")
        return dest
    return _figure_to_bytes(fig, fmt=fmt, dpi=dpi)


# ============================================================================
# Serialization, CSV Export & Reporting
# ============================================================================


def statistics_to_csv_bytes(
    stats_obj: CellStatistics | BatchStatistics,
) -> bytes:
    """Serialize scalar summary (or per-cell rows for a batch) to UTF-8 CSV bytes."""
    buf = io.StringIO()
    if isinstance(stats_obj, CellStatistics):
        row = stats_obj.summary_dict()
        writer = csv.DictWriter(buf, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    else:
        rows = list(stats_obj.per_cell_summaries)
        if not rows:
            rows = [stats_obj.summary_dict()]
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def save_statistics_report(
    stats_obj: CellStatistics | BatchStatistics,
    output_dir: str | Path,
    *,
    cell: Cell | None = None,
    plot_format: str | None = "png",
    dpi: int = 150,
    include_per_cell_json: bool = True,
) -> list[Path]:
    """
    Write statistical JSON, CSV, and optional summary plot into ``output_dir``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    json_path = out_dir / "stats.json"
    if isinstance(stats_obj, CellStatistics):
        payload = stats_obj.to_dict(include_arrays=True)
    else:
        payload = stats_obj.to_dict(
            include_arrays=True, include_per_cell=include_per_cell_json
        )
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    written.append(json_path)

    csv_name = (
        "cell_metrics.csv"
        if isinstance(stats_obj, CellStatistics)
        else "per_cell_metrics.csv"
    )
    csv_path = out_dir / csv_name
    csv_path.write_bytes(statistics_to_csv_bytes(stats_obj))
    written.append(csv_path)

    if isinstance(stats_obj, BatchStatistics):
        summary_csv = out_dir / "combined_summary.csv"
        s_row = stats_obj.summary_dict()
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(s_row.keys()))
        writer.writeheader()
        writer.writerow(s_row)
        summary_csv.write_bytes(buf.getvalue().encode("utf-8"))
        written.append(summary_csv)

    if plot_format and plot_format.lower() != "none":
        ext = plot_format.lower().lstrip(".")
        plot_path = out_dir / f"stats_summary.{ext}"
        if isinstance(stats_obj, CellStatistics):
            plot_cell_statistics(stats_obj, plot_path, cell=cell, dpi=dpi)
        else:
            plot_batch_statistics(stats_obj, plot_path, dpi=dpi)
        written.append(plot_path)

    return written


def format_statistics_table(
    stats_obj: CellStatistics | BatchStatistics,
) -> str:
    """Format a concise human-readable terminal report for CLI output."""
    def _fmt(v: float | None, spec: str = ".4f") -> str:
        if v is None or not np.isfinite(v):
            return "N/A"
        return format(v, spec)

    lines: list[str] = []
    if isinstance(stats_obj, CellStatistics):
        cv_name = "c_va" if stats_obj.dimension == 2 else "c_vv"
        lines.append(
            f"Kanam Cell Statistics ({stats_obj.dimension}D, "
            f"{'Periodic' if stats_obj.periodic else 'Non-periodic'})"
        )
        lines.append("=" * 64)
        lines.append(
            f"Inclusions (primary/total) : {stats_obj.num_primary} / {stats_obj.num_total}"
        )
        lines.append(f"Realized VF                : {_fmt(stats_obj.realized_vf)}")
        lines.append(
            f"Reference radius R         : {_fmt(stats_obj.reference_radius)} "
            f"(std={_fmt(stats_obj.equiv_radius_std)})"
        )
        if stats_obj.shape_factor_mean is not None:
            lines.append(
                f"Shape factor beta          : {_fmt(stats_obj.shape_factor_mean)} "
                f"(std={_fmt(stats_obj.shape_factor_std)})"
            )
        lines.append(
            f"Min surface gap / overlaps : {_fmt(stats_obj.min_surface_gap)} / {stats_obj.overlap_pair_count}"
        )
        if stats_obj.voronoi is not None:
            lines.append(
                f"Voronoi {cv_name:<19}: {_fmt(stats_obj.voronoi.cv)} "
                f"(mean={_fmt(stats_obj.voronoi.mean)}, std={_fmt(stats_obj.voronoi.std)})"
            )
        if stats_obj.nnd is not None:
            lines.append(
                f"NND1 / R                   : {_fmt(stats_obj.nnd.nnd1_norm_mean)} ± {_fmt(stats_obj.nnd.nnd1_norm_std)}"
            )
            lines.append(
                f"NND2 / R                   : {_fmt(stats_obj.nnd.nnd2_norm_mean)} ± {_fmt(stats_obj.nnd.nnd2_norm_std)}"
            )
        if stats_obj.orientation is not None:
            lines.append(
                f"NN Orientation theta KS    : D={_fmt(stats_obj.orientation.theta_ks_stat)} "
                f"(p={_fmt(stats_obj.orientation.theta_ks_pvalue)})"
            )
            if stats_obj.orientation.phi_ks_stat is not None:
                lines.append(
                    f"NN Orientation phi KS      : D={_fmt(stats_obj.orientation.phi_ks_stat)} "
                    f"(p={_fmt(stats_obj.orientation.phi_ks_pvalue)})"
                )
        if stats_obj.radial is not None:
            lines.append(
                f"Ripley L(r)/R tail mean    : {_fmt(stats_obj.radial.l_tail_mean_norm)}"
            )
            lines.append(
                f"RDF G(r) peak / tail mean  : {_fmt(stats_obj.radial.g_peak)} @ r/R={_fmt(stats_obj.radial.g_peak_r_norm, '.3f')} "
                f"/ {_fmt(stats_obj.radial.g_tail_mean)}"
            )
    else:
        cv_name = "c_va" if stats_obj.dimension == 2 else "c_vv"
        lines.append(
            f"Kanam Combined RVE Statistics ({stats_obj.num_cells} RVEs, {stats_obj.dimension}D, "
            f"{'Periodic' if stats_obj.periodic else 'Non-periodic'})"
        )
        lines.append("=" * 68)
        lines.append(
            f"Primary inclusions / RVE   : {_fmt(stats_obj.num_primary_mean, '.2f')} ± {_fmt(stats_obj.num_primary_std, '.2f')} "
            f"[{stats_obj.num_primary_min}, {stats_obj.num_primary_max}]"
        )
        lines.append(
            f"Realized VF                : {_fmt(stats_obj.realized_vf_mean)} ± {_fmt(stats_obj.realized_vf_std)} "
            f"[{_fmt(stats_obj.realized_vf_min)}, {_fmt(stats_obj.realized_vf_max)}]"
        )
        lines.append(
            f"Reference radius R         : {_fmt(stats_obj.reference_radius_mean)} ± {_fmt(stats_obj.reference_radius_std)}"
        )
        if stats_obj.shape_factor_mean is not None:
            lines.append(
                f"Shape factor beta          : {_fmt(stats_obj.shape_factor_mean)} ± {_fmt(stats_obj.shape_factor_std)}"
            )
        lines.append(
            f"Min gap / overlap cells    : {_fmt(stats_obj.min_surface_gap_min)} / {stats_obj.cells_with_overlaps}"
        )
        if stats_obj.voronoi_cv_mean is not None:
            lines.append(
                f"Voronoi {cv_name} (per-RVE)   : {_fmt(stats_obj.voronoi_cv_mean)} ± {_fmt(stats_obj.voronoi_cv_std)} "
                f"(median={_fmt(stats_obj.voronoi_cv_median)}, pooled={_fmt(stats_obj.voronoi_pooled_cv)})"
            )
        if stats_obj.nnd1_norm_mean is not None:
            lines.append(
                f"Pooled NND1 / R            : {_fmt(stats_obj.nnd1_norm_mean)} ± {_fmt(stats_obj.nnd1_norm_std)}"
            )
            lines.append(
                f"Pooled NND2 / R            : {_fmt(stats_obj.nnd2_norm_mean)} ± {_fmt(stats_obj.nnd2_norm_std)}"
            )
        if stats_obj.theta_ks_stat is not None:
            lines.append(
                f"NN Orientation theta KS    : D={_fmt(stats_obj.theta_ks_stat)} "
                f"(p={_fmt(stats_obj.theta_ks_pvalue)})"
            )
            if stats_obj.phi_ks_stat is not None:
                lines.append(
                    f"NN Orientation phi KS      : D={_fmt(stats_obj.phi_ks_stat)} "
                    f"(p={_fmt(stats_obj.phi_ks_pvalue)})"
                )
        if stats_obj.l_tail_mean_norm is not None:
            lines.append(
                f"Ripley L(r)/R tail mean    : {_fmt(stats_obj.l_tail_mean_norm)}"
            )
            lines.append(
                f"RDF G(r) peak / tail mean  : {_fmt(stats_obj.g_peak)} @ r/R={_fmt(stats_obj.g_peak_r_norm, '.3f')} "
                f"/ {_fmt(stats_obj.g_tail_mean)}"
            )
    return "\n".join(lines)
