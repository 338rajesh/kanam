"""
Trame Vuetify 3 Web Application for Kanam.
=================================================

Provides the interactive browser-based UI with three coordinated views:

1. **Home**: Concise feature guide (Generation, Visualisation, Export),
   registered 2D & 3D shape inventory, documentation links, and one-click presets.
2. **Generate Studio**: YAML configuration editor (with upload/download and live
   validation), custom shape Python source support, fast initial previews,
   asynchronous 2D/3D NM-SPG optimization with live progress & cancellation,
   multi-cell inspection, interactive 3D PyVista rendering (including 2D-to-3D
   extrusion), and single/batch exports (including VTK/VTU/STL meshes).
3. **Cell Inspector**: Standalone loader/visualizer/exporter for previously
   saved cell artifacts (``.json``, ``.yaml``, ``.pkl``, ``.npz``) with 2D→3D
   extrusion and mesh re-export.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import os
import socket
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from trame.app import TrameApp, get_server
from trame.app.file_upload import ClientFile
from trame.decorators import change, trigger
from trame.ui.vuetify3 import SinglePageLayout
from trame.widgets import client, html
from trame.widgets import vuetify3 as v3

from ..cell import Cell
from ..main import CellGenerationRecord
from ..registry import ShapeRegistry
from ..stats import STAT_PLOT_KEYS, save_statistics_report
from .backend import (
    build_export_cli_command,
    bytes_to_data_url,
    compute_cell_metrics,
    compute_ui_batch_statistics,
    compute_ui_cell_statistics,
    compute_ui_statistics_from_path,
    export_batch_zip_bytes,
    export_cell_bytes,
    export_statistics_bytes,
    inspect_export_source,
    list_dir_entries,
    load_cells_from_bytes,
    load_cells_from_path,
    populate_3d_plotter,
    preview_initial_cells,
    render_cell_png_bytes,
    render_convergence_png_bytes,
    render_ui_single_stat_plot,
    run_generation_in_memory,
    validate_yaml_text,
)
from .config_form import (
    COLOR_MODE_OPTIONS,
    DISTRIBUTION_OPTIONS,
    DOF_MODE_OPTIONS,
    DOMAIN_SHAPE_OPTIONS,
    EXPORT_FORMAT_OPTIONS,
    INIT_METHOD_OPTIONS,
    LOG_LEVEL_OPTIONS,
    PARAM_TYPE_OPTIONS,
    build_shape_select_options,
    discover_shape_param_specs,
    form_to_yaml_text,
    is_3d_domain_shape,
    make_param_entry,
    yaml_text_to_form,
)
from .config_panel import build_studio_config_panel
from .presets import DOCS_URL, PRESETS, REPO_URL
from .viewport import (
    build_2d_viewport,
    build_3d_viewport,
)


def _create_pyvista_plotter() -> Any | None:
    """Create an off-screen PyVista plotter if PyVista is installed."""
    try:
        import pyvista as pv

        pv.OFF_SCREEN = True
        pl = pv.Plotter(off_screen=True)
        pl.show_axes()
        return pl
    except ModuleNotFoundError:
        return None


def _unwrap_client_file(value: Any) -> ClientFile | None:
    """Safely convert a VFileInput v_model value into a ClientFile."""
    if value is None:
        return None
    item = value[0] if isinstance(value, (list, tuple)) and value else value
    if not isinstance(item, dict):
        return None
    cf = ClientFile(item)
    return None if cf.is_empty else cf


def _default_stat_fig_options() -> dict[str, dict[str, Any]]:
    """Return default rendering options for each statistical figure card."""
    return {
        k: {
            "dpi": 130,
            "show_grid": True,
            "show_legend": True,
            "show_particles": True,
            "show_nnd2": True,
            "show_csr": True,
        }
        for k in STAT_PLOT_KEYS
    }


class KanamApp(TrameApp):
    """
    Main Trame Vuetify 3 application controller for Kanam.

    Parameters
    ----------
    server : trame_server.core.Server or None, optional
        Existing Trame server instance. If None, uses ``get_server(client_type='vue3')``.
    """

    def __init__(self, server: Any = None) -> None:
        super().__init__(server or get_server(client_type="vue3"))

        self._records: list[CellGenerationRecord] = []
        self._preview_cells: list[Cell] = []
        self._inspector_cell: Cell | None = None
        self._inspector_cells: list[dict[str, Any]] = []
        self._studio_cell_stats_cache: dict[tuple[Any, ...], Any] = {}
        self._studio_batch_stats_cache: dict[tuple[Any, ...], Any] = {}
        self._inspector_cell_stats_cache: dict[tuple[Any, ...], Any] = {}
        self._inspector_batch_stats_cache: dict[tuple[Any, ...], Any] = {}
        self._batch_stats_obj: Any = None
        self._batch_stats_cell: Cell | None = None
        self._cancel_event = threading.Event()
        self._last_ui_refresh = 0.0
        self._last_serialized_yaml: str | None = None
        self._studio_plotter = _create_pyvista_plotter()
        self._inspector_plotter = _create_pyvista_plotter()
        self._studio_3d_view: dict[str, Any] | None = None
        self._inspector_3d_view: dict[str, Any] | None = None

        self._init_state()
        self._validate_current_config()
        self._refresh_export_cli_preview()
        self.ui = self._build_ui()

    # ------------------------------------------------------------------
    # State initialisation
    # ------------------------------------------------------------------

    def _init_state(self) -> None:
        default_preset = PRESETS["polydisperse_circles"]
        default_form = yaml_text_to_form(default_preset.yaml_text)
        default_is_3d = is_3d_domain_shape(default_form["domain"]["shape"])
        self.state.update(
            {
                # Navigation & global
                "active_page": "home",
                "ui_theme": "dark",
                "dimension_mode": "2D",
                "docs_url": DOCS_URL,
                "repo_url": REPO_URL,
                "available_shapes": sorted(ShapeRegistry.available_shapes(dim=2)),
                "available_shapes_3d": sorted(ShapeRegistry.available_shapes(dim=3)),
                # Generate Studio - config & custom shapes
                "selected_preset": default_preset.id,
                "preset_options": [
                    {"title": p.title, "value": p.id} for p in PRESETS.values()
                ],
                "studio_config_mode": "form",
                "studio_config_tab": "shapes",
                "studio_show_custom_shapes": False,
                "studio_show_upload": False,
                "cfg_form": default_form,
                "cfg_total_vf": round(
                    sum(
                        float(s.get("volume_fraction", 0.0))
                        for s in default_form.get("shapes", [])
                    ),
                    4,
                ),
                "cfg_is_3d": default_is_3d,
                "cfg_shape_options": build_shape_select_options(
                    3 if default_is_3d else 2
                ),
                "cfg_domain_shapes": list(DOMAIN_SHAPE_OPTIONS),
                "cfg_dist_options": list(DISTRIBUTION_OPTIONS),
                "cfg_param_type_options": list(PARAM_TYPE_OPTIONS),
                "cfg_log_levels": list(LOG_LEVEL_OPTIONS),
                "cfg_init_methods": list(INIT_METHOD_OPTIONS),
                "cfg_color_modes": list(COLOR_MODE_OPTIONS),
                "cfg_export_formats": list(EXPORT_FORMAT_OPTIONS),
                "cfg_dof_modes": list(DOF_MODE_OPTIONS),
                "cfg_new_param_keys": {},
                "yaml_text": default_preset.yaml_text,
                "yaml_download_name": "config.yaml",
                "yaml_upload": None,
                "custom_shape_filename": default_preset.custom_shape_filename
                or "",
                "custom_shape_code": default_preset.custom_shape_code or "",
                "custom_shape_upload": None,
                "config_valid": True,
                "config_status_msg": "",
                "config_summary": {},
                # Generate Studio - execution & multi-cell state
                "studio_sidebar_collapsed": False,
                "studio_fullscreen": False,
                "is_running": False,
                "progress_pct": 0.0,
                "progress_text": "Ready",
                "run_error": "",
                "studio_subtab": "viewport",
                "cell_items": [],
                "selected_cell_idx": 0,
                "has_records": False,
                "has_initial": False,
                "studio_view_mode": "final",
                "studio_periodic_tile": False,
                "studio_contact_circles": False,
                "studio_periodic_tile_3d": False,
                "studio_domain_box_3d": True,
                "studio_matrix_3d": True,
                "studio_matrix_opacity_3d": 1.0,
                "studio_clip_3d": True,
                "studio_slice_axis_3d": "off",
                "studio_slice_pos_3d": 0.5,
                "studio_slice_mode_3d": "cutaway",
                "studio_bg_3d": "#ffffff",
                "studio_opacity_3d": 1.0,
                "studio_extrude_thickness": 1.0,
                "studio_is_extruded_2d": False,
                "has_studio_3d": False,
                "has_studio_result": False,
                "studio_image_url": "",
                "convergence_image_url": "",
                "studio_metrics": {},
                "studio_cell_count": 0,
                "studio_stats_scope": "cell",
                "studio_stats_boundary": "auto",
                "studio_stats_bins": 60,
                "studio_stats_loading": False,
                "studio_stats_error": "",
                "studio_stats_summary": {},
                "studio_stats_plots": {},
                "studio_stats_per_cell": [],
                "studio_stats_fig_opts": _default_stat_fig_options(),
                "studio_stats_active_fig": "voronoi",
                "studio_stats_popout": False,
                # Cell Inspector
                "inspector_sidebar_collapsed": False,
                "inspector_show_custom_shapes": False,
                "inspector_fullscreen": False,
                "inspector_subtab": "viewport",
                "inspector_cell_upload": None,
                "inspector_file_path": "",
                "inspector_custom_upload": None,
                "inspector_custom_filename": "",
                "inspector_custom_code": "",
                "inspector_filename": "",
                "inspector_cell_items": [],
                "inspector_selected_cell_idx": 0,
                "inspector_error": "",
                "inspector_periodic_tile": False,
                "inspector_contact_circles": False,
                "inspector_periodic_tile_3d": False,
                "inspector_domain_box_3d": True,
                "inspector_matrix_3d": True,
                "inspector_matrix_opacity_3d": 1.0,
                "inspector_clip_3d": True,
                "inspector_slice_axis_3d": "off",
                "inspector_slice_pos_3d": 0.5,
                "inspector_slice_mode_3d": "cutaway",
                "inspector_bg_3d": "#ffffff",
                "inspector_opacity_3d": 1.0,
                "inspector_extrude_thickness": 1.0,
                "inspector_is_extruded_2d": False,
                "inspector_bg": "0",
                "inspector_fg": "255",
                "inspector_size": 512,
                "inspector_image_url": "",
                "inspector_metrics": {},
                "inspector_cell_count": 0,
                "inspector_stats_scope": "cell",
                "inspector_stats_boundary": "auto",
                "inspector_stats_bins": 60,
                "inspector_stats_loading": False,
                "inspector_stats_error": "",
                "inspector_stats_summary": {},
                "inspector_stats_plots": {},
                "inspector_stats_per_cell": [],
                "inspector_stats_fig_opts": _default_stat_fig_options(),
                "inspector_stats_active_fig": "voronoi",
                "inspector_stats_popout": False,
                "has_inspector_cell": False,
                "inspector_is_3d": False,
                # Batch Export & Batch Statistics tab
                "export_subtab": "export",
                "export_options_tab": "source",
                "batch_cell_count": 0,
                "batch_stats_scope": "combined",
                "batch_stats_boundary": "auto",
                "batch_stats_bins": 60,
                "batch_stats_loading": False,
                "batch_stats_progress_pct": 0.0,
                "batch_stats_status_text": "",
                "batch_stats_error": "",
                "batch_stats_summary": {},
                "batch_stats_plots": {},
                "batch_stats_per_cell": [],
                "batch_stats_fig_opts": _default_stat_fig_options(),
                "batch_stats_active_fig": "voronoi",
                "batch_stats_popout": False,
                "batch_stats_report_dir": "",
                "batch_stats_report_msg": "",
                "has_batch_stats": False,
                "export_input_path": "",
                "export_input_kind": "",
                "export_info_msg": "",
                "export_error": "",
                "export_success_msg": "",
                "export_output_path": "",
                "export_format": "png",
                "export_format_items": ["png", "jpg", "jpeg", "webp"],
                "export_prefix": "",
                "export_key": "images",
                "export_selection_mode": "all",
                "export_selection_value": "",
                "export_size_w": 512,
                "export_size_h": 512,
                "export_color_mode": "rgb",
                "export_background": 0,
                "export_facecolor": 255,
                "export_dpi": 100,
                "export_custom_shapes_path": "",
                "export_workers": 1,
                "export_compress_level": 3,
                "export_quality": 95,
                "export_overwrite": False,
                "export_cli_preview": "kanam export path/to/batch.npz -f png",
                "export_is_running": False,
                "export_progress_pct": 0.0,
                "export_status_text": "",
                # In-app local file browser dialog
                "fb_open": False,
                "fb_target": "input",
                "fb_title": "Select Batch File",
                "fb_current_dir": "",
                "fb_parent_dir": None,
                "fb_entries": [],
                "fb_dirs_only": False,
                "fb_extensions": [],
                "fb_error": "",
            }
        )

    # ------------------------------------------------------------------
    # Validation & Preset Helpers
    # ------------------------------------------------------------------

    def _refresh_form_derived_state(
        self, form: dict[str, Any] | None = None
    ) -> None:
        current = form if form is not None else (self.state.cfg_form or {})
        dom = current.get("domain") or {}
        is_3d = is_3d_domain_shape(dom.get("shape"))
        self.state.cfg_is_3d = is_3d
        self.state.cfg_total_vf = round(
            sum(
                float(s.get("volume_fraction", 0.0))
                for s in (current.get("shapes") or [])
            ),
            4,
        )
        self.state.cfg_shape_options = build_shape_select_options(
            3 if is_3d else 2
        )

    def _sync_form_from_yaml(self) -> None:
        try:
            parsed = yaml_text_to_form(self.state.yaml_text)
        except Exception:
            return
        self.state.cfg_form = parsed
        self.state.dirty("cfg_form")
        self._refresh_form_derived_state(parsed)

    def _check_preset_divergence(self) -> None:
        current_id = self.state.selected_preset
        if current_id in PRESETS:
            preset = PRESETS[current_id]
            if (
                self.state.yaml_text != preset.yaml_text
                or (self.state.custom_shape_filename or "")
                != (preset.custom_shape_filename or "")
                or (self.state.custom_shape_code or "")
                != (preset.custom_shape_code or "")
            ):
                self.state.selected_preset = None

    def _validate_current_config(self) -> None:
        res = validate_yaml_text(
            self.state.yaml_text,
            custom_shape_filename=self.state.custom_shape_filename,
            custom_shape_code=self.state.custom_shape_code,
        )
        self.state.config_valid = res.valid
        self.state.config_status_msg = res.message
        self.state.config_summary = res.summary
        self.state.available_shapes = sorted(ShapeRegistry.available_shapes(dim=2))
        self.state.available_shapes_3d = sorted(ShapeRegistry.available_shapes(dim=3))
        if res.valid and "dimension" in res.summary:
            self.state.dimension_mode = "3D" if res.summary["dimension"] == 3 else "2D"
        self._refresh_form_derived_state()

    @change("yaml_text", "custom_shape_filename", "custom_shape_code")
    def _on_config_edited(self, **_kwargs: Any) -> None:
        self._check_preset_divergence()
        self._validate_current_config()
        if (
            self._last_serialized_yaml is None
            or self.state.yaml_text != self._last_serialized_yaml
        ):
            self._last_serialized_yaml = None
            self._sync_form_from_yaml()

    def _commit_form_to_yaml(self, new_form: dict[str, Any]) -> None:
        self.state.cfg_form = new_form
        self.state.dirty("cfg_form")
        self._refresh_form_derived_state(new_form)
        yaml_str = form_to_yaml_text(new_form)
        self._last_serialized_yaml = yaml_str
        self.state.yaml_text = yaml_str
        self._check_preset_divergence()
        self._validate_current_config()

    @staticmethod
    def _parse_finite_float(raw_value: Any) -> float | None:
        if raw_value is None or isinstance(raw_value, bool):
            return None
        if isinstance(raw_value, str) and not raw_value.strip():
            return None
        try:
            val = float(raw_value)
        except (TypeError, ValueError):
            return None
        return val if math.isfinite(val) else None

    def update_config_field(self, path: str, raw_value: Any) -> None:
        """Update a scalar, boolean, or list field inside ``cfg_form`` and sync YAML."""
        new_form = copy.deepcopy(self.state.cfg_form or {})
        parts = path.split(".")
        target: Any = new_form
        for part in parts[:-1]:
            if not isinstance(target, dict) or part not in target:
                return
            target = target[part]
        leaf = parts[-1]
        if not isinstance(target, dict):
            return

        int_bounds: dict[str, tuple[int, int | None]] = {
            "num_cells": (1, None),
            "num_workers": (-1, None),
            "metadata.rng_seed": (-2_147_483_648, 2_147_483_647),
            "solver.optimiser.iter_max": (1, None),
            "solver.optimiser.iter_memory": (1, None),
            "export.background": (0, 255),
            "export.facecolor": (0, 255),
            "export.width": (1, None),
            "export.height": (1, None),
            "export.dpi": (1, None),
        }
        positive_floats = {
            "packing.min_gap_ratio",
            "packing.proj_buffer_ratio",
        }
        float_fields = {
            "domain.bounds.x_min",
            "domain.bounds.x_max",
            "domain.bounds.y_min",
            "domain.bounds.y_max",
            "domain.bounds.z_min",
            "domain.bounds.z_max",
            "solver.optimiser.epsilon",
            "solver.optimiser.f_tol",
        }
        bool_fields = {
            "packing.periodicity",
            "packing.adjust_bounds_to_exact_vf",
            "export.bundle",
            "export.save_initial",
            "export.save_convergence_plot",
        }

        if path in int_bounds:
            f_val = self._parse_finite_float(raw_value)
            if f_val is None:
                return
            i_val = int(round(f_val))
            low, high = int_bounds[path]
            i_val = max(low, i_val)
            if high is not None:
                i_val = min(high, i_val)
            target[leaf] = i_val
        elif path in positive_floats:
            f_val = self._parse_finite_float(raw_value)
            if f_val is None or f_val <= 0.0:
                return
            target[leaf] = f_val
        elif path in float_fields:
            f_val = self._parse_finite_float(raw_value)
            if f_val is None:
                return
            target[leaf] = f_val
        elif path in bool_fields:
            target[leaf] = bool(raw_value)
        elif path == "export.formats":
            if not isinstance(raw_value, (list, tuple)):
                return
            target[leaf] = [
                str(x).strip().lower().lstrip(".")
                for x in raw_value
                if str(x).strip()
            ]
        else:
            target[leaf] = "" if raw_value is None else str(raw_value)

        self._commit_form_to_yaml(new_form)

    def add_shape_phase(self) -> None:
        """Append a new default shape phase to ``cfg_form.shapes``."""
        new_form = copy.deepcopy(self.state.cfg_form or {})
        shapes = new_form.setdefault("shapes", [])
        is_3d = is_3d_domain_shape(
            (new_form.get("domain") or {}).get("shape")
        )
        dim = 3 if is_3d else 2
        avail = ShapeRegistry.available_shapes(dim=dim)
        default_name = (
            ("sphere" if "sphere" in avail else avail[0])
            if is_3d
            else ("circle" if "circle" in avail else avail[0])
        )
        current_vf = sum(float(s.get("volume_fraction", 0.0)) for s in shapes)
        remaining = round(max(0.05, min(0.15, 0.95 - current_vf)), 2)
        shapes.append(
            {
                "name": default_name,
                "volume_fraction": remaining,
                "params": discover_shape_param_specs(default_name, dim=dim),
            }
        )
        self._commit_form_to_yaml(new_form)

    def remove_shape_phase(self, phase_idx: int) -> None:
        """Remove a shape phase from ``cfg_form.shapes`` when more than one exists."""
        new_form = copy.deepcopy(self.state.cfg_form or {})
        shapes = new_form.get("shapes") or []
        idx = int(phase_idx)
        if len(shapes) <= 1 or not (0 <= idx < len(shapes)):
            return
        shapes.pop(idx)
        self._commit_form_to_yaml(new_form)

    def change_shape_type(self, phase_idx: int, new_shape_name: str) -> None:
        """Switch a phase's shape type and populate its default parameter widgets."""
        if not new_shape_name:
            return
        new_form = copy.deepcopy(self.state.cfg_form or {})
        shapes = new_form.get("shapes") or []
        idx = int(phase_idx)
        if not (0 <= idx < len(shapes)):
            return
        is_3d = is_3d_domain_shape(
            (new_form.get("domain") or {}).get("shape")
        )
        dim = 3 if is_3d else 2
        norm_name = str(new_shape_name).strip().lower()
        shapes[idx]["name"] = norm_name
        shapes[idx]["params"] = discover_shape_param_specs(norm_name, dim=dim)
        self._commit_form_to_yaml(new_form)

    def update_shape_vf(self, phase_idx: int, raw_vf: Any) -> None:
        """Update a shape phase's target volume fraction."""
        f_val = self._parse_finite_float(raw_vf)
        if f_val is None:
            return
        f_val = max(0.0001, min(0.9999, f_val))
        new_form = copy.deepcopy(self.state.cfg_form or {})
        shapes = new_form.get("shapes") or []
        idx = int(phase_idx)
        if not (0 <= idx < len(shapes)):
            return
        shapes[idx]["volume_fraction"] = round(f_val, 4)
        self._commit_form_to_yaml(new_form)

    def update_shape_param_type(
        self, phase_idx: int, param_idx: int, selection: str
    ) -> None:
        """Set a parameter to ``'Constant'`` or a ``scipy.stats`` distribution name."""
        sel = str(selection or "").strip()
        if not sel or sel.startswith("__hdr_"):
            return
        if sel.lower() == "constant":
            self.update_shape_param_mode(phase_idx, param_idx, "constant")
            return
        new_form = copy.deepcopy(self.state.cfg_form or {})
        shapes = new_form.get("shapes") or []
        s_idx, p_idx = int(phase_idx), int(param_idx)
        if not (0 <= s_idx < len(shapes)):
            return
        params = shapes[s_idx].get("params") or []
        if not (0 <= p_idx < len(params)):
            return
        p = params[p_idx]
        if p.get("mode") != "distribution":
            p["mode"] = "distribution"
            p["loc"] = float(p.get("value", p.get("loc", 1.0)))
            p["scale"] = max(0.0, float(p.get("scale", 0.0)))
        p["dist"] = sel
        self._commit_form_to_yaml(new_form)

    def update_shape_param_mode(
        self, phase_idx: int, param_idx: int, mode: str
    ) -> None:
        """Toggle a shape parameter between ``'constant'`` and ``'distribution'``."""
        if mode not in ("constant", "distribution"):
            return
        new_form = copy.deepcopy(self.state.cfg_form or {})
        shapes = new_form.get("shapes") or []
        s_idx, p_idx = int(phase_idx), int(param_idx)
        if not (0 <= s_idx < len(shapes)):
            return
        params = shapes[s_idx].get("params") or []
        if not (0 <= p_idx < len(params)):
            return
        p = params[p_idx]
        p["mode"] = mode
        if mode == "distribution":
            p["dist"] = p.get("dist") or "uniform"
            p["loc"] = float(p.get("value", p.get("loc", 1.0)))
            p["scale"] = max(0.0, float(p.get("scale", 0.0)))
        else:
            p["value"] = float(p.get("loc", p.get("value", 1.0)))
        self._commit_form_to_yaml(new_form)

    def update_shape_param_field(
        self, phase_idx: int, param_idx: int, field: str, raw_val: Any
    ) -> None:
        """Update ``value``, ``dist``, ``loc``, or ``scale`` on a shape parameter."""
        new_form = copy.deepcopy(self.state.cfg_form or {})
        shapes = new_form.get("shapes") or []
        s_idx, p_idx = int(phase_idx), int(param_idx)
        if not (0 <= s_idx < len(shapes)):
            return
        params = shapes[s_idx].get("params") or []
        if not (0 <= p_idx < len(params)):
            return
        p = params[p_idx]

        if field == "dist":
            dist_name = str(raw_val or "").strip()
            if not dist_name:
                return
            p["dist"] = dist_name
        elif field in ("value", "loc", "scale"):
            f_val = self._parse_finite_float(raw_val)
            if f_val is None:
                return
            if field == "scale":
                f_val = max(0.0, f_val)
            p[field] = f_val
            # Recompute slider bounds cleanly if value exceeds current range
            refreshed = make_param_entry(
                p["key"],
                (
                    f"{p['dist']}({p['loc']}, {p['scale']})"
                    if p.get("mode") == "distribution"
                    else p["value"]
                ),
                label=p.get("label"),
            )
            for bound_k in ("min", "max", "loc_min", "loc_max", "scale_max"):
                p[bound_k] = refreshed[bound_k]
        else:
            return

        self._commit_form_to_yaml(new_form)

    def add_shape_param(self, phase_idx: int, raw_key: str) -> None:
        """Add a custom geometric parameter row to a shape phase."""
        key = str(raw_key or "").strip()
        if not key:
            return
        new_form = copy.deepcopy(self.state.cfg_form or {})
        shapes = new_form.get("shapes") or []
        idx = int(phase_idx)
        if not (0 <= idx < len(shapes)):
            return
        params = shapes[idx].setdefault("params", [])
        if any(p.get("key") == key for p in params):
            return
        params.append(make_param_entry(key, 1.0))
        pending_keys = dict(self.state.cfg_new_param_keys or {})
        pending_keys[idx] = ""
        self.state.cfg_new_param_keys = pending_keys
        self.state.dirty("cfg_new_param_keys")
        self._commit_form_to_yaml(new_form)

    def remove_shape_param(self, phase_idx: int, param_idx: int) -> None:
        """Remove a parameter from a shape phase when more than one exists."""
        new_form = copy.deepcopy(self.state.cfg_form or {})
        shapes = new_form.get("shapes") or []
        s_idx, p_idx = int(phase_idx), int(param_idx)
        if not (0 <= s_idx < len(shapes)):
            return
        params = shapes[s_idx].get("params") or []
        if len(params) <= 1 or not (0 <= p_idx < len(params)):
            return
        params.pop(p_idx)
        self._commit_form_to_yaml(new_form)

    def load_preset(
        self, preset_id: str | None, *, go_to_studio: bool = False
    ) -> None:
        """
        Load a built-in YAML and optional custom-shape preset into Generate Studio.

        Parameters
        ----------
        preset_id : str or None
            Identifier key in :data:`~kanam.ui.presets.PRESETS`.
        go_to_studio : bool, optional
            If True, switches the active navigation tab to ``'studio'``
            (default: False).
        """
        if not preset_id:
            return
        preset = PRESETS.get(preset_id)
        if preset is None:
            return
        with self.state:
            with self.state.suppress_change_listeners("selected_preset"):
                self._last_serialized_yaml = None
                self.state.selected_preset = preset.id
                self.state.yaml_text = preset.yaml_text
                self.state.custom_shape_filename = (
                    preset.custom_shape_filename or ""
                )
                self.state.custom_shape_code = preset.custom_shape_code or ""
                self.state.run_error = ""
                if go_to_studio:
                    self.state.active_page = "studio"
                # Ensure client textarea & preset selector receive fresh state even if cache matched
                if self.server is not None:
                    self.server.clear_state_client_cache(
                        "selected_preset",
                        "yaml_text",
                        "custom_shape_filename",
                        "custom_shape_code",
                    )
                self.state.dirty(
                    "selected_preset",
                    "yaml_text",
                    "custom_shape_filename",
                    "custom_shape_code",
                )
                self._validate_current_config()
                self._sync_form_from_yaml()

    @change("selected_preset")
    def _on_preset_changed(self, selected_preset: str | None, **_kwargs: Any) -> None:
        if (
            self.state.selected_preset == selected_preset
            and selected_preset in PRESETS
        ):
            preset = PRESETS[selected_preset]
            if (
                self.state.yaml_text != preset.yaml_text
                or (self.state.custom_shape_filename or "")
                != (preset.custom_shape_filename or "")
                or (self.state.custom_shape_code or "")
                != (preset.custom_shape_code or "")
            ):
                self.load_preset(selected_preset, go_to_studio=False)

    @change("yaml_upload")
    def _on_yaml_uploaded(self, yaml_upload: Any, **_kwargs: Any) -> None:
        cf = _unwrap_client_file(yaml_upload)
        if cf is None:
            return
        try:
            self._last_serialized_yaml = None
            self.state.yaml_text = cf.content.decode("utf-8")
            self.state.yaml_download_name = cf.name or "config.yaml"
            self.state.run_error = ""
        except Exception as exc:
            self.state.run_error = f"Failed to read uploaded YAML: {exc}"
        finally:
            self.state.yaml_upload = None

    @change("custom_shape_upload")
    def _on_custom_shape_uploaded(
        self, custom_shape_upload: Any, **_kwargs: Any
    ) -> None:
        cf = _unwrap_client_file(custom_shape_upload)
        if cf is None:
            return
        try:
            self.state.custom_shape_filename = cf.name or "custom_shapes.py"
            self.state.custom_shape_code = cf.content.decode("utf-8")
            self.state.run_error = ""
        except Exception as exc:
            self.state.run_error = (
                f"Failed to read uploaded Python file: {exc}"
            )
        finally:
            self.state.custom_shape_upload = None

    # ------------------------------------------------------------------
    # Studio Rendering & Multi-Cell Selection
    # ------------------------------------------------------------------

    def _current_plot_style(self) -> dict[str, Any]:
        summary = self.state.config_summary or {}
        try:
            import yaml

            raw = yaml.safe_load(self.state.yaml_text) or {}
            exp = raw.get("export") or {}
            dims = exp.get("image_dimensions") or [512, 512]
            return {
                "background": exp.get("background", 0),
                "foreground": exp.get("facecolor", 255),
                "size": (int(dims[0]), int(dims[1])),
                "dpi": int(exp.get("dpi", 120)),
            }
        except Exception:
            _ = summary
            return {
                "background": 0,
                "foreground": 255,
                "size": (512, 512),
                "dpi": 120,
            }

    @staticmethod
    def _resolve_3d_colors(bg_val: Any, fg_val: Any) -> tuple[Any, Any]:
        """Resolve 3D viewer background and auto-contrast default light inclusions."""
        bg = bg_val if bg_val is not None else "#ffffff"
        is_light_bg = str(bg).strip().lower() in ("#e2e8f0", "#ffffff", "white")
        fg = fg_val if fg_val is not None else 235
        if is_light_bg:
            is_light_fg = False
            if isinstance(fg, (int, float)) and fg >= 200:
                is_light_fg = True
            elif str(fg).strip().lower() in ("#ffffff", "white", "255", "235"):
                is_light_fg = True
            if is_light_fg:
                return bg, (45, 70, 110)
        return bg, fg

    def _push_3d_view(
        self, view_hooks: dict[str, Any] | None, *, reset_camera: bool = False
    ) -> None:
        """Push updated PyVista geometry to Trame and re-frame the camera cleanly."""
        if view_hooks is None:
            return
        # Ensure v-show containers are unhidden in DOM before camera framing runs
        self.state.flush()
        view_hooks["update"](reset_camera=reset_camera)
        if reset_camera:
            view_hooks["reset_camera"]()
            try:
                loop = asyncio.get_running_loop()

                def _deferred_fit() -> None:
                    view_hooks["reset_camera"]()
                    self.state.flush()

                loop.call_later(0.15, _deferred_fit)
            except RuntimeError:
                pass

    @staticmethod
    def _parse_extrude_thickness(raw: Any, default: float = 1.0) -> float:
        """Parse and validate a positive extrusion thickness value."""
        val = float(raw)
        if val <= 0.0:
            raise ValueError("Extrusion thickness must be greater than zero.")
        return val

    @change("dimension_mode")
    def _on_dimension_mode_changed(self, **_kwargs: Any) -> None:
        if self._records or self._preview_cells:
            self.refresh_studio_view()
        if self._inspector_cell is not None:
            self.refresh_inspector_view()

    @change("studio_sidebar_collapsed", "studio_fullscreen")
    def _on_studio_sidebar_toggled(self, **_kwargs: Any) -> None:
        if self.state.dimension_mode == "3D" and self._studio_3d_view is not None:
            self._push_3d_view(self._studio_3d_view, reset_camera=True)

    @change("inspector_sidebar_collapsed", "inspector_fullscreen")
    def _on_inspector_sidebar_toggled(self, **_kwargs: Any) -> None:
        if self.state.dimension_mode == "3D" and self._inspector_3d_view is not None:
            self._push_3d_view(self._inspector_3d_view, reset_camera=True)

    def refresh_studio_view(self, *, reset_camera: bool = True) -> None:
        """
        Re-render the active Generate Studio cell viewport, convergence plot, and metrics.

        Reads the currently selected cell from completed optimization records or
        initial previews and updates either the 2D image or 3D PyVista viewport
        (including 2D-to-3D extrusion when ``dimension_mode == '3D'``).
        """
        idx = int(self.state.selected_cell_idx or 0)
        style = self._current_plot_style()

        cell: Cell | None = None
        initial_cell: Cell | None = None
        rec: CellGenerationRecord | None = None

        if self._records:
            if idx >= len(self._records):
                idx = 0
                self.state.selected_cell_idx = 0
            rec = self._records[idx]
            cell = rec.final_cell
            initial_cell = rec.initial_cell
        elif self._preview_cells:
            if idx >= len(self._preview_cells):
                idx = 0
                self.state.selected_cell_idx = 0
            cell = self._preview_cells[idx]

        if cell is None:
            self.state.studio_image_url = ""
            self.state.convergence_image_url = ""
            self.state.studio_metrics = {}
            self.state.has_initial = False
            self.state.has_records = False
            self.state.has_studio_3d = False
            self.state.studio_is_extruded_2d = False
            self.state.has_studio_result = False
            return

        use_3d_view = cell.dimension == 3 or self.state.dimension_mode == "3D"
        if cell.dimension == 3 and self.state.dimension_mode != "3D":
            self.state.dimension_mode = "3D"

        if use_3d_view:
            target_cell = (
                initial_cell
                if (self.state.studio_view_mode == "initial" and initial_cell is not None)
                else cell
            )
            is_extruded = cell.dimension == 2
            thickness: float | None = None
            if is_extruded:
                try:
                    thickness = self._parse_extrude_thickness(
                        self.state.studio_extrude_thickness
                    )
                    self.state.run_error = ""
                except (TypeError, ValueError) as exc:
                    self.state.run_error = f"Invalid extrusion thickness: {exc}"
                    return

            if self._studio_plotter is not None:
                bg_3d, fg_3d = self._resolve_3d_colors(
                    self.state.studio_bg_3d, style.get("foreground", 235)
                )
                populate_3d_plotter(
                    self._studio_plotter,
                    target_cell,
                    periodic_tile=bool(self.state.studio_periodic_tile_3d),
                    show_domain_box=bool(self.state.studio_domain_box_3d),
                    show_matrix=bool(self.state.studio_matrix_3d),
                    matrix_opacity=float(
                        self.state.studio_matrix_opacity_3d
                        if self.state.studio_matrix_opacity_3d is not None
                        else 1.0
                    ),
                    clip_to_bounds=bool(self.state.studio_clip_3d),
                    slice_axis=str(self.state.studio_slice_axis_3d or "off"),
                    slice_position=float(
                        self.state.studio_slice_pos_3d
                        if self.state.studio_slice_pos_3d is not None
                        else 0.5
                    ),
                    slice_mode=str(self.state.studio_slice_mode_3d or "cutaway"),
                    opacity=float(self.state.studio_opacity_3d or 1.0),
                    background=bg_3d,
                    foreground=fg_3d,
                    extrude_thickness=thickness,
                )
                self.state.studio_image_url = ""
                self.state.studio_is_extruded_2d = is_extruded
                self.state.has_studio_3d = True
                self._push_3d_view(
                    self._studio_3d_view, reset_camera=reset_camera
                )
            else:
                self.state.studio_image_url = ""
                self.state.studio_is_extruded_2d = is_extruded
                self.state.has_studio_3d = True
        else:
            mode = (
                self.state.studio_view_mode or "final"
                if initial_cell is not None
                else "final"
            )
            png = render_cell_png_bytes(
                cell,
                mode=mode,
                initial_cell=initial_cell,
                periodic_tile=bool(self.state.studio_periodic_tile),
                show_contact_circles=bool(self.state.studio_contact_circles),
                **style,
            )
            self.state.studio_image_url = bytes_to_data_url(png)
            self.state.studio_is_extruded_2d = False
            self.state.has_studio_3d = False

        if rec is not None:
            conv_png = render_convergence_png_bytes(rec.optimisation_result)
            self.state.convergence_image_url = bytes_to_data_url(conv_png)
            self.state.studio_metrics = compute_cell_metrics(cell, rec)
            self.state.has_initial = True
            self.state.has_records = True
        else:
            self.state.convergence_image_url = ""
            self.state.studio_metrics = compute_cell_metrics(cell)
            self.state.has_initial = False
            self.state.has_records = False
        self.state.has_studio_result = True

    def _clear_studio_stats_cache(self) -> None:
        self._studio_cell_stats_cache.clear()
        self._studio_batch_stats_cache.clear()
        self.state.studio_stats_summary = {}
        self.state.studio_stats_plots = {}
        self.state.studio_stats_per_cell = []
        self.state.studio_stats_error = ""

    def _clear_inspector_stats_cache(self) -> None:
        self._inspector_cell_stats_cache.clear()
        self._inspector_batch_stats_cache.clear()
        self.state.inspector_stats_summary = {}
        self.state.inspector_stats_plots = {}
        self.state.inspector_stats_per_cell = []
        self.state.inspector_stats_error = ""

    @staticmethod
    def _resolve_stats_options(
        boundary_mode: str, n_bins_raw: Any, periodic_hint: bool | None
    ) -> tuple[bool | None, int]:
        mode = str(boundary_mode or "auto").strip().lower()
        if mode == "periodic":
            periodic_opt: bool | None = True
        elif mode == "non_periodic":
            periodic_opt = False
        else:
            periodic_opt = periodic_hint
        try:
            n_bins = int(n_bins_raw)
        except (TypeError, ValueError):
            n_bins = 60
        if n_bins < 2:
            raise ValueError("Radial bins must be at least 2.")
        return periodic_opt, min(n_bins, 400)

    def _studio_cells_source(
        self,
    ) -> tuple[
        list[Cell], list[int], list[int | None], list[str | None], bool | None, str
    ]:
        summary = self.state.config_summary or {}
        periodic_hint = (
            bool(summary["periodicity"]) if "periodicity" in summary else None
        )
        view_mode = str(self.state.studio_view_mode or "final")
        if self._records:
            use_init = view_mode == "initial" and all(
                r.initial_cell is not None for r in self._records
            )
            cells = [
                r.initial_cell if use_init else r.final_cell  # type: ignore[misc]
                for r in self._records
            ]
            indices = [r.index for r in self._records]
            seeds: list[int | None] = [r.seed for r in self._records]
            statuses: list[str | None] = [
                "initial" if use_init else r.optimisation_result.status
                for r in self._records
            ]
            return cells, indices, seeds, statuses, periodic_hint, (
                "initial" if use_init else "final"
            )
        if self._preview_cells:
            n = len(self._preview_cells)
            return (
                list(self._preview_cells),
                list(range(n)),
                [None] * n,
                ["preview"] * n,
                periodic_hint,
                "preview",
            )
        return [], [], [], [], periodic_hint, "none"

    def _inspector_cells_source(
        self,
    ) -> tuple[
        list[Cell], list[int], list[int | None], list[str | None], bool | None, str
    ]:
        if self._inspector_cells:
            return (
                [e["cell"] for e in self._inspector_cells],
                [int(e["index"]) for e in self._inspector_cells],
                [e.get("seed") for e in self._inspector_cells],
                [e.get("status") for e in self._inspector_cells],
                None,
                str(self.state.inspector_filename or "uploaded"),
            )
        if self._inspector_cell is not None:
            return (
                [self._inspector_cell],
                [0],
                [None],
                [None],
                None,
                str(self.state.inspector_filename or "uploaded"),
            )
        return [], [], [], [], None, "none"

    def refresh_studio_statistics(self) -> None:
        """Compute and populate single-cell or combined RVE statistical metrics for Studio."""
        cells, indices, seeds, statuses, periodic_hint, source_tag = (
            self._studio_cells_source()
        )
        if not cells:
            self.state.studio_stats_summary = {}
            self.state.studio_stats_plots = {}
            self.state.studio_stats_per_cell = []
            self.state.studio_stats_error = ""
            return

        self.state.studio_cell_count = len(cells)
        scope = str(self.state.studio_stats_scope or "cell")
        if len(cells) <= 1 and scope == "combined":
            scope = "cell"
            self.state.studio_stats_scope = "cell"

        try:
            periodic_opt, n_bins = self._resolve_stats_options(
                str(self.state.studio_stats_boundary or "auto"),
                self.state.studio_stats_bins,
                periodic_hint,
            )
        except ValueError as exc:
            self.state.studio_stats_error = str(exc)
            return

        self.state.studio_stats_loading = True
        self.state.studio_stats_error = ""
        try:
            plot_opts = dict(self.state.studio_stats_fig_opts or {})
            if scope == "combined":
                cache_key = ("combined", source_tag, len(cells), periodic_opt, n_bins)
                cached = self._studio_batch_stats_cache.get(cache_key)
                if cached is None:
                    cached = compute_ui_batch_statistics(
                        cells,
                        periodic=periodic_opt,
                        n_bins=n_bins,
                        indices=indices,
                        seeds=seeds,
                        statuses=statuses,
                        plot_options=plot_opts,
                    )
                    self._studio_batch_stats_cache[cache_key] = cached
                _, summary, plots, per_cell_rows = cached
                self.state.studio_stats_summary = summary
                self.state.studio_stats_plots = plots
                self.state.studio_stats_per_cell = per_cell_rows
            else:
                idx = int(self.state.selected_cell_idx or 0)
                if idx < 0 or idx >= len(cells):
                    idx = 0
                cache_key = ("cell", source_tag, idx, periodic_opt, n_bins)
                cached_c = self._studio_cell_stats_cache.get(cache_key)
                if cached_c is None:
                    cached_c = compute_ui_cell_statistics(
                        cells[idx],
                        periodic=periodic_opt,
                        n_bins=n_bins,
                        index=indices[idx],
                        seed=seeds[idx],
                        status=statuses[idx],
                        plot_options=plot_opts,
                    )
                    self._studio_cell_stats_cache[cache_key] = cached_c
                _, summary, plots = cached_c
                self.state.studio_stats_summary = summary
                self.state.studio_stats_plots = plots
                self.state.studio_stats_per_cell = []
        except Exception as exc:
            self.state.studio_stats_error = f"Statistics failed: {exc}"
        finally:
            self.state.studio_stats_loading = False

    def refresh_inspector_statistics(self) -> None:
        """Compute and populate single-cell or combined RVE metrics for Cell Inspector."""
        cells, indices, seeds, statuses, periodic_hint, source_tag = (
            self._inspector_cells_source()
        )
        if not cells:
            self.state.inspector_stats_summary = {}
            self.state.inspector_stats_plots = {}
            self.state.inspector_stats_per_cell = []
            self.state.inspector_stats_error = ""
            return

        self.state.inspector_cell_count = len(cells)
        scope = str(self.state.inspector_stats_scope or "cell")
        if len(cells) <= 1 and scope == "combined":
            scope = "cell"
            self.state.inspector_stats_scope = "cell"

        try:
            periodic_opt, n_bins = self._resolve_stats_options(
                str(self.state.inspector_stats_boundary or "auto"),
                self.state.inspector_stats_bins,
                periodic_hint,
            )
        except ValueError as exc:
            self.state.inspector_stats_error = str(exc)
            return

        self.state.inspector_stats_loading = True
        self.state.inspector_stats_error = ""
        try:
            plot_opts = dict(self.state.inspector_stats_fig_opts or {})
            if scope == "combined":
                cache_key = ("combined", source_tag, len(cells), periodic_opt, n_bins)
                cached = self._inspector_batch_stats_cache.get(cache_key)
                if cached is None:
                    cached = compute_ui_batch_statistics(
                        cells,
                        periodic=periodic_opt,
                        n_bins=n_bins,
                        indices=indices,
                        seeds=seeds,
                        statuses=statuses,
                        plot_options=plot_opts,
                    )
                    self._inspector_batch_stats_cache[cache_key] = cached
                _, summary, plots, per_cell_rows = cached
                self.state.inspector_stats_summary = summary
                self.state.inspector_stats_plots = plots
                self.state.inspector_stats_per_cell = per_cell_rows
            else:
                pos = int(self.state.inspector_selected_cell_idx or 0)
                if pos < 0 or pos >= len(cells):
                    pos = 0
                cache_key = ("cell", source_tag, pos, periodic_opt, n_bins)
                cached_c = self._inspector_cell_stats_cache.get(cache_key)
                if cached_c is None:
                    cached_c = compute_ui_cell_statistics(
                        cells[pos],
                        periodic=periodic_opt,
                        n_bins=n_bins,
                        index=indices[pos],
                        seed=seeds[pos],
                        status=statuses[pos],
                        plot_options=plot_opts,
                    )
                    self._inspector_cell_stats_cache[cache_key] = cached_c
                _, summary, plots = cached_c
                self.state.inspector_stats_summary = summary
                self.state.inspector_stats_plots = plots
                self.state.inspector_stats_per_cell = []
        except Exception as exc:
            self.state.inspector_stats_error = f"Statistics failed: {exc}"
        finally:
            self.state.inspector_stats_loading = False

    def _get_stats_object_and_cell(self, prefix: str) -> tuple[Any | None, Cell | None]:
        """Return ``(stats_obj, cell_for_voronoi)`` for ``studio``, ``inspector``, or ``batch``."""
        if prefix == "batch":
            return self._batch_stats_obj, self._batch_stats_cell

        if prefix == "studio":
            cells, _, _, _, periodic_hint, source_tag = self._studio_cells_source()
            if not cells:
                return None, None
            scope = str(self.state.studio_stats_scope or "cell")
            if len(cells) <= 1 and scope == "combined":
                scope = "cell"
            periodic_opt, n_bins = self._resolve_stats_options(
                str(self.state.studio_stats_boundary or "auto"),
                self.state.studio_stats_bins,
                periodic_hint,
            )
            if scope == "combined":
                key = ("combined", source_tag, len(cells), periodic_opt, n_bins)
                if key not in self._studio_batch_stats_cache:
                    self.refresh_studio_statistics()
                cached = self._studio_batch_stats_cache.get(key)
                return (cached[0], None) if cached is not None else (None, None)
            idx = int(self.state.selected_cell_idx or 0)
            if idx < 0 or idx >= len(cells):
                idx = 0
            key = ("cell", source_tag, idx, periodic_opt, n_bins)
            if key not in self._studio_cell_stats_cache:
                self.refresh_studio_statistics()
            cached_c = self._studio_cell_stats_cache.get(key)
            return (cached_c[0], cells[idx]) if cached_c is not None else (None, None)

        cells, _, _, _, periodic_hint, source_tag = self._inspector_cells_source()
        if not cells:
            return None, None
        scope = str(self.state.inspector_stats_scope or "cell")
        if len(cells) <= 1 and scope == "combined":
            scope = "cell"
        periodic_opt, n_bins = self._resolve_stats_options(
            str(self.state.inspector_stats_boundary or "auto"),
            self.state.inspector_stats_bins,
            periodic_hint,
        )
        if scope == "combined":
            key = ("combined", source_tag, len(cells), periodic_opt, n_bins)
            if key not in self._inspector_batch_stats_cache:
                self.refresh_inspector_statistics()
            cached = self._inspector_batch_stats_cache.get(key)
            return (cached[0], None) if cached is not None else (None, None)
        pos = int(self.state.inspector_selected_cell_idx or 0)
        if pos < 0 or pos >= len(cells):
            pos = 0
        key = ("cell", source_tag, pos, periodic_opt, n_bins)
        if key not in self._inspector_cell_stats_cache:
            self.refresh_inspector_statistics()
        cached_c = self._inspector_cell_stats_cache.get(key)
        return (cached_c[0], cells[pos]) if cached_c is not None else (None, None)

    def select_stats_figure(self, prefix: str, plot_key: str) -> None:
        """Select the active statistical plot from the dropdown."""
        if not plot_key:
            return
        self.state[f"{prefix}_stats_active_fig"] = plot_key

    def update_stats_figure_option(
        self, prefix: str, plot_key: str, opt_name: str, opt_value: Any
    ) -> None:
        """
        Update one rendering option on a single statistical figure and re-render it in place.
        """
        opts_key = f"{prefix}_stats_fig_opts"
        all_opts = {
            k: dict(v)
            for k, v in (self.state[opts_key] or _default_stat_fig_options()).items()
        }
        fig_opts = dict(all_opts.get(plot_key) or {})
        fig_opts[opt_name] = int(opt_value) if opt_name == "dpi" else bool(opt_value)
        all_opts[plot_key] = fig_opts
        self.state[opts_key] = all_opts

        stats_obj, cell = self._get_stats_object_and_cell(prefix)
        if stats_obj is None:
            return
        png_bytes, _ = render_ui_single_stat_plot(
            stats_obj,
            plot_key,
            cell=cell,
            fmt="png",
            options=fig_opts,
        )
        plots_key = f"{prefix}_stats_plots"
        plots = dict(self.state[plots_key] or {})
        plots[plot_key] = bytes_to_data_url(png_bytes)
        self.state[plots_key] = plots

    def _export_single_stat_figure(
        self, prefix: str, plot_key: str, fmt: str
    ) -> bytes:
        stats_obj, cell = self._get_stats_object_and_cell(prefix)
        if stats_obj is None:
            return b""
        all_opts = self.state[f"{prefix}_stats_fig_opts"] or {}
        fig_opts = all_opts.get(plot_key) or {}
        data, _ = render_ui_single_stat_plot(
            stats_obj,
            plot_key,
            cell=cell,
            fmt=fmt,
            options=fig_opts,
        )
        return data

    def select_batch_cell_from_stats(self, pos: int) -> None:
        """Load the clicked row from Batch Statistics JSONL into Cell Inspector."""
        raw_in = str(self.state.export_input_path or "").strip()
        if not raw_in:
            return
        try:
            entries = load_cells_from_path(
                raw_in,
                custom_shapes=(
                    [str(self.state.export_custom_shapes_path).strip()]
                    if str(self.state.export_custom_shapes_path or "").strip()
                    else None
                ),
            )
            self._apply_inspector_entries(entries, Path(raw_in).name)
            pos_i = int(pos)
            if 0 <= pos_i < len(entries):
                self.state.inspector_selected_cell_idx = pos_i
                self._on_inspector_cell_selected(pos_i)
            self.state.inspector_subtab = "metrics"
            self.state.inspector_stats_scope = "cell"
            self.refresh_inspector_statistics()
            self.state.active_page = "inspector"
        except Exception as exc:
            self.state.batch_stats_error = f"Failed to inspect cell {pos}: {exc}"

    def select_studio_cell_from_stats(self, pos: int) -> None:
        """Jump from Combined per-cell table to Selected Cell metrics for ``pos``."""
        self.state.selected_cell_idx = int(pos)
        self.state.studio_stats_scope = "cell"
        self.refresh_studio_view()
        self.refresh_studio_statistics()

    def select_inspector_cell_from_stats(self, pos: int) -> None:
        """Jump from Combined per-cell table to Selected Cell metrics for ``pos``."""
        self.state.inspector_selected_cell_idx = int(pos)
        self._on_inspector_cell_selected(pos)
        self.state.inspector_stats_scope = "cell"
        self.refresh_inspector_statistics()

    @change(
        "studio_subtab",
        "studio_stats_scope",
        "studio_stats_boundary",
        "studio_stats_bins",
    )
    def _on_studio_stats_controls_changed(self, **_kwargs: Any) -> None:
        if self.state.studio_subtab == "metrics" and (
            self._records or self._preview_cells
        ):
            self.refresh_studio_statistics()

    @change(
        "inspector_subtab",
        "inspector_stats_scope",
        "inspector_stats_boundary",
        "inspector_stats_bins",
    )
    def _on_inspector_stats_controls_changed(self, **_kwargs: Any) -> None:
        if self.state.inspector_subtab == "metrics" and (
            self._inspector_cell is not None or self._inspector_cells
        ):
            self.refresh_inspector_statistics()

    @change(
        "selected_cell_idx",
        "studio_view_mode",
        "studio_periodic_tile_3d",
        "studio_extrude_thickness",
    )
    def _on_studio_geometry_changed(self, **_kwargs: Any) -> None:
        self.refresh_studio_view(reset_camera=True)
        if self.state.studio_subtab == "metrics" and (
            self._records or self._preview_cells
        ):
            self.refresh_studio_statistics()

    @change(
        "studio_periodic_tile",
        "studio_contact_circles",
        "studio_domain_box_3d",
        "studio_matrix_3d",
        "studio_matrix_opacity_3d",
        "studio_clip_3d",
        "studio_slice_axis_3d",
        "studio_slice_pos_3d",
        "studio_slice_mode_3d",
        "studio_bg_3d",
        "studio_opacity_3d",
    )
    def _on_studio_view_changed(self, **_kwargs: Any) -> None:
        self.refresh_studio_view(reset_camera=False)

    def preview_initial(self) -> None:
        """
        Generate a fast, unrelaxed initial packing preview in memory.

        Samples inclusion positions and sizes according to the current YAML
        configuration without running NM-SPG optimization, updating the
        multi-cell selector and viewport immediately.
        """
        if self.state.is_running:
            return
        self.state.run_error = ""
        try:
            cells = preview_initial_cells(
                self.state.yaml_text,
                custom_shape_filename=self.state.custom_shape_filename,
                custom_shape_code=self.state.custom_shape_code,
            )
        except Exception as exc:
            self.state.run_error = f"Preview failed: {exc}"
            return

        self._records = []
        self._preview_cells = cells
        self._clear_studio_stats_cache()
        self.state.studio_cell_count = len(cells)
        if len(cells) <= 1:
            self.state.studio_stats_scope = "cell"
        self.state.studio_view_mode = "final"
        self.state.selected_cell_idx = 0
        self.state.cell_items = [
            {
                "index": i,
                "label": f"Cell {i} (Initial)",
                "status": "preview",
            }
            for i in range(len(cells))
        ]
        self.state.progress_pct = 0.0
        self.state.progress_text = (
            f"Initial preview ready ({len(cells)} cell(s))"
        )
        self.refresh_studio_view()
        if self.state.studio_subtab == "metrics":
            self.refresh_studio_statistics()

    async def run_optimisation(self) -> None:
        """
        Execute full 2D or 3D cell generation and NM-SPG relaxation asynchronously.

        Runs the solver inside a worker thread via ``asyncio.to_thread`` while
        throttling iteration progress updates onto the Trame event loop, enabling
        live progress tracking, progressive multi-cell rendering, and early
        cancellation.
        """
        if self.state.is_running:
            return

        self._validate_current_config()
        if not self.state.config_valid:
            self.state.run_error = self.state.config_status_msg
            return

        self._cancel_event.clear()
        self._records = []
        self._preview_cells = []
        self._clear_studio_stats_cache()
        self.state.studio_cell_count = 0
        self.state.is_running = True
        self.state.run_error = ""
        self.state.cell_items = []
        self.state.selected_cell_idx = 0
        self.state.studio_view_mode = "final"
        self.state.progress_pct = 0.0
        self.state.progress_text = "Starting generation..."
        self.state.flush()

        loop = asyncio.get_running_loop()

        def _update_progress_on_loop(
            cell_idx: int,
            num_cells: int,
            it: int,
            it_max: int,
            f_val: float,
            d_norm: float,
        ) -> None:
            pct = (
                (cell_idx + (it / max(it_max, 1))) / max(num_cells, 1)
            ) * 100.0
            self.state.progress_pct = min(99.0, round(pct, 1))
            self.state.progress_text = (
                f"Cell {cell_idx + 1}/{num_cells} | "
                f"Iter {it}/{it_max} | f={f_val:.3e} | ||d||={d_norm:.3e}"
            )
            self.state.flush()

        def _progress_cb(
            cell_idx: int,
            num_cells: int,
            it: int,
            it_max: int,
            f_val: float,
            d_norm: float,
        ) -> bool | None:
            if self._cancel_event.is_set():
                return False
            now = time.monotonic()
            if it == 1 or (now - self._last_ui_refresh) >= 0.15:
                self._last_ui_refresh = now
                loop.call_soon_threadsafe(
                    _update_progress_on_loop,
                    cell_idx,
                    num_cells,
                    it,
                    it_max,
                    f_val,
                    d_norm,
                )
            return True

        def _on_cell_done_on_loop(rec: CellGenerationRecord) -> None:
            self._records.append(rec)
            self.state.cell_items = [
                {
                    "index": r.index,
                    "label": f"Cell {r.index} (seed {r.seed})",
                    "status": r.optimisation_result.status,
                }
                for r in self._records
            ]
            # Automatically display the first finished cell right away,
            # and keep user selection intact for subsequent cells.
            if len(self._records) == 1:
                self.state.selected_cell_idx = 0
                self.refresh_studio_view()
            self.state.flush()

        def _cell_done_cb(rec: CellGenerationRecord) -> None:
            loop.call_soon_threadsafe(_on_cell_done_on_loop, rec)

        try:
            records = await asyncio.to_thread(
                run_generation_in_memory,
                self.state.yaml_text,
                self.state.custom_shape_filename,
                self.state.custom_shape_code,
                _progress_cb,
                _cell_done_cb,
            )
            self._records = records
            self.state.studio_cell_count = len(records)
            if len(records) <= 1:
                self.state.studio_stats_scope = "cell"
            self.state.cell_items = [
                {
                    "index": r.index,
                    "label": f"Cell {r.index} (seed {r.seed})",
                    "status": r.optimisation_result.status,
                }
                for r in records
            ]
            if self._cancel_event.is_set():
                self.state.progress_text = (
                    f"Cancelled ({len(records)} cell(s) captured)."
                )
            else:
                self.state.progress_pct = 100.0
                total_t = sum(r.elapsed_seconds for r in records)
                self.state.progress_text = (
                    f"Completed {len(records)} cell(s) in {total_t:.2f}s"
                )
            self.refresh_studio_view()
            if self.state.studio_subtab == "metrics":
                self.refresh_studio_statistics()
        except Exception as exc:
            self.state.run_error = f"Generation failed: {exc}"
            self.state.progress_text = "Error"
        finally:
            self.state.is_running = False
            self.state.flush()

    def cancel_optimisation(self) -> None:
        """
        Signal the running background optimization worker to stop cleanly.

        Sets an internal threading event checked at the start of each NM-SPG
        iteration; completed cells remain accessible in Generate Studio.
        """
        if self.state.is_running:
            self._cancel_event.set()
            self.state.progress_text = "Cancelling after current iteration..."

    # ------------------------------------------------------------------
    # Studio Exports (via Trame RPC triggers -> utils.download)
    # ------------------------------------------------------------------

    @trigger("export_studio_cell")
    def export_studio_cell(self, cell_idx: int, fmt: str) -> bytes:
        """
        Return downloadable bytes for the selected Generate Studio cell.

        Parameters
        ----------
        cell_idx : int
            Zero-based cell index within the active batch.
        fmt : str
            Target export extension (e.g. ``'png'``, ``'pdf'``, ``'json'``,
            ``'yaml'``, ``'npz'``, ``'vtk'``, ``'vtu'``, ``'stl'``).

        Returns
        -------
        bytes
            Serialized file or rendered image payload (empty bytes if unavailable).
        """
        idx = int(cell_idx)
        cell: Cell | None = None
        if self._records and 0 <= idx < len(self._records):
            rec = self._records[idx]
            cell = (
                rec.initial_cell
                if self.state.studio_view_mode == "initial"
                else rec.final_cell
            )
        elif self._preview_cells and 0 <= idx < len(self._preview_cells):
            cell = self._preview_cells[idx]

        if cell is None:
            return b""
        thickness: float | None = None
        if cell.dimension == 2 and self.state.dimension_mode == "3D":
            thickness = self._parse_extrude_thickness(
                self.state.studio_extrude_thickness or 1.0
            )
        studio_style = self._current_plot_style()
        if cell.dimension == 3 or self.state.dimension_mode == "3D":
            bg_3d, fg_3d = self._resolve_3d_colors(
                self.state.studio_bg_3d, studio_style.get("foreground", 235)
            )
            studio_style = {**studio_style, "background": bg_3d, "foreground": fg_3d}
        data, _ = export_cell_bytes(
            cell,
            fmt,
            plot_kwargs=studio_style,
            extrude_thickness=thickness,
            show_matrix=bool(self.state.studio_matrix_3d),
            matrix_opacity=float(
                self.state.studio_matrix_opacity_3d
                if self.state.studio_matrix_opacity_3d is not None
                else 1.0
            ),
            clip_to_bounds=bool(self.state.studio_clip_3d),
            slice_axis=str(self.state.studio_slice_axis_3d or "off"),
            slice_position=float(
                self.state.studio_slice_pos_3d
                if self.state.studio_slice_pos_3d is not None
                else 0.5
            ),
            slice_mode=str(self.state.studio_slice_mode_3d or "cutaway"),
        )
        return data

    @trigger("export_studio_zip")
    def export_studio_zip(self) -> bytes:
        """
        Package the active YAML config, all generated cells, and plots into a ZIP archive.

        Returns
        -------
        bytes
            ZIP archive payload (empty bytes if no optimization records exist).
        """
        if not self._records:
            return b""
        summary = self.state.config_summary or {}
        formats = summary.get("formats") or ["png", "json"]
        if not formats:
            formats = ["png", "json"]
        return export_batch_zip_bytes(
            self._records,
            self.state.yaml_text,
            formats=list(formats),
            bundle=bool(summary.get("bundle", False)),
            save_initial=bool(summary.get("save_initial", False)),
            save_convergence_plot=bool(
                summary.get("save_convergence_plot", False)
            ),
            color_mode=str(summary.get("color_mode", "rgb")),
            plot_kwargs=self._current_plot_style(),
        )

    @trigger("export_studio_stats")
    def export_studio_stats(self, fmt: str) -> bytes:
        """Export Studio single-cell or combined statistics in ``json``, ``csv``, ``png``, or ``pdf``."""
        cells, _, _, _, periodic_hint, source_tag = self._studio_cells_source()
        if not cells:
            return b""
        scope = str(self.state.studio_stats_scope or "cell")
        if len(cells) <= 1 and scope == "combined":
            scope = "cell"
        periodic_opt, n_bins = self._resolve_stats_options(
            str(self.state.studio_stats_boundary or "auto"),
            self.state.studio_stats_bins,
            periodic_hint,
        )
        if scope == "combined":
            key = ("combined", source_tag, len(cells), periodic_opt, n_bins)
            if key not in self._studio_batch_stats_cache:
                self.refresh_studio_statistics()
            cached = self._studio_batch_stats_cache.get(key)
            if cached is None:
                return b""
            data, _ = export_statistics_bytes(cached[0], fmt)
            return data

        idx = int(self.state.selected_cell_idx or 0)
        if idx < 0 or idx >= len(cells):
            idx = 0
        key = ("cell", source_tag, idx, periodic_opt, n_bins)
        if key not in self._studio_cell_stats_cache:
            self.refresh_studio_statistics()
        cached_c = self._studio_cell_stats_cache.get(key)
        if cached_c is None:
            return b""
        data, _ = export_statistics_bytes(cached_c[0], fmt, cell=cells[idx])
        return data

    @trigger("export_inspector_stats")
    def export_inspector_stats(self, fmt: str) -> bytes:
        """Export Cell Inspector single-cell or combined statistics."""
        cells, _, _, _, periodic_hint, source_tag = self._inspector_cells_source()
        if not cells:
            return b""
        scope = str(self.state.inspector_stats_scope or "cell")
        if len(cells) <= 1 and scope == "combined":
            scope = "cell"
        periodic_opt, n_bins = self._resolve_stats_options(
            str(self.state.inspector_stats_boundary or "auto"),
            self.state.inspector_stats_bins,
            periodic_hint,
        )
        if scope == "combined":
            key = ("combined", source_tag, len(cells), periodic_opt, n_bins)
            if key not in self._inspector_batch_stats_cache:
                self.refresh_inspector_statistics()
            cached = self._inspector_batch_stats_cache.get(key)
            if cached is None:
                return b""
            data, _ = export_statistics_bytes(cached[0], fmt)
            return data

        pos = int(self.state.inspector_selected_cell_idx or 0)
        if pos < 0 or pos >= len(cells):
            pos = 0
        key = ("cell", source_tag, pos, periodic_opt, n_bins)
        if key not in self._inspector_cell_stats_cache:
            self.refresh_inspector_statistics()
        cached_c = self._inspector_cell_stats_cache.get(key)
        if cached_c is None:
            return b""
        data, _ = export_statistics_bytes(cached_c[0], fmt, cell=cells[pos])
        return data

    @trigger("export_batch_stats")
    def export_batch_stats(self, fmt: str) -> bytes:
        """Export evaluated Batch Statistics in ``json``, ``csv``, ``png``, or ``pdf``."""
        if self._batch_stats_obj is None:
            return b""
        data, _ = export_statistics_bytes(
            self._batch_stats_obj, fmt, cell=self._batch_stats_cell
        )
        return data

    @trigger("export_studio_stat_figure")
    def export_studio_stat_figure(self, plot_key: str, fmt: str) -> bytes:
        """Export one Generate Studio statistical figure in ``png``, ``pdf``, or ``svg``."""
        return self._export_single_stat_figure("studio", plot_key, fmt)

    @trigger("export_inspector_stat_figure")
    def export_inspector_stat_figure(self, plot_key: str, fmt: str) -> bytes:
        """Export one Cell Inspector statistical figure in ``png``, ``pdf``, or ``svg``."""
        return self._export_single_stat_figure("inspector", plot_key, fmt)

    @trigger("export_batch_stat_figure")
    def export_batch_stat_figure(self, plot_key: str, fmt: str) -> bytes:
        """Export one Batch Statistics figure in ``png``, ``pdf``, or ``svg``."""
        return self._export_single_stat_figure("batch", plot_key, fmt)

    # ------------------------------------------------------------------
    # Cell Inspector Logic
    # ------------------------------------------------------------------

    @change("inspector_custom_upload")
    def _on_inspector_custom_uploaded(
        self, inspector_custom_upload: Any, **_kwargs: Any
    ) -> None:
        cf = _unwrap_client_file(inspector_custom_upload)
        if cf is None:
            return
        try:
            self.state.inspector_custom_filename = (
                cf.name or "custom_shapes.py"
            )
            self.state.inspector_custom_code = cf.content.decode("utf-8")
            self.state.inspector_error = ""
            self.state.available_shapes = sorted(
                ShapeRegistry.available_shapes(dim=2)
            )
            self.state.available_shapes_3d = sorted(
                ShapeRegistry.available_shapes(dim=3)
            )
        except Exception as exc:
            self.state.inspector_error = (
                f"Failed to read custom shape file: {exc}"
            )
        finally:
            self.state.inspector_custom_upload = None

    def _apply_inspector_entries(
        self, entries: list[dict[str, Any]], filename: str
    ) -> None:
        """Populate Cell Inspector state from loaded cell/batch entries."""
        self._inspector_cells = entries
        self._inspector_cell = entries[0]["cell"]
        self._clear_inspector_stats_cache()
        self.state.inspector_cell_count = len(entries)
        if len(entries) <= 1:
            self.state.inspector_stats_scope = "cell"
        self.state.inspector_cell_items = [
            {
                "title": (
                    f"Cell {e['index']}"
                    + (f" (seed {e['seed']})" if e.get("seed") is not None else "")
                    + (f" [{e['status']}]" if e.get("status") else "")
                ),
                "value": pos,
            }
            for pos, e in enumerate(entries)
        ]
        self.state.inspector_selected_cell_idx = 0
        self.state.inspector_filename = filename
        self.state.inspector_error = ""
        self.state.has_inspector_cell = True
        self.refresh_inspector_view()
        if self.state.inspector_subtab == "metrics":
            self.refresh_inspector_statistics()

    @change("inspector_cell_upload")
    def _on_inspector_cell_uploaded(
        self, inspector_cell_upload: Any, **_kwargs: Any
    ) -> None:
        cf = _unwrap_client_file(inspector_cell_upload)
        if cf is None:
            return
        try:
            entries = load_cells_from_bytes(
                cf.name or "cell.json",
                cf.content,
                custom_shape_filename=(
                    self.state.inspector_custom_filename
                    or self.state.custom_shape_filename
                ),
                custom_shape_code=(
                    self.state.inspector_custom_code
                    or self.state.custom_shape_code
                ),
            )
            self._apply_inspector_entries(entries, cf.name or "cell.json")
        except Exception as exc:
            self.state.inspector_error = f"Failed to load cell: {exc}"
        finally:
            self.state.inspector_cell_upload = None

    def load_inspector_from_path(self) -> None:
        """Load a single or multi-cell file directly from a local path (no WS upload)."""
        raw = str(self.state.inspector_file_path or "").strip()
        if not raw:
            self.state.inspector_error = (
                "Enter or browse to a local .json, .jsonl, .yaml, or .pkl file."
            )
            return
        try:
            entries = load_cells_from_path(
                raw,
                custom_shape_filename=(
                    self.state.inspector_custom_filename
                    or self.state.custom_shape_filename
                ),
                custom_shape_code=(
                    self.state.inspector_custom_code
                    or self.state.custom_shape_code
                ),
            )
            self._apply_inspector_entries(entries, Path(raw).name)
        except Exception as exc:
            self.state.inspector_error = f"Failed to load file: {exc}"

    @change("inspector_selected_cell_idx")
    def _on_inspector_cell_selected(
        self, inspector_selected_cell_idx: Any, **_kwargs: Any
    ) -> None:
        if not self._inspector_cells:
            return
        try:
            pos = int(inspector_selected_cell_idx)
        except (TypeError, ValueError):
            return
        if 0 <= pos < len(self._inspector_cells):
            self._inspector_cell = self._inspector_cells[pos]["cell"]
            self.refresh_inspector_view()
            if (
                self.state.inspector_subtab == "metrics"
                and self.state.inspector_stats_scope == "cell"
            ):
                self.refresh_inspector_statistics()

    def _inspector_plot_kwargs(self) -> dict[str, Any]:
        def _parse_color(raw: Any, default: int) -> Any:
            s = str(raw).strip()
            if not s:
                return default
            try:
                return int(s)
            except ValueError:
                return s

        sz = int(self.state.inspector_size or 512)
        return {
            "background": _parse_color(self.state.inspector_bg, 0),
            "foreground": _parse_color(self.state.inspector_fg, 255),
            "size": (sz, sz),
            "dpi": 120,
        }

    def refresh_inspector_view(self, *, reset_camera: bool = True) -> None:
        """
        Re-render the uploaded cell and summary metrics in Cell Inspector.

        Applies active 2D or 3D styling options (background, foreground,
        pixel size, periodic tiling, opacity, extrusion thickness, and
        contact-circle overlays).
        """
        if self._inspector_cell is None:
            self.state.inspector_image_url = ""
            self.state.inspector_metrics = {}
            self.state.has_inspector_cell = False
            self.state.inspector_is_3d = False
            self.state.inspector_is_extruded_2d = False
            return

        style = self._inspector_plot_kwargs()
        if self._inspector_cell.dimension == 3 and self.state.dimension_mode != "3D":
            self.state.dimension_mode = "3D"

        use_3d_view = (
            self._inspector_cell.dimension == 3 or self.state.dimension_mode == "3D"
        )
        if use_3d_view:
            is_extruded = self._inspector_cell.dimension == 2
            thickness: float | None = None
            if is_extruded:
                try:
                    thickness = self._parse_extrude_thickness(
                        self.state.inspector_extrude_thickness
                    )
                    self.state.inspector_error = ""
                except (TypeError, ValueError) as exc:
                    self.state.inspector_error = f"Invalid extrusion thickness: {exc}"
                    return

            self.state.inspector_is_3d = self._inspector_cell.dimension == 3
            self.state.inspector_is_extruded_2d = is_extruded
            if self._inspector_plotter is not None:
                bg_3d, fg_3d = self._resolve_3d_colors(
                    self.state.inspector_bg_3d, style.get("foreground", 235)
                )
                populate_3d_plotter(
                    self._inspector_plotter,
                    self._inspector_cell,
                    periodic_tile=bool(self.state.inspector_periodic_tile_3d),
                    show_domain_box=bool(self.state.inspector_domain_box_3d),
                    show_matrix=bool(self.state.inspector_matrix_3d),
                    matrix_opacity=float(
                        self.state.inspector_matrix_opacity_3d
                        if self.state.inspector_matrix_opacity_3d is not None
                        else 1.0
                    ),
                    clip_to_bounds=bool(self.state.inspector_clip_3d),
                    slice_axis=str(self.state.inspector_slice_axis_3d or "off"),
                    slice_position=float(
                        self.state.inspector_slice_pos_3d
                        if self.state.inspector_slice_pos_3d is not None
                        else 0.5
                    ),
                    slice_mode=str(self.state.inspector_slice_mode_3d or "cutaway"),
                    opacity=float(self.state.inspector_opacity_3d or 1.0),
                    background=bg_3d,
                    foreground=fg_3d,
                    extrude_thickness=thickness,
                )
                self.state.inspector_image_url = ""
                self._push_3d_view(
                    self._inspector_3d_view, reset_camera=reset_camera
                )
            else:
                self.state.inspector_image_url = ""
        else:
            self.state.inspector_is_3d = False
            self.state.inspector_is_extruded_2d = False
            png = render_cell_png_bytes(
                self._inspector_cell,
                mode="final",
                periodic_tile=bool(self.state.inspector_periodic_tile),
                show_contact_circles=bool(self.state.inspector_contact_circles),
                **style,
            )
            self.state.inspector_image_url = bytes_to_data_url(png)

        metrics = compute_cell_metrics(self._inspector_cell)
        if self._inspector_cells:
            try:
                pos = int(self.state.inspector_selected_cell_idx or 0)
            except (TypeError, ValueError):
                pos = 0
            if 0 <= pos < len(self._inspector_cells):
                entry = self._inspector_cells[pos]
                if entry.get("seed") is not None:
                    metrics["seed"] = entry["seed"]
                if entry.get("status"):
                    metrics["status"] = entry["status"]
        self.state.inspector_metrics = metrics
        self.state.has_inspector_cell = True

    @change(
        "inspector_periodic_tile_3d",
        "inspector_extrude_thickness",
    )
    def _on_inspector_geometry_changed(self, **_kwargs: Any) -> None:
        self.refresh_inspector_view(reset_camera=True)

    @change(
        "inspector_periodic_tile",
        "inspector_contact_circles",
        "inspector_domain_box_3d",
        "inspector_matrix_3d",
        "inspector_matrix_opacity_3d",
        "inspector_clip_3d",
        "inspector_slice_axis_3d",
        "inspector_slice_pos_3d",
        "inspector_slice_mode_3d",
        "inspector_bg_3d",
        "inspector_opacity_3d",
        "inspector_bg",
        "inspector_fg",
        "inspector_size",
    )
    def _on_inspector_style_changed(self, **_kwargs: Any) -> None:
        self.refresh_inspector_view(reset_camera=False)

    @trigger("export_inspector_cell")
    def export_inspector_cell(self, fmt: str) -> bytes:
        """
        Return downloadable bytes for the Cell Inspector cell in the requested format.

        Parameters
        ----------
        fmt : str
            Target export extension (e.g. ``'png'``, ``'pdf'``, ``'json'``,
            ``'yaml'``, ``'npz'``, ``'vtk'``, ``'vtu'``, ``'stl'``).

        Returns
        -------
        bytes
            Serialized cell or rendered image bytes (empty bytes if no cell is loaded).
        """
        if self._inspector_cell is None:
            return b""
        thickness: float | None = None
        if self._inspector_cell.dimension == 2 and self.state.dimension_mode == "3D":
            thickness = self._parse_extrude_thickness(
                self.state.inspector_extrude_thickness or 1.0
            )
        insp_style = self._inspector_plot_kwargs()
        if self._inspector_cell.dimension == 3 or self.state.dimension_mode == "3D":
            bg_3d, fg_3d = self._resolve_3d_colors(
                self.state.inspector_bg_3d, insp_style.get("foreground", 235)
            )
            insp_style = {**insp_style, "background": bg_3d, "foreground": fg_3d}
        data, _ = export_cell_bytes(
            self._inspector_cell,
            fmt,
            plot_kwargs=insp_style,
            extrude_thickness=thickness,
            show_matrix=bool(self.state.inspector_matrix_3d),
            matrix_opacity=float(
                self.state.inspector_matrix_opacity_3d
                if self.state.inspector_matrix_opacity_3d is not None
                else 1.0
            ),
            clip_to_bounds=bool(self.state.inspector_clip_3d),
            slice_axis=str(self.state.inspector_slice_axis_3d or "off"),
            slice_position=float(
                self.state.inspector_slice_pos_3d
                if self.state.inspector_slice_pos_3d is not None
                else 0.5
            ),
            slice_mode=str(self.state.inspector_slice_mode_3d or "cutaway"),
        )
        return data

    # ------------------------------------------------------------------
    # Vuetify 3 Layout Builders
    # ------------------------------------------------------------------

    @staticmethod
    def _external_link_btn(
        label: str,
        *,
        href: Any,
        prepend_icon: str,
        variant: str = "text",
        size: str | None = None,
    ) -> None:
        """Render a Vuetify button opening an external URL safely in a new tab."""
        kwargs: dict[str, Any] = {
            "href": href,
            "target": "_blank",
            "rel": "noopener noreferrer",
            "__properties": ["target", "rel"],
            "prepend_icon": prepend_icon,
            "variant": variant,
        }
        if size is not None:
            kwargs["size"] = size
        v3.VBtn(label, **kwargs)

    def _build_ui(self) -> SinglePageLayout:
        with SinglePageLayout(self.server, theme=("ui_theme", "dark")) as layout:
            if layout.icon in layout.toolbar.children:
                layout.toolbar.children.remove(layout.icon)
            layout.title.clear()
            layout.title.classes = "ml-4 mr-4"
            layout.title.style = "flex: 0 0 auto;"
            with layout.title:
                html.Span(
                    "Kanam",
                    style="cursor: pointer;",
                    title="Go to Home",
                    click="active_page = 'home'",
                )

            with layout.toolbar:
                with v3.VTabs(
                    model_value=("active_page === 'home' ? null : active_page",),
                    update_modelValue="active_page = ($event || active_page)",
                    mandatory=False,
                    color="primary",
                ):
                    v3.VTab(
                        "Generator",
                        value="studio",
                        prepend_icon="mdi-shape-plus-outline",
                    )
                    v3.VTab(
                        "Inspector",
                        value="inspector",
                        prepend_icon="mdi-eye-outline",
                    )
                    v3.VTab(
                        "Exporter",
                        value="export",
                        prepend_icon="mdi-export-variant",
                    )

                v3.VSpacer()

                with v3.VBtnToggle(
                    v_model=("dimension_mode", "2D"),
                    mandatory=True,
                    density="compact",
                    variant="outlined",
                    color="primary",
                    classes="mr-2",
                ):
                    v3.VBtn("2D", value="2D", size="small")
                    v3.VBtn("3D (PyVista)", value="3D", size="small")

                v3.VBtn(
                    icon=("ui_theme === 'dark' ? 'mdi-weather-sunny' : 'mdi-weather-night'",),
                    size="small",
                    variant="text",
                    classes="mr-1",
                    title=("ui_theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'",),
                    click="ui_theme = (ui_theme === 'dark' ? 'light' : 'dark')",
                )

                self._external_link_btn(
                    "Docs",
                    href=("docs_url",),
                    prepend_icon="mdi-book-open-variant",
                    size="small",
                )
                self._external_link_btn(
                    "GitHub",
                    href=("repo_url",),
                    prepend_icon="mdi-github",
                    size="small",
                )

            with layout.content:
                client.Style(
                    """
                    .v-theme--light .v-main {
                      background-color: #fafafa !important;
                    }
                    .v-theme--dark .v-main {
                      background-color: #0b1120 !important;
                    }
                    .v-theme--light .v-app-bar {
                      background-color: #ffffff !important;
                      border-bottom: 1px solid #e5e7eb !important;
                      box-shadow: none !important;
                    }
                    .v-theme--dark .v-app-bar {
                      background-color: #111827 !important;
                      border-bottom: 1px solid #1f2937 !important;
                      box-shadow: none !important;
                    }
                    .v-theme--light .kanam-surface,
                    .v-theme--light .kanam-preset-card {
                      background-color: #ffffff !important;
                      border: 1px solid #e5e7eb !important;
                      border-radius: 10px !important;
                      box-shadow: none !important;
                    }
                    .v-theme--dark .kanam-surface,
                    .v-theme--dark .kanam-preset-card {
                      background-color: #111827 !important;
                      border: 1px solid #1f2937 !important;
                      border-radius: 10px !important;
                      box-shadow: none !important;
                    }
                    .kanam-preset-card {
                      transition: border-color 0.15s ease, transform 0.15s ease;
                    }
                    .v-theme--light .kanam-preset-card:hover {
                      border-color: #cbd5e1 !important;
                    }
                    .v-theme--dark .kanam-preset-card:hover {
                      border-color: #334155 !important;
                    }
                    .v-theme--light .kanam-section-sep {
                      border-top: 1px solid #f1f5f9 !important;
                    }
                    .v-theme--dark .kanam-section-sep {
                      border-top: 1px solid #1f2937 !important;
                    }
                    .v-theme--light .kanam-phase-box {
                      background-color: #fafafa !important;
                      border-color: #e5e7eb !important;
                    }
                    .v-theme--dark .kanam-phase-box {
                      background-color: #1e293b !important;
                      border-color: #334155 !important;
                    }
                    .v-theme--light .kanam-code-block {
                      background-color: #f1f5f9 !important;
                      color: #0f172a !important;
                    }
                    .v-theme--dark .kanam-code-block {
                      background-color: #1e293b !important;
                      color: #e2e8f0 !important;
                    }
                    .v-theme--light .sf-viewport-canvas {
                      background-color: #ffffff;
                    }
                    .v-theme--dark .sf-viewport-canvas {
                      background-color: #0f172a;
                    }
                    .kanam-split-layout {
                      display: flex;
                      align-items: stretch;
                      gap: 0;
                      width: 100%;
                    }
                    .kanam-split-left {
                      flex: 0 0 42%;
                      max-width: 540px;
                      min-width: 340px;
                    }
                    .kanam-split-left-inspector {
                      flex: 0 0 34%;
                      max-width: 440px;
                      min-width: 300px;
                    }
                    .kanam-split-right {
                      flex: 1 1 0%;
                      min-width: 0;
                      display: flex;
                      flex-direction: column;
                      min-height: calc(100vh - 136px);
                    }
                    .kanam-viewport-host {
                      flex: 1 1 auto;
                      display: flex;
                      flex-direction: column;
                      min-height: 0;
                    }
                    .kanam-split-divider {
                      position: relative;
                      flex: 0 0 24px;
                      display: flex;
                      align-items: flex-start;
                      justify-content: center;
                    }
                    .kanam-split-divider::before {
                      content: "";
                      position: absolute;
                      top: 0;
                      bottom: 0;
                      left: 50%;
                      width: 1px;
                      transition: background-color 0.15s ease;
                    }
                    .v-theme--light .kanam-split-divider::before {
                      background-color: #e5e7eb;
                    }
                    .v-theme--dark .kanam-split-divider::before {
                      background-color: #334155;
                    }
                    .v-theme--light .kanam-split-divider:hover::before {
                      background-color: #94a3b8;
                    }
                    .v-theme--dark .kanam-split-divider:hover::before {
                      background-color: #64748b;
                    }
                    .kanam-split-toggle-btn {
                      position: sticky !important;
                      top: 46vh;
                      z-index: 2;
                      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
                    }
                    .v-theme--light .kanam-split-toggle-btn {
                      background-color: #ffffff !important;
                      border-color: #e5e7eb !important;
                    }
                    .v-theme--dark .kanam-split-toggle-btn {
                      background-color: #1e293b !important;
                      border-color: #334155 !important;
                    }
                    @media (max-width: 959px) {
                      .kanam-split-layout {
                        flex-direction: column;
                      }
                      .kanam-split-left,
                      .kanam-split-left-inspector {
                        flex: 1 1 auto;
                        max-width: 100%;
                        min-width: 0;
                      }
                      .kanam-split-right {
                        min-height: 0;
                      }
                      .kanam-split-divider {
                        flex: 0 0 auto;
                        width: 100%;
                        height: 28px;
                        align-items: center;
                      }
                      .kanam-split-divider::before {
                        top: 50%;
                        bottom: auto;
                        left: 0;
                        right: 0;
                        width: 100%;
                        height: 1px;
                      }
                      .kanam-split-toggle-btn {
                        position: relative !important;
                        top: auto;
                      }
                    }
                    .sf-viewport-maximized {
                      position: fixed !important;
                      top: 0 !important;
                      left: 0 !important;
                      right: 0 !important;
                      bottom: 0 !important;
                      width: 100vw !important;
                      height: 100vh !important;
                      z-index: 3000 !important;
                      margin: 0 !important;
                      border-radius: 0 !important;
                      display: flex !important;
                      flex-direction: column !important;
                      overflow-y: auto !important;
                    }
                    .v-theme--light .sf-viewport-maximized {
                      background-color: #ffffff !important;
                    }
                    .v-theme--dark .sf-viewport-maximized {
                      background-color: #0f172a !important;
                    }
                    """
                )
                with v3.VContainer(fluid=True, classes="pa-4 pa-md-6"):
                    self._build_home_page()
                    self._build_studio_page()
                    self._build_inspector_page()
                    self._build_export_page()

            return layout

    def _build_home_page(self) -> None:
        with v3.VContainer(
            v_show="active_page === 'home'",
            style="max-width: 1040px;",
            classes="pa-0",
        ):
            # Minimalist centered hero
            with html.Div(
                classes="text-center py-8 py-md-10 mb-6",
                style="max-width: 680px; margin: 0 auto;",
            ):
                html.Div(
                    "Kanam",
                    classes="text-h3 font-weight-light mb-2",
                    style="letter-spacing: -0.02em;",
                )
                html.Div(
                    "2D and 3D Representative Volume Element generation, visualisation, and export.",
                    classes="text-body-1 text-medium-emphasis mb-6",
                )
                with html.Div(classes="d-flex flex-wrap justify-center ga-3"):
                    v3.VBtn(
                        "Open Generator",
                        color="primary",
                        variant="flat",
                        rounded="pill",
                        size="large",
                        prepend_icon="mdi-play",
                        click="active_page = 'studio'",
                    )
                    v3.VBtn(
                        "Inspect Saved Cell",
                        variant="outlined",
                        rounded="pill",
                        size="large",
                        prepend_icon="mdi-eye-outline",
                        click="active_page = 'inspector'",
                    )
                    self._external_link_btn(
                        "Read Documentation",
                        href=("docs_url",),
                        prepend_icon="mdi-open-in-new",
                    )

            # Quiet borderless workflow strip
            with v3.VRow(classes="pt-4 kanam-section-sep"):
                features = [
                    (
                        "mdi-scatter-plot",
                        "Generation",
                        "2D/3D configs with scipy.stats distributions, custom @register_shape plugins, periodicity, and NM-SPG relaxation.",
                        "studio",
                        "Open Generator",
                    ),
                    (
                        "mdi-grid",
                        "Visualisation",
                        "Initial vs. final packings, 2x2 / 2x2x2 periodic tiling, contact circles, convergence curves, and 2D-to-3D extrusion.",
                        "inspector",
                        "Open Inspector",
                    ),
                    (
                        "mdi-export",
                        "Export",
                        "Reproducible YAML configs, PNG/PDF plots, JSON/YAML/NPZ geometry, 3D VTK/VTU/STL meshes, and multi-cell ZIPs.",
                        "export",
                        "Open Exporter",
                    ),
                ]
                for icon, title, desc, target_page, btn_label in features:
                    with v3.VCol(cols="12", md="4"):
                        with html.Div(classes="pa-2"):
                            with html.Div(classes="d-flex align-center ga-2 mb-1"):
                                v3.VIcon(icon, size="small", color="primary")
                                html.Span(
                                    title,
                                    classes="text-subtitle-2 font-weight-bold",
                                )
                            html.Div(
                                desc,
                                classes="text-caption text-medium-emphasis mb-2",
                            )
                            v3.VBtn(
                                btn_label,
                                variant="text",
                                size="x-small",
                                color="primary",
                                classes="px-0",
                                click=f"active_page = '{target_page}'",
                            )

    def _build_studio_page(self) -> None:
        with v3.VContainer(
            v_show="active_page === 'studio'", fluid=True, classes="pa-0"
        ):
            with html.Div(classes="kanam-split-layout"):
                # ---------------- LEFT COLUMN: Widget / YAML Config & Solver Controls ----------------
                with html.Div(
                    v_show="!studio_sidebar_collapsed",
                    classes="kanam-split-left",
                ):
                    build_studio_config_panel(self)

                # ---------------- VERTICAL SEPARATOR WITH < / > TOGGLE ----------------
                with html.Div(classes="kanam-split-divider"):
                    v3.VBtn(
                        icon=(
                            "studio_sidebar_collapsed ? 'mdi-chevron-right' : 'mdi-chevron-left'",
                        ),
                        size="x-small",
                        variant="outlined",
                        color="secondary",
                        classes="kanam-split-toggle-btn",
                        title=(
                            "studio_sidebar_collapsed ? 'Show configuration' : 'Hide configuration'",
                        ),
                        click="studio_sidebar_collapsed = !studio_sidebar_collapsed",
                    )

                # ---------------- RIGHT COLUMN: Multi-Cell Viewer & Export ----------------
                with html.Div(classes="kanam-split-right"):
                    # Viewer tabs + compact cell dropdown + top-right export controls
                    with html.Div(classes="d-flex flex-wrap align-center justify-space-between ga-2 mb-2"):
                        with v3.VTabs(
                            v_model=("studio_subtab", "viewport"),
                            density="compact",
                            color="primary",
                        ):
                            v3.VTab("Cell View", value="viewport")
                            v3.VTab(
                                "Metrics",
                                value="metrics",
                                disabled=("!has_studio_result",),
                            )
                            v3.VTab(
                                "Convergence",
                                value="convergence",
                                disabled=("!has_records",),
                            )
                        with html.Div(classes="d-flex flex-wrap align-center ga-2"):
                            v3.VSelect(
                                v_if="cell_items.length > 0",
                                v_model=("selected_cell_idx", 0),
                                items=("cell_items", []),
                                item_title="label",
                                item_value="index",
                                density="compact",
                                variant="outlined",
                                hide_details=True,
                                style="min-width: 165px; max-width: 210px;",
                            )
                            self._build_export_bar(
                                disabled_expr="!has_studio_result",
                                trigger_name="export_studio_cell",
                                filename_prefix_js="'cell_' + selected_cell_idx",
                                pass_index=True,
                                is_3d_expr="dimension_mode === '3D'",
                                show_zip=True,
                            )

                    with html.Div(
                        v_show="studio_subtab === 'viewport'",
                        classes="kanam-viewport-host",
                    ):
                        with html.Div(
                            v_show="dimension_mode === '2D'",
                            classes="kanam-viewport-host",
                        ):
                            build_2d_viewport(
                                image_state_key="studio_image_url",
                                mode_state_key="studio_view_mode",
                                has_initial_key="has_initial",
                                tile_state_key="studio_periodic_tile",
                                circles_state_key="studio_contact_circles",
                                fullscreen_state_key="studio_fullscreen",
                                on_render_refresh=self.refresh_studio_view,
                            )
                        with html.Div(
                            v_show="dimension_mode === '3D'",
                            classes="kanam-viewport-host",
                        ):
                            self._studio_3d_view = build_3d_viewport(
                                plotter=self._studio_plotter,
                                mode_state_key="studio_view_mode",
                                has_initial_key="has_initial",
                                tile_state_key="studio_periodic_tile_3d",
                                box_state_key="studio_domain_box_3d",
                                matrix_state_key="studio_matrix_3d",
                                matrix_opacity_state_key="studio_matrix_opacity_3d",
                                clip_state_key="studio_clip_3d",
                                slice_axis_state_key="studio_slice_axis_3d",
                                slice_pos_state_key="studio_slice_pos_3d",
                                slice_mode_state_key="studio_slice_mode_3d",
                                bg_state_key="studio_bg_3d",
                                opacity_state_key="studio_opacity_3d",
                                fullscreen_state_key="studio_fullscreen",
                                has_scene_key="has_studio_3d",
                                extrude_thickness_key="studio_extrude_thickness",
                                is_extruded_key="studio_is_extruded_2d",
                                on_render_refresh=self.refresh_studio_view,
                            )

                    with html.Div(v_show="studio_subtab === 'convergence'"):
                        with v3.VCard(variant="outlined", classes="mb-3 kanam-surface"):
                            with v3.VCardText(
                                classes="d-flex align-center justify-center pa-4 sf-viewport-canvas",
                                style="min-height: 440px;",
                            ):
                                html.Img(
                                    v_if="convergence_image_url",
                                    src=("convergence_image_url",),
                                    style="max-width: 100%; max-height: 500px; object-fit: contain;",
                                )

                    with html.Div(v_show="studio_subtab === 'metrics'"):
                        self._build_statistics_panel(
                            prefix="studio",
                            metrics_key="studio_metrics",
                            has_solver_key="has_records",
                            refresh_cb=self.refresh_studio_statistics,
                            select_cell_cb=self.select_studio_cell_from_stats,
                        )

    def _build_inspector_page(self) -> None:
        with v3.VContainer(
            v_show="active_page === 'inspector'", fluid=True, classes="pa-0"
        ):
            with html.Div(classes="kanam-split-layout"):
                with html.Div(
                    v_show="!inspector_sidebar_collapsed",
                    classes="kanam-split-left-inspector",
                ):
                    with v3.VCard(variant="outlined", classes="mb-3 kanam-surface"):
                        v3.VCardTitle(
                            "Load Saved Cell",
                            classes="text-subtitle-1 font-weight-medium py-3 px-4",
                        )
                        v3.VDivider()
                        with v3.VCardText(classes="pa-4"):
                            v3.VFileInput(
                                v_model=("inspector_cell_upload", None),
                                label="Upload Cell (.json, .jsonl, .yaml, .pkl)",
                                accept=".json,.jsonl,.yaml,.yml,.pkl,.pickle",
                                variant="outlined",
                                density="compact",
                                prepend_icon="",
                                prepend_inner_icon="mdi-file-upload-outline",
                                classes="mb-3",
                                hide_details=True,
                            )
                            v3.VTextField(
                                v_model=("inspector_file_path", ""),
                                label="Or Load Local File Path (.json, .jsonl, .yaml, .pkl)",
                                placeholder="/path/to/batch.jsonl or cell.json",
                                variant="outlined",
                                density="compact",
                                prepend_inner_icon="mdi-file-outline",
                                classes="mb-2",
                                hide_details=True,
                                keyup_enter=self.load_inspector_from_path,
                            )
                            with html.Div(classes="d-flex ga-2 mb-2"):
                                v3.VBtn(
                                    "Browse...",
                                    size="small",
                                    variant="tonal",
                                    color="primary",
                                    prepend_icon="mdi-folder-open-outline",
                                    click=(self.open_file_browser, "['inspector']"),
                                )
                                v3.VBtn(
                                    "Load File",
                                    size="small",
                                    variant="text",
                                    color="primary",
                                    prepend_icon="mdi-upload",
                                    disabled=("!inspector_file_path",),
                                    click=self.load_inspector_from_path,
                                )

                            # Quiet optional custom shape uploader toggle
                            with html.Div(classes="mt-2 pt-2 kanam-section-sep"):
                                v3.VBtn(
                                    "{{ inspector_show_custom_shapes ? 'Hide Custom Shapes (.py)' : '+ Custom Shapes (.py)' }}",
                                    size="small",
                                    variant="text",
                                    color="secondary",
                                    prepend_icon="mdi-code-braces",
                                    click="inspector_show_custom_shapes = !inspector_show_custom_shapes",
                                )
                                with html.Div(v_show="inspector_show_custom_shapes", classes="mt-2"):
                                    v3.VFileInput(
                                        v_model=("inspector_custom_upload", None),
                                        label="Optional: Custom Shapes (.py)",
                                        accept=".py",
                                        variant="outlined",
                                        density="compact",
                                        prepend_icon="",
                                        prepend_inner_icon="mdi-code-braces",
                                        hide_details=True,
                                    )

                            v3.VAlert(
                                v_if="inspector_filename",
                                type="info",
                                variant="tonal",
                                density="compact",
                                text=("'Loaded: ' + inspector_filename",),
                                classes="mt-3",
                            )
                            v3.VAlert(
                                v_if="inspector_error",
                                type="error",
                                variant="tonal",
                                density="compact",
                                text=("inspector_error",),
                                classes="mt-2",
                            )

                    self._build_metrics_card(
                        metrics_key="inspector_metrics",
                        has_solver_key="false",
                    )

                with html.Div(classes="kanam-split-divider"):
                    v3.VBtn(
                        icon=(
                            "inspector_sidebar_collapsed ? 'mdi-chevron-right' : 'mdi-chevron-left'",
                        ),
                        size="x-small",
                        variant="outlined",
                        color="secondary",
                        classes="kanam-split-toggle-btn",
                        title=(
                            "inspector_sidebar_collapsed ? 'Show panel' : 'Hide panel'",
                        ),
                        click="inspector_sidebar_collapsed = !inspector_sidebar_collapsed",
                    )

                with html.Div(classes="kanam-split-right"):
                    with html.Div(classes="d-flex flex-wrap align-center justify-space-between ga-2 mb-2"):
                        with v3.VTabs(
                            v_model=("inspector_subtab", "viewport"),
                            density="compact",
                            color="primary",
                        ):
                            v3.VTab("Cell View", value="viewport")
                            v3.VTab(
                                "Metrics",
                                value="metrics",
                                disabled=("!has_inspector_cell",),
                            )
                        with html.Div(classes="d-flex flex-wrap align-center ga-2"):
                            v3.VChip(
                                "{{ inspector_filename }}",
                                v_if="inspector_sidebar_collapsed && inspector_filename",
                                size="small",
                                variant="tonal",
                                color="info",
                            )
                            v3.VSelect(
                                v_if="inspector_cell_items.length > 1",
                                v_model=("inspector_selected_cell_idx", 0),
                                items=("inspector_cell_items", []),
                                item_title="title",
                                item_value="value",
                                label="Select Cell in Batch",
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                                style="min-width: 175px; max-width: 230px;",
                            )
                            with v3.VMenu(
                                v_if="dimension_mode === '2D'",
                                location="bottom end",
                                close_on_content_click=False,
                            ):
                                with v3.Template(v_slot_activator="{ props }"):
                                    v3.VBtn(
                                        "Styling",
                                        size="small",
                                        variant="text",
                                        prepend_icon="mdi-palette-outline",
                                        append_icon="mdi-chevron-down",
                                        v_bind="props",
                                    )
                                with v3.VCard(min_width="250", classes="pa-3"):
                                    html.Div(
                                        "2D Plot Styling",
                                        classes="text-caption font-weight-bold mb-2",
                                    )
                                    v3.VTextField(
                                        v_model=("inspector_bg", "0"),
                                        label="Background",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                        classes="mb-2",
                                    )
                                    v3.VTextField(
                                        v_model=("inspector_fg", "255"),
                                        label="Foreground",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                        classes="mb-2",
                                    )
                                    v3.VTextField(
                                        v_model=("inspector_size", 512),
                                        label="Size (px)",
                                        type="number",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )
                            self._build_export_bar(
                                disabled_expr="!has_inspector_cell",
                                trigger_name="export_inspector_cell",
                                filename_prefix_js="'inspected_cell'",
                                pass_index=False,
                                is_3d_expr="inspector_is_3d || inspector_is_extruded_2d",
                                show_zip=False,
                            )

                    with html.Div(
                        v_show="inspector_subtab === 'viewport'",
                        classes="kanam-viewport-host",
                    ):
                        with html.Div(
                            v_show="dimension_mode === '2D'",
                            classes="kanam-viewport-host",
                        ):
                            build_2d_viewport(
                                image_state_key="inspector_image_url",
                                tile_state_key="inspector_periodic_tile",
                                circles_state_key="inspector_contact_circles",
                                fullscreen_state_key="inspector_fullscreen",
                                empty_message="Upload a saved .json, .jsonl, .yaml, or .pkl cell file on the left to inspect and re-export it.",
                                on_render_refresh=self.refresh_inspector_view,
                            )

                        with html.Div(
                            v_show="dimension_mode === '3D'",
                            classes="kanam-viewport-host",
                        ):
                            self._inspector_3d_view = build_3d_viewport(
                                plotter=self._inspector_plotter,
                                tile_state_key="inspector_periodic_tile_3d",
                                box_state_key="inspector_domain_box_3d",
                                matrix_state_key="inspector_matrix_3d",
                                matrix_opacity_state_key="inspector_matrix_opacity_3d",
                                clip_state_key="inspector_clip_3d",
                                slice_axis_state_key="inspector_slice_axis_3d",
                                slice_pos_state_key="inspector_slice_pos_3d",
                                slice_mode_state_key="inspector_slice_mode_3d",
                                bg_state_key="inspector_bg_3d",
                                opacity_state_key="inspector_opacity_3d",
                                fullscreen_state_key="inspector_fullscreen",
                                has_scene_key="has_inspector_cell",
                                extrude_thickness_key="inspector_extrude_thickness",
                                is_extruded_key="inspector_is_extruded_2d",
                                on_render_refresh=self.refresh_inspector_view,
                            )

                    with html.Div(v_show="inspector_subtab === 'metrics'"):
                        self._build_statistics_panel(
                            prefix="inspector",
                            metrics_key="inspector_metrics",
                            has_solver_key="false",
                            refresh_cb=self.refresh_inspector_statistics,
                            select_cell_cb=self.select_inspector_cell_from_stats,
                        )

    # ------------------------------------------------------------------
    # Batch Export Tab Logic & UI
    # ------------------------------------------------------------------

    @change(
        "export_input_path",
        "export_output_path",
        "export_format",
        "export_prefix",
        "export_key",
        "export_selection_mode",
        "export_selection_value",
        "export_size_w",
        "export_size_h",
        "export_color_mode",
        "export_background",
        "export_facecolor",
        "export_dpi",
        "export_custom_shapes_path",
        "export_workers",
        "export_compress_level",
        "export_quality",
        "export_overwrite",
    )
    def _refresh_export_cli_preview(self, **_kwargs: Any) -> None:
        in_path = str(self.state.export_input_path or "").strip()
        ext = Path(in_path).suffix.lower() if in_path else ""
        if ext == ".jsonl":
            self.state.export_input_kind = "jsonl"
            self.state.export_format_items = [
                "png",
                "jpg",
                "jpeg",
                "webp",
                "npy",
                "npz",
            ]
        elif ext in (".npz", ".npy"):
            self.state.export_input_kind = ext.lstrip(".")
            self.state.export_format_items = ["png", "jpg", "jpeg", "webp"]
            if self.state.export_format in ("npy", "npz"):
                self.state.export_format = "png"
        else:
            self.state.export_input_kind = ""
            self.state.export_format_items = ["png", "jpg", "jpeg", "webp"]

        def _as_int(val: Any, default: int) -> int:
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        self.state.export_cli_preview = build_export_cli_command(
            input_path=in_path,
            output_path=str(self.state.export_output_path or ""),
            fmt=str(self.state.export_format or "png"),
            prefix=str(self.state.export_prefix or ""),
            key=str(self.state.export_key or "images"),
            selection_mode=str(self.state.export_selection_mode or "all"),
            selection_value=str(self.state.export_selection_value or ""),
            size_w=_as_int(self.state.export_size_w, 512),
            size_h=_as_int(self.state.export_size_h, 512),
            color_mode=str(self.state.export_color_mode or "rgb"),
            background=_as_int(self.state.export_background, 0),
            facecolor=_as_int(self.state.export_facecolor, 255),
            dpi=_as_int(self.state.export_dpi, 100),
            custom_shapes_path=str(self.state.export_custom_shapes_path or ""),
            workers=_as_int(self.state.export_workers, 1),
            compress_level=_as_int(self.state.export_compress_level, 3),
            quality=_as_int(self.state.export_quality, 95),
            overwrite=bool(self.state.export_overwrite),
        )

    def _fb_load_dir(self, directory: str | None) -> None:
        exts = list(self.state.fb_extensions or []) or None
        try:
            listing = list_dir_entries(
                directory,
                extensions=exts,
                dirs_only=bool(self.state.fb_dirs_only),
            )
            self.state.fb_current_dir = listing["current_dir"]
            self.state.fb_parent_dir = listing["parent_dir"]
            self.state.fb_entries = listing["entries"]
            self.state.fb_error = ""
        except Exception as exc:
            self.state.fb_error = f"{type(exc).__name__}: {exc}"

    def open_file_browser(self, target: str) -> None:
        """Open the in-app server filesystem browser for input, output, inspector, custom_shapes, or batch_report_dir."""
        self.state.fb_target = target
        if target == "output":
            self.state.fb_title = "Select Output Directory"
            self.state.fb_dirs_only = True
            self.state.fb_extensions = []
            start = str(self.state.export_output_path or self.state.export_input_path or "")
        elif target == "batch_report_dir":
            self.state.fb_title = "Select Report Output Directory"
            self.state.fb_dirs_only = True
            self.state.fb_extensions = []
            start = str(self.state.batch_stats_report_dir or self.state.export_input_path or "")
        elif target == "custom_shapes":
            self.state.fb_title = "Select Custom Shapes Python File (.py)"
            self.state.fb_dirs_only = False
            self.state.fb_extensions = [".py"]
            start = str(self.state.export_custom_shapes_path or self.state.export_input_path or "")
        elif target == "inspector":
            self.state.fb_title = "Select Saved Cell or Batch File"
            self.state.fb_dirs_only = False
            self.state.fb_extensions = [
                ".json",
                ".jsonl",
                ".yaml",
                ".yml",
                ".pkl",
                ".pickle",
            ]
            start = str(self.state.inspector_file_path or self.state.export_input_path or "")
        else:
            self.state.fb_title = "Select Input File (.npz, .npy, .jsonl)"
            self.state.fb_dirs_only = False
            self.state.fb_extensions = [".npz", ".npy", ".jsonl"]
            start = str(self.state.export_input_path or "")

        self._fb_load_dir(start or None)
        self.state.fb_open = True

    def fb_go_parent(self) -> None:
        parent = self.state.fb_parent_dir
        if parent:
            self._fb_load_dir(str(parent))

    def fb_navigate_to_current(self) -> None:
        self._fb_load_dir(str(self.state.fb_current_dir or ""))

    def fb_select_entry(self, entry_path: str, is_dir: bool) -> None:
        if is_dir:
            self._fb_load_dir(entry_path)
            return
        target = str(self.state.fb_target or "input")
        if target == "custom_shapes":
            self.state.export_custom_shapes_path = entry_path
        elif target == "inspector":
            self.state.inspector_file_path = entry_path
            self.load_inspector_from_path()
        else:
            self.state.export_input_path = entry_path
            self._refresh_export_cli_preview()
            self.inspect_export_file()
        self.state.fb_open = False

    def fb_select_current_dir(self) -> None:
        if self.state.fb_current_dir:
            if str(self.state.fb_target) == "batch_report_dir":
                self.state.batch_stats_report_dir = str(self.state.fb_current_dir)
            else:
                self.state.export_output_path = str(self.state.fb_current_dir)
                self._refresh_export_cli_preview()
        self.state.fb_open = False

    def inspect_export_file(self) -> None:
        """Inspect the selected local ``.npz``, ``.npy``, or ``.jsonl`` file header."""
        self.state.export_error = ""
        self.state.export_success_msg = ""
        try:
            info = inspect_export_source(
                str(self.state.export_input_path or ""),
                key=str(self.state.export_key or "images").strip() or "images",
            )
            self.state.export_info_msg = info["message"]
            self.state.export_input_kind = info["kind"]
        except Exception as exc:
            self.state.export_info_msg = ""
            self.state.export_error = f"{type(exc).__name__}: {exc}"

    async def run_batch_export(self) -> None:
        """Run ``export_batch_images`` or ``render_batch_jsonl`` in a worker thread."""
        import time

        from ..batch import (
            _inspect_batch_image_header,
            count_jsonl_records,
            export_batch_images,
            parse_indices_spec,
            parse_range_spec,
            render_batch_jsonl,
        )

        raw_in = str(self.state.export_input_path or "").strip()
        if not raw_in:
            self.state.export_error = "Please enter a local .npz, .npy, or .jsonl file path."
            return

        self.state.export_is_running = True
        self.state.export_error = ""
        self.state.export_success_msg = ""
        self.state.export_progress_pct = 0.0
        self.state.export_status_text = "Starting export..."
        self.state.flush()

        loop = asyncio.get_running_loop()

        def _update_progress(done: int, total: int) -> None:
            pct = (done / total * 100.0) if total > 0 else 100.0

            def _apply() -> None:
                self.state.export_progress_pct = round(pct, 1)
                self.state.export_status_text = f"Processed {done}/{total} ({pct:.1f}%)"
                self.state.flush()

            loop.call_soon_threadsafe(_apply)

        def _do_export() -> str:
            t0 = time.perf_counter()
            in_path = Path(raw_in).expanduser()
            if not in_path.is_file():
                raise FileNotFoundError(f"Input file not found: {in_path}")
            ext = in_path.suffix.lower()
            fmt = str(self.state.export_format or "png").lower()
            prefix_raw = str(self.state.export_prefix or "").strip()
            key = str(self.state.export_key or "images").strip() or "images"
            sel_mode = str(self.state.export_selection_mode or "all")
            sel_val = str(self.state.export_selection_value or "").strip()
            workers = int(self.state.export_workers if self.state.export_workers is not None else 1)
            compress_level = int(self.state.export_compress_level if self.state.export_compress_level is not None else 3)
            quality = int(self.state.export_quality if self.state.export_quality is not None else 95)
            overwrite = bool(self.state.export_overwrite)
            raw_out = str(self.state.export_output_path or "").strip()

            if ext == ".jsonl":
                n_total = count_jsonl_records(in_path)
                indices: list[int] | None = None
                if sel_mode == "range" and sel_val:
                    indices = parse_range_spec(sel_val, n_total)
                elif sel_mode == "indices" and sel_val:
                    indices = parse_indices_spec(sel_val, n_total)

                width = int(self.state.export_size_w or 512)
                height = int(self.state.export_size_h or 512)
                is_array_fmt = fmt in ("npy", "npz")
                if raw_out:
                    out_target = Path(raw_out).expanduser()
                elif is_array_fmt:
                    out_target = in_path.parent / f"{in_path.stem}_{width}x{height}.{fmt}"
                else:
                    out_target = in_path.parent / f"{in_path.stem}_{width}x{height}_images"

                cs_raw = str(self.state.export_custom_shapes_path or "").strip()
                custom_shapes = [cs_raw] if cs_raw else None
                paths = render_batch_jsonl(
                    in_path,
                    out_target,
                    fmt=fmt,
                    prefix=prefix_raw or None,
                    size=(width, height),
                    color_mode=str(self.state.export_color_mode or "rgb"),
                    background=int(self.state.export_background if self.state.export_background is not None else 0),
                    foreground=int(self.state.export_facecolor if self.state.export_facecolor is not None else 255),
                    dpi=int(self.state.export_dpi or 100),
                    indices=indices,
                    custom_shapes=custom_shapes,
                    num_workers=workers,
                    overwrite=overwrite,
                    compress_level=compress_level,
                    quality=quality,
                    on_progress=_update_progress,
                )
                elapsed = time.perf_counter() - t0
                count = len(indices) if indices is not None else n_total
                if is_array_fmt and paths:
                    return f"Rendered {count} cell(s) to {paths[0]} in {elapsed:.2f}s."
                return f"Exported {len(paths)} image(s) to {out_target} in {elapsed:.2f}s."

            if ext in (".npz", ".npy"):
                if fmt in ("npy", "npz"):
                    raise ValueError(
                        f"Output format '{fmt}' is only supported for .jsonl inputs."
                    )
                n_total, _, _, _ = _inspect_batch_image_header(in_path, key=key)
                indices = None
                if sel_mode == "range" and sel_val:
                    indices = parse_range_spec(sel_val, n_total)
                elif sel_mode == "indices" and sel_val:
                    indices = parse_indices_spec(sel_val, n_total)
                out_dir = (
                    Path(raw_out).expanduser()
                    if raw_out
                    else in_path.parent / f"{in_path.stem}_images"
                )
                paths = export_batch_images(
                    in_path,
                    out_dir,
                    fmt=fmt,
                    prefix=prefix_raw or "cell",
                    key=key,
                    indices=indices,
                    num_workers=workers,
                    overwrite=overwrite,
                    compress_level=compress_level,
                    quality=quality,
                )
                elapsed = time.perf_counter() - t0
                return f"Exported {len(paths)} image(s) to {out_dir} in {elapsed:.2f}s."

            raise ValueError(
                f"Unsupported input format '{ext}'. Expected '.npz', '.npy', or '.jsonl'."
            )

        try:
            msg = await asyncio.to_thread(_do_export)
            self.state.export_progress_pct = 100.0
            self.state.export_status_text = "Complete"
            self.state.export_success_msg = msg
        except Exception as exc:
            self.state.export_error = f"{type(exc).__name__}: {exc}"
            self.state.export_status_text = "Failed"
        finally:
            self.state.export_is_running = False
            self.state.flush()

    async def evaluate_batch_statistics(self) -> None:
        """
        Evaluate statistical metrics directly on a selected local ``.jsonl`` (or cell) file.
        """
        from ..batch import (
            count_jsonl_records,
            parse_indices_spec,
            parse_range_spec,
        )

        raw_in = str(self.state.export_input_path or "").strip()
        if not raw_in:
            self.state.batch_stats_error = (
                "Please select or enter a local .jsonl batch file first."
            )
            return

        in_path = Path(raw_in).expanduser()
        if in_path.suffix.lower() in (".npz", ".npy"):
            self.state.batch_stats_error = (
                "Statistics evaluation requires vector cell geometry (.jsonl, .json, .yaml, .pkl), "
                "not raster image archives (.npz/.npy)."
            )
            return

        try:
            periodic_opt, n_bins = self._resolve_stats_options(
                str(self.state.batch_stats_boundary or "auto"),
                self.state.batch_stats_bins,
                None,
            )
        except ValueError as exc:
            self.state.batch_stats_error = str(exc)
            return

        self.state.export_subtab = "stats"
        self.state.batch_stats_loading = True
        self.state.batch_stats_error = ""
        self.state.batch_stats_report_msg = ""
        self.state.batch_stats_progress_pct = 0.0
        self.state.batch_stats_status_text = "Preparing batch statistics..."
        self.state.flush()

        loop = asyncio.get_running_loop()

        def _on_progress(done: int, total: int) -> None:
            pct = (done / total * 100.0) if total > 0 else 100.0

            def _apply() -> None:
                self.state.batch_stats_progress_pct = round(pct, 1)
                self.state.batch_stats_status_text = (
                    f"Evaluated {done}/{total} cell(s) ({pct:.1f}%)"
                )
                self.state.flush()

            loop.call_soon_threadsafe(_apply)

        def _run() -> tuple[Any, dict[str, Any], dict[str, str], list[dict[str, Any]], Any]:
            if not in_path.exists():
                raise FileNotFoundError(f"Input file not found: {in_path}")
            sel_mode = str(self.state.export_selection_mode or "all")
            sel_val = str(self.state.export_selection_value or "").strip()
            indices: list[int] | None = None
            if in_path.suffix.lower() == ".jsonl":
                n_total = count_jsonl_records(in_path)
                if sel_mode == "range" and sel_val:
                    indices = parse_range_spec(sel_val, n_total)
                elif sel_mode == "indices" and sel_val:
                    indices = parse_indices_spec(sel_val, n_total)

            cs_raw = str(self.state.export_custom_shapes_path or "").strip()
            custom_shapes = [cs_raw] if cs_raw else None
            workers = int(
                self.state.export_workers
                if self.state.export_workers is not None
                else 1
            )
            plot_opts = dict(self.state.batch_stats_fig_opts or {})
            stats_obj, summary, plots, per_cell_rows = compute_ui_statistics_from_path(
                in_path,
                indices=indices,
                custom_shapes=custom_shapes,
                periodic=periodic_opt,
                n_bins=n_bins,
                num_workers=workers,
                plot_options=plot_opts,
                on_progress=_on_progress,
            )
            cell_for_vor = None
            if getattr(stats_obj, "num_cells", 2) == 1 and not per_cell_rows:
                try:
                    loaded = load_cells_from_path(in_path, custom_shapes=custom_shapes)
                    if loaded:
                        pos = indices[0] if indices else 0
                        if 0 <= pos < len(loaded):
                            cell_for_vor = loaded[pos]["cell"]
                except Exception:
                    cell_for_vor = None
            return stats_obj, summary, plots, per_cell_rows, cell_for_vor

        try:
            stats_obj, summary, plots, per_cell_rows, cell_for_vor = (
                await asyncio.to_thread(_run)
            )
            self._batch_stats_obj = stats_obj
            self._batch_stats_cell = cell_for_vor
            n_cells = int(getattr(stats_obj, "num_cells", 1))
            self.state.batch_cell_count = n_cells
            self.state.batch_stats_scope = "cell" if n_cells <= 1 else "combined"
            self.state.batch_stats_summary = summary
            self.state.batch_stats_plots = plots
            self.state.batch_stats_per_cell = per_cell_rows
            self.state.has_batch_stats = True
            self.state.batch_stats_progress_pct = 100.0
            self.state.batch_stats_status_text = (
                f"Evaluated {n_cells} cell(s) from {in_path.name}"
            )
        except Exception as exc:
            self.state.batch_stats_error = f"{type(exc).__name__}: {exc}"
            self.state.batch_stats_status_text = "Failed"
        finally:
            self.state.batch_stats_loading = False
            self.state.flush()

    def save_batch_statistics_report(self) -> None:
        """Write JSON, CSV, PNG, and PDF statistics reports to a local folder."""
        if self._batch_stats_obj is None:
            self.state.batch_stats_error = "Evaluate batch statistics before saving a report."
            return
        raw_dir = str(self.state.batch_stats_report_dir or "").strip()
        if raw_dir:
            out_dir = Path(raw_dir).expanduser()
        else:
            raw_in = str(self.state.export_input_path or "").strip()
            in_p = Path(raw_in).expanduser() if raw_in else Path.cwd() / "batch"
            out_dir = in_p.parent / f"{in_p.stem}_stats"
        try:
            written = save_statistics_report(
                self._batch_stats_obj,
                out_dir,
                cell=self._batch_stats_cell,
                plot_format="png",
            )
            self.state.batch_stats_error = ""
            self.state.batch_stats_report_msg = (
                f"Saved {len(written)} report file(s) to {out_dir}"
            )
        except Exception as exc:
            self.state.batch_stats_error = f"Failed to save report: {exc}"

    def _build_export_page(self) -> None:
        with v3.VContainer(
            v_show="active_page === 'export'", fluid=True, classes="pa-0"
        ):
            with v3.VRow():
                # Left: Options panel (clean tabbed layout matching Generator)
                with v3.VCol(cols="12", lg="5"):
                    with v3.VCard(variant="outlined", classes="mb-3 kanam-surface"):
                        with v3.VCardTitle(
                            classes="text-subtitle-1 font-weight-medium d-flex align-center py-3 px-4"
                        ):
                            v3.VIcon(
                                "mdi-export-variant",
                                size="small",
                                color="primary",
                                classes="mr-2",
                            )
                            html.Span("Batch Export & Re-render")
                        v3.VDivider()
                        with v3.VCardText(classes="pa-4"):
                            with v3.VTabs(
                                v_model=("export_options_tab", "source"),
                                density="compact",
                                color="primary",
                                grow=True,
                                classes="border-b mb-3",
                            ):
                                v3.VTab("Source & Output", value="source")
                                v3.VTab("Options & Subset", value="options")

                            with html.Div(v_show="export_options_tab === 'source'"):
                                html.Div(
                                    "Select a local .npz/.npy archive to unpack or a .jsonl batch to re-render.",
                                    classes="text-caption text-medium-emphasis mb-3",
                                )
                                v3.VTextField(
                                    v_model=("export_input_path", ""),
                                    label="Input File Path (.npz, .npy, .jsonl)",
                                    placeholder="/path/to/batch.npz or /path/to/batch.jsonl",
                                    variant="outlined",
                                    density="compact",
                                    prepend_inner_icon="mdi-file-outline",
                                    classes="mb-2",
                                    hide_details=True,
                                )
                                with html.Div(classes="d-flex flex-wrap ga-2 mb-3"):
                                    v3.VBtn(
                                        "Browse...",
                                        size="small",
                                        variant="tonal",
                                        color="primary",
                                        prepend_icon="mdi-folder-open-outline",
                                        click=(self.open_file_browser, "['input']"),
                                    )
                                    v3.VBtn(
                                        "Inspect File",
                                        size="small",
                                        variant="text",
                                        color="primary",
                                        prepend_icon="mdi-magnify",
                                        disabled=("!export_input_path",),
                                        click=self.inspect_export_file,
                                    )
                                    v3.VBtn(
                                        "Evaluate Statistics",
                                        size="small",
                                        variant="text",
                                        color="primary",
                                        prepend_icon="mdi-chart-bell-curve-cumulative",
                                        disabled=(
                                            "batch_stats_loading || !export_input_path",
                                        ),
                                        click=self.evaluate_batch_statistics,
                                    )
                                v3.VAlert(
                                    v_if="export_info_msg",
                                    type="info",
                                    variant="tonal",
                                    density="compact",
                                    text=("export_info_msg",),
                                    classes="mb-3",
                                )

                                with html.Div(classes="pt-3 mt-2 kanam-section-sep"):
                                    v3.VTextField(
                                        v_model=("export_output_path", ""),
                                        label="Output Path (optional)",
                                        placeholder="Leave blank for default next to input",
                                        variant="outlined",
                                        density="compact",
                                        prepend_inner_icon="mdi-folder-outline",
                                        classes="mb-2",
                                        hide_details=True,
                                    )
                                    v3.VBtn(
                                        "Browse Folder...",
                                        size="small",
                                        variant="text",
                                        color="primary",
                                        prepend_icon="mdi-folder-open-outline",
                                        click=(self.open_file_browser, "['output']"),
                                        classes="mb-3",
                                    )
                                    with v3.VRow(dense=True, classes="mb-2"):
                                        with v3.VCol(cols="6"):
                                            v3.VSelect(
                                                v_model=("export_format", "png"),
                                                items=("export_format_items", ["png", "jpg", "jpeg", "webp"]),
                                                label="Output Format",
                                                variant="outlined",
                                                density="compact",
                                                hide_details=True,
                                            )
                                        with v3.VCol(cols="6"):
                                            v3.VTextField(
                                                v_model=("export_prefix", ""),
                                                label="Prefix (optional)",
                                                placeholder="cell / batch",
                                                variant="outlined",
                                                density="compact",
                                                hide_details=True,
                                            )
                                    v3.VTextField(
                                        v_if="export_input_kind === 'npz'",
                                        v_model=("export_key", "images"),
                                        label="NPZ Array Key",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )

                            with html.Div(v_show="export_options_tab === 'options'"):
                                # Re-render options (JSONL only)
                                with html.Div(v_if="export_input_kind === 'jsonl'", classes="mb-3 pb-3 border-b"):
                                    html.Div(
                                        "Re-render Settings (.jsonl)",
                                        classes="text-caption font-weight-bold text-medium-emphasis mb-2",
                                    )
                                    with v3.VRow(dense=True, classes="mb-2"):
                                        with v3.VCol(cols="4"):
                                            v3.VTextField(
                                                v_model=("export_size_w", 512),
                                                label="Width (px)",
                                                type="number",
                                                variant="outlined",
                                                density="compact",
                                                hide_details=True,
                                            )
                                        with v3.VCol(cols="4"):
                                            v3.VTextField(
                                                v_model=("export_size_h", 512),
                                                label="Height (px)",
                                                type="number",
                                                variant="outlined",
                                                density="compact",
                                                hide_details=True,
                                            )
                                        with v3.VCol(cols="4"):
                                            v3.VSelect(
                                                v_model=("export_color_mode", "rgb"),
                                                items=(["rgb", "grayscale", "binary"],),
                                                label="Color Mode",
                                                variant="outlined",
                                                density="compact",
                                                hide_details=True,
                                            )
                                    with v3.VRow(dense=True, classes="mb-2"):
                                        with v3.VCol(cols="4"):
                                            v3.VTextField(
                                                v_model=("export_background", 0),
                                                label="Background",
                                                type="number",
                                                variant="outlined",
                                                density="compact",
                                                hide_details=True,
                                            )
                                        with v3.VCol(cols="4"):
                                            v3.VTextField(
                                                v_model=("export_facecolor", 255),
                                                label="Facecolor",
                                                type="number",
                                                variant="outlined",
                                                density="compact",
                                                hide_details=True,
                                            )
                                        with v3.VCol(cols="4"):
                                            v3.VTextField(
                                                v_model=("export_dpi", 100),
                                                label="DPI",
                                                type="number",
                                                variant="outlined",
                                                density="compact",
                                                hide_details=True,
                                            )
                                    v3.VTextField(
                                        v_model=("export_custom_shapes_path", ""),
                                        label="Custom Shapes .py Path (optional)",
                                        placeholder="/path/to/custom_shapes.py",
                                        variant="outlined",
                                        density="compact",
                                        classes="mb-2",
                                        hide_details=True,
                                    )
                                    v3.VBtn(
                                        "Browse .py...",
                                        size="small",
                                        variant="text",
                                        color="primary",
                                        prepend_icon="mdi-folder-open-outline",
                                        click=(self.open_file_browser, "['custom_shapes']"),
                                    )

                                html.Div(
                                    "Selection & Execution",
                                    classes="text-caption font-weight-bold text-medium-emphasis mb-2",
                                )
                                with v3.VRow(dense=True, classes="mb-2"):
                                    with v3.VCol(cols="5"):
                                        v3.VSelect(
                                            v_model=("export_selection_mode", "all"),
                                            items=(
                                                [
                                                    {"title": "All cells", "value": "all"},
                                                    {"title": "Range (start:stop:step)", "value": "range"},
                                                    {"title": "Indices (0,5,42)", "value": "indices"},
                                                ],
                                            ),
                                            item_title="title",
                                            item_value="value",
                                            label="Subset",
                                            variant="outlined",
                                            density="compact",
                                            hide_details=True,
                                        )
                                    with v3.VCol(cols="7"):
                                        v3.VTextField(
                                            v_model=("export_selection_value", ""),
                                            label="Range / Indices",
                                            placeholder="0:100:2 or 0,5,42",
                                            disabled=("export_selection_mode === 'all'",),
                                            variant="outlined",
                                            density="compact",
                                            hide_details=True,
                                        )
                                with v3.VRow(dense=True, align="center"):
                                    with v3.VCol(cols="4"):
                                        v3.VTextField(
                                            v_model=("export_workers", 1),
                                            label="Workers (0=all)",
                                            type="number",
                                            variant="outlined",
                                            density="compact",
                                            hide_details=True,
                                        )
                                    with v3.VCol(cols="4"):
                                        v3.VTextField(
                                            v_if="export_format === 'png'",
                                            v_model=("export_compress_level", 3),
                                            label="PNG Level (0-9)",
                                            type="number",
                                            variant="outlined",
                                            density="compact",
                                            hide_details=True,
                                        )
                                        v3.VTextField(
                                            v_if="['jpg', 'jpeg', 'webp'].includes(export_format)",
                                            v_model=("export_quality", 95),
                                            label="Quality (1-100)",
                                            type="number",
                                            variant="outlined",
                                            density="compact",
                                            hide_details=True,
                                        )
                                    with v3.VCol(cols="4"):
                                        v3.VSwitch(
                                            v_model=("export_overwrite", False),
                                            label="Overwrite",
                                            color="primary",
                                            density="compact",
                                            hide_details=True,
                                        )

                # Right: Export / Batch Statistics Tabs
                with v3.VCol(cols="12", lg="7"):
                    with v3.VTabs(
                        v_model=("export_subtab", "export"),
                        density="compact",
                        color="primary",
                        classes="mb-3",
                    ):
                        v3.VTab(
                            "Export & Re-render",
                            value="export",
                            prepend_icon="mdi-export-variant",
                        )
                        v3.VTab(
                            "Batch Statistics (.jsonl)",
                            value="stats",
                            prepend_icon="mdi-chart-box-outline",
                        )

                    with html.Div(v_show="export_subtab === 'export'"):
                        with v3.VCard(variant="outlined", classes="kanam-surface"):
                            with v3.VCardText(classes="pa-4"):
                                v3.VBtn(
                                    "Run Export",
                                    color="primary",
                                    size="large",
                                    block=True,
                                    prepend_icon="mdi-play",
                                    loading=("export_is_running",),
                                    disabled=("export_is_running || !export_input_path",),
                                    click=self.run_batch_export,
                                    classes="mb-3",
                                )
                                with html.Div(v_if="export_is_running || export_progress_pct > 0"):
                                    v3.VProgressLinear(
                                        model_value=("export_progress_pct", 0),
                                        color="primary",
                                        height="6",
                                        rounded=True,
                                        classes="mb-1",
                                    )
                                    html.Div(
                                        "{{ export_status_text }}",
                                        classes="text-caption text-medium-emphasis mb-2",
                                    )
                                v3.VAlert(
                                    v_if="export_success_msg",
                                    type="success",
                                    variant="tonal",
                                    density="compact",
                                    text=("export_success_msg",),
                                    classes="mb-2",
                                )
                                v3.VAlert(
                                    v_if="export_error",
                                    type="error",
                                    variant="tonal",
                                    density="compact",
                                    text=("export_error",),
                                    classes="mb-2",
                                )

                                with html.Div(classes="pt-3 mt-2 kanam-section-sep"):
                                    with html.Div(
                                        classes="d-flex align-center justify-space-between mb-2"
                                    ):
                                        html.Span(
                                            "Equivalent CLI Command",
                                            classes="text-caption font-weight-medium text-medium-emphasis",
                                        )
                                        v3.VBtn(
                                            "Copy",
                                            size="x-small",
                                            variant="text",
                                            color="primary",
                                            prepend_icon="mdi-content-copy",
                                            click="window.navigator && navigator.clipboard.writeText(export_cli_preview)",
                                        )
                                    html.Pre(
                                        "{{ export_cli_preview }}",
                                        classes="pa-3 rounded kanam-code-block text-body-2",
                                        style="white-space: pre-wrap; word-break: break-all; font-family: monospace;",
                                    )

                    with html.Div(v_show="export_subtab === 'stats'"):
                        with v3.VCard(variant="outlined", classes="mb-3"):
                            with v3.VCardText(classes="py-3"):
                                with v3.VRow(dense=True, align="center", classes="mb-2"):
                                    with v3.VCol(cols="12", sm="7"):
                                        v3.VTextField(
                                            v_model=("batch_stats_report_dir", ""),
                                            label="Optional Report Folder (for saving JSON/CSV/PNG/PDF)",
                                            placeholder="Leave blank for <input>_stats/",
                                            variant="outlined",
                                            density="compact",
                                            hide_details=True,
                                        )
                                    with v3.VCol(cols="auto"):
                                        v3.VBtn(
                                            "Browse...",
                                            size="small",
                                            variant="tonal",
                                            prepend_icon="mdi-folder-open-outline",
                                            click=(
                                                self.open_file_browser,
                                                "['batch_report_dir']",
                                            ),
                                        )
                                    with v3.VCol(cols="auto"):
                                        v3.VBtn(
                                            "Save Report",
                                            size="small",
                                            variant="tonal",
                                            color="secondary",
                                            prepend_icon="mdi-content-save-outline",
                                            disabled=("!has_batch_stats",),
                                            click=self.save_batch_statistics_report,
                                        )
                                v3.VBtn(
                                    "Evaluate Batch Statistics",
                                    color="primary",
                                    size="large",
                                    block=True,
                                    prepend_icon="mdi-chart-bell-curve-cumulative",
                                    loading=("batch_stats_loading",),
                                    disabled=("batch_stats_loading || !export_input_path",),
                                    click=self.evaluate_batch_statistics,
                                    classes="mb-2",
                                )
                                with html.Div(
                                    v_if="batch_stats_loading || batch_stats_progress_pct > 0"
                                ):
                                    v3.VProgressLinear(
                                        model_value=("batch_stats_progress_pct", 0),
                                        color="primary",
                                        height="8",
                                        rounded=True,
                                        classes="mb-1",
                                    )
                                    html.Div(
                                        "{{ batch_stats_status_text }}",
                                        classes="text-caption text-medium-emphasis",
                                    )
                                v3.VAlert(
                                    v_if="batch_stats_report_msg",
                                    type="success",
                                    variant="tonal",
                                    density="compact",
                                    text=("batch_stats_report_msg",),
                                    classes="mt-2",
                                )

                        self._build_statistics_panel(
                            prefix="batch",
                            metrics_key="batch_stats_summary",
                            has_solver_key="false",
                            refresh_cb=self.evaluate_batch_statistics,
                            select_cell_cb=self.select_batch_cell_from_stats,
                            show_scope_toggle=False,
                            show_cell_summary_card=False,
                        )

            # In-app server file/folder browser dialog
            with v3.VDialog(v_model=("fb_open", False), max_width="680"):
                with v3.VCard():
                    with v3.VCardTitle(
                        classes="text-subtitle-1 font-weight-bold d-flex align-center justify-space-between"
                    ):
                        html.Span("{{ fb_title }}")
                        v3.VBtn(
                            icon="mdi-close",
                            variant="text",
                            size="small",
                            click="fb_open = false",
                        )
                    v3.VDivider()
                    with v3.VCardText():
                        with html.Div(classes="d-flex align-center ga-2 mb-2"):
                            v3.VBtn(
                                icon="mdi-arrow-up",
                                size="small",
                                variant="tonal",
                                disabled=("!fb_parent_dir",),
                                click=self.fb_go_parent,
                                title="Parent directory",
                            )
                            v3.VTextField(
                                v_model=("fb_current_dir", ""),
                                label="Current Directory",
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                                keyup_enter=self.fb_navigate_to_current,
                            )
                            v3.VBtn(
                                "Go",
                                size="small",
                                variant="tonal",
                                click=self.fb_navigate_to_current,
                            )
                        v3.VAlert(
                            v_if="fb_error",
                            type="error",
                            variant="tonal",
                            density="compact",
                            text=("fb_error",),
                            classes="mb-2",
                        )
                        with v3.VList(
                            density="compact",
                            style="max-height: 340px; overflow-y: auto; border: 1px solid rgba(0,0,0,0.12); border-radius: 6px;",
                        ):
                            with v3.VListItem(
                                v_for="(entry, idx) in fb_entries",
                                key="entry.path",
                                click=(
                                    self.fb_select_entry,
                                    "[entry.path, entry.is_dir]",
                                ),
                            ):
                                with v3.Template(v_slot_prepend=True):
                                    v3.VIcon(
                                        icon=("entry.is_dir ? 'mdi-folder' : 'mdi-file-outline'",),
                                        color=("entry.is_dir ? 'amber-darken-2' : 'primary'",),
                                        size="small",
                                    )
                                v3.VListItemTitle("{{ entry.name }}")
                                with v3.Template(v_slot_append=True):
                                    html.Span(
                                        "{{ entry.size_str }}",
                                        classes="text-caption text-medium-emphasis",
                                    )
                            v3.VListItem(
                                v_if="fb_entries.length === 0",
                                title="No matching files or folders here.",
                                disabled=True,
                            )
                    v3.VDivider()
                    with v3.VCardActions(classes="justify-end ga-2"):
                        v3.VBtn(
                            "Cancel",
                            variant="text",
                            click="fb_open = false",
                        )
                        v3.VBtn(
                            "Select This Folder",
                            v_if="fb_dirs_only",
                            color="primary",
                            variant="elevated",
                            click=self.fb_select_current_dir,
                        )

    def _build_export_bar(
        self,
        *,
        title: str | None = None,
        button_label: str = "Export Cell",
        disabled_expr: str,
        trigger_name: str,
        filename_prefix_js: str,
        pass_index: bool,
        is_3d_expr: str,
        show_zip: bool,
    ) -> None:
        base_formats = [
            ("PNG (.png)", "png", "image/png"),
            ("PDF (.pdf)", "pdf", "application/pdf"),
            ("JSON (.json)", "json", "application/json"),
            ("JSONL (.jsonl)", "jsonl", "application/x-ndjson"),
            ("YAML (.yaml)", "yaml", "text/yaml"),
            ("NumPy (.npy)", "npy", "application/octet-stream"),
            ("NPZ (.npz)", "npz", "application/octet-stream"),
        ]
        mesh_formats = [
            ("VTK (.vtk)", "vtk"),
            ("VTU (.vtu)", "vtu"),
            ("STL (.stl)", "stl"),
        ]
        with html.Div(classes="d-flex flex-wrap align-center ga-2"):
            if title:
                html.Span(title, classes="text-caption text-medium-emphasis")
            with v3.VMenu(location="bottom end"):
                with v3.Template(v_slot_activator="{ props }"):
                    v3.VBtn(
                        button_label,
                        size="small",
                        variant="outlined",
                        prepend_icon="mdi-download-outline",
                        append_icon="mdi-chevron-down",
                        title="Export selected cell image, geometry, or mesh",
                        disabled=(disabled_expr,),
                        v_bind="props",
                    )
                with v3.VList(density="compact", min_width="170"):
                    for label, fmt, mime in base_formats:
                        args_js = (
                            f"[selected_cell_idx, '{fmt}']"
                            if pass_index
                            else f"['{fmt}']"
                        )
                        v3.VListItem(
                            title=label,
                            click=(
                                f"utils.download({filename_prefix_js} + '.{fmt}', "
                                f"trigger('{trigger_name}', {args_js}), '{mime}')"
                            ),
                        )
                    v3.VDivider(v_if=is_3d_expr)
                    for label, fmt in mesh_formats:
                        args_js = (
                            f"[selected_cell_idx, '{fmt}']"
                            if pass_index
                            else f"['{fmt}']"
                        )
                        v3.VListItem(
                            title=label,
                            v_if=is_3d_expr,
                            click=(
                                f"utils.download({filename_prefix_js} + '.{fmt}', "
                                f"trigger('{trigger_name}', {args_js}), 'application/octet-stream')"
                            ),
                        )

            if show_zip:
                v3.VBtn(
                    "Download All (.zip)",
                    size="small",
                    color="primary",
                    variant="tonal",
                    prepend_icon="mdi-folder-zip-outline",
                    disabled=("!has_records",),
                    click=(
                        "utils.download('kanam_batch.zip', "
                        "trigger('export_studio_zip', []), 'application/zip')"
                    ),
                )

    def _build_metrics_card(
        self, *, metrics_key: str, has_solver_key: str, fill_height: bool = False
    ) -> None:
        card_classes = "kanam-surface fill-height" if fill_height else "mb-3 kanam-surface"
        col_lg = "6" if fill_height else None
        with v3.VCard(variant="outlined", classes=card_classes):
            v3.VCardTitle(
                "Cell Summary",
                classes="text-subtitle-2 font-weight-bold py-2 px-4",
            )
            v3.VDivider()
            with v3.VCardText(classes="pa-4"):
                rows = [
                    ("Domain Bounds", f"{metrics_key}.bounds"),
                    ("Area / Volume", f"{metrics_key}.domain_area"),
                    ("Total Inclusions", f"{metrics_key}.total_inclusions"),
                    ("Primary Inclusions", f"{metrics_key}.primary_inclusions"),
                    ("Periodic Copies", f"{metrics_key}.periodic_copies"),
                    ("Realized VF", f"{metrics_key}.realized_vf"),
                    ("BBox Overlaps", f"{metrics_key}.bbox_overlaps"),
                ]
                solver_rows = [
                    ("Seed", f"{metrics_key}.seed"),
                    ("Solver Status", f"{metrics_key}.status"),
                    ("Iterations", f"{metrics_key}.iter_count"),
                    ("Final f(x)", f"{metrics_key}.final_f"),
                    ("Elapsed (s)", f"{metrics_key}.elapsed_seconds"),
                ]
                col_kwargs = {"cols": "6", "sm": "4", "classes": "mb-2"}
                if col_lg is not None:
                    col_kwargs["lg"] = col_lg
                with v3.VRow(dense=True):
                    for label, expr in rows:
                        with v3.VCol(**col_kwargs):
                            html.Div(
                                label,
                                classes="text-caption text-medium-emphasis",
                            )
                            html.Div(
                                "{{ " + expr + " }}",
                                classes="text-body-2 font-weight-medium",
                            )
                    for label, expr in solver_rows:
                        with v3.VCol(v_if=has_solver_key, **col_kwargs):
                            html.Div(
                                label,
                                classes="text-caption text-medium-emphasis",
                            )
                            html.Div(
                                "{{ " + expr + " }}",
                                classes="text-body-2 font-weight-medium",
                            )

                with html.Div(
                    v_if=f"{metrics_key}.phase_counts",
                    classes="mt-2 pt-2 kanam-section-sep d-flex flex-wrap align-center ga-2",
                ):
                    html.Span(
                        "Phases:",
                        classes="text-caption text-medium-emphasis",
                    )
                    v3.VChip(
                        "{{ pname }}: {{ pcount }}",
                        v_for=f"(pcount, pname) in {metrics_key}.phase_counts",
                        key=("pname",),
                        size="x-small",
                        color="primary",
                        variant="tonal",
                    )

    def _build_statistics_panel(
        self,
        *,
        prefix: str,
        metrics_key: str,
        has_solver_key: str,
        refresh_cb: Any,
        select_cell_cb: Any,
        show_scope_toggle: bool = True,
        show_cell_summary_card: bool = True,
    ) -> None:
        """Build the minimalist statistical validation & metrics panel."""
        scope_key = f"{prefix}_stats_scope"
        count_key = f"{prefix}_cell_count"
        boundary_key = f"{prefix}_stats_boundary"
        bins_key = f"{prefix}_stats_bins"
        loading_key = f"{prefix}_stats_loading"
        err_key = f"{prefix}_stats_error"
        sum_key = f"{prefix}_stats_summary"
        plots_key = f"{prefix}_stats_plots"
        per_cell_key = f"{prefix}_stats_per_cell"
        fig_opts_key = f"{prefix}_stats_fig_opts"
        active_fig_key = f"{prefix}_stats_active_fig"
        popout_key = f"{prefix}_stats_popout"
        titles_key = f"{prefix}_stats_plot_titles"
        trigger_name = f"export_{prefix}_stats"
        fig_trigger_name = f"export_{prefix}_stat_figure"
        fname_prefix_js = (
            f"({scope_key} === 'combined' ? 'combined_' + {count_key} + '_rves_stats' : 'cell_stats')"
        )

        # Clean borderless top control strip
        with html.Div(
            classes="d-flex flex-wrap align-center justify-space-between ga-2 mb-3"
        ):
            with html.Div(classes="d-flex flex-wrap align-center ga-2"):
                if show_scope_toggle:
                    with v3.VBtnToggle(
                        v_model=(scope_key, "cell"),
                        mandatory=True,
                        density="compact",
                        color="primary",
                        variant="outlined",
                    ):
                        v3.VBtn("Selected Cell", value="cell", size="x-small")
                        v3.VBtn(
                            f"Combined ({{{{ {count_key} }}}})",
                            value="combined",
                            size="x-small",
                            disabled=(f"{count_key} <= 1",),
                        )

                with v3.VMenu(
                    location="bottom start",
                    close_on_content_click=False,
                ):
                    with v3.Template(v_slot_activator="{ props }"):
                        v3.VBtn(
                            "Settings",
                            size="small",
                            variant="text",
                            prepend_icon="mdi-tune-variant",
                            append_icon="mdi-chevron-down",
                            v_bind="props",
                        )
                    with v3.VCard(min_width="240", classes="pa-3"):
                        v3.VSelect(
                            v_model=(boundary_key, "auto"),
                            items=(
                                [
                                    {"title": "Boundary: Auto", "value": "auto"},
                                    {"title": "Periodic", "value": "periodic"},
                                    {"title": "Non-Periodic", "value": "non_periodic"},
                                ],
                            ),
                            item_title="title",
                            item_value="value",
                            label="Boundary",
                            variant="outlined",
                            density="compact",
                            hide_details=True,
                            classes="mb-2",
                        )
                        v3.VTextField(
                            v_model=(bins_key, 60),
                            label="Radial Bins",
                            type="number",
                            min=10,
                            max=200,
                            variant="outlined",
                            density="compact",
                            hide_details=True,
                        )

                v3.VBtn(
                    icon="mdi-refresh",
                    size="small",
                    variant="text",
                    click=refresh_cb,
                    title="Recompute Statistical Metrics",
                )

            with html.Div(classes="d-flex flex-wrap align-center ga-1"):
                with v3.VMenu(location="bottom end"):
                    with v3.Template(v_slot_activator="{ props }"):
                        v3.VBtn(
                            "Export Metrics",
                            size="small",
                            variant="outlined",
                            prepend_icon="mdi-chart-box-outline",
                            append_icon="mdi-chevron-down",
                            title="Export statistical metrics and summary plots",
                            v_bind="props",
                        )
                    with v3.VList(density="compact", min_width="190"):
                        for label, fmt, mime in (
                            ("Metrics JSON (.json)", "json", "application/json"),
                            ("Metrics CSV (.csv)", "csv", "text/csv"),
                            ("Summary Sheet PNG (.png)", "png", "image/png"),
                            ("Summary Sheet PDF (.pdf)", "pdf", "application/pdf"),
                        ):
                            v3.VListItem(
                                title=label,
                                click=(
                                    f"utils.download({fname_prefix_js} + '.{fmt}', "
                                    f"trigger('{trigger_name}', ['{fmt}']), '{mime}')"
                                ),
                            )

        v3.VProgressLinear(
            v_if=loading_key,
            indeterminate=True,
            color="primary",
            height=4,
            classes="mb-3",
        )
        v3.VAlert(
            v_if=err_key,
            type="error",
            variant="tonal",
            density="compact",
            text=(err_key,),
            classes="mb-3",
        )

        # Unified KPI Summary Strip (single clean card instead of 5 separate boxes)
        with v3.VCard(
            v_if=f"{sum_key}.voronoi_label",
            variant="outlined",
            classes="mb-3 kanam-surface",
        ):
            with v3.VCardText(classes="py-3 px-4"):
                kpis = [
                    (
                        f"{{{{ {sum_key}.voronoi_label }}}}",
                        f"{{{{ {sum_key}.voronoi_cv_str }}}}",
                        f"{sum_key}.scope === 'combined' ? ('Pooled: ' + {sum_key}.voronoi_pooled_str) : ({sum_key}.periodic_label + ' · ' + {sum_key}.dimension + 'D')",
                    ),
                    (
                        "NND1 / R",
                        f"{{{{ {sum_key}.nnd1_str }}}}",
                        f"'NND2: ' + {sum_key}.nnd2_str",
                    ),
                    (
                        "Orientation",
                        f"{{{{ {sum_key}.orientation_str }}}}",
                        "'KS vs CSR'",
                    ),
                    (
                        "RDF & Ripley",
                        f"{{{{ 'G: ' + {sum_key}.g_tail_str }}}}",
                        f"'Peak ' + {sum_key}.g_peak_str + ' · L/R ' + {sum_key}.l_tail_str",
                    ),
                    (
                        "Packing",
                        f"{{{{ 'VF: ' + {sum_key}.realized_vf_str }}}}",
                        f"'R ' + {sum_key}.ref_radius_str + ' · Gap ' + {sum_key}.min_gap_str",
                    ),
                ]
                with v3.VRow(dense=True):
                    for title_expr, value_expr, sub_expr in kpis:
                        with v3.VCol(cols="6", sm="4", md="auto", style="flex: 1 1 160px;"):
                            html.Div(
                                title_expr,
                                classes="text-caption text-medium-emphasis",
                            )
                            html.Div(
                                value_expr,
                                classes="text-subtitle-1 font-weight-bold text-primary",
                            )
                            html.Div(
                                "{{ " + sub_expr + " }}",
                                classes="text-caption text-medium-emphasis",
                            )

        plot_specs = [
            (
                "voronoi",
                "Voronoi Spatial Homogeneity",
                f"{sum_key}.voronoi_cv_str",
                "show_particles",
                "Show Inclusions (2D)",
            ),
            (
                "nnd",
                "Nearest Neighbour Distance PDF (NND1 & NND2)",
                f"{sum_key}.nnd1_str",
                "show_nnd2",
                "Show NND2 Curve",
            ),
            (
                "orientation",
                "Nearest Neighbour Orientation CDF vs CSR",
                f"{sum_key}.orientation_str",
                "show_csr",
                "Show CSR Reference",
            ),
            (
                "ripley",
                "Residual Ripley's K Function L(r) / R",
                f"{sum_key}.l_tail_str",
                "show_csr",
                "Show CSR Reference",
            ),
            (
                "rdf",
                "Radial Distribution Function G(r)",
                f"{sum_key}.g_tail_str",
                "show_csr",
                "Show CSR Reference",
            ),
        ]
        plot_select_items = [
            {"title": title, "value": key}
            for key, title, *_ in plot_specs
        ]
        self.state[titles_key] = {
            key: title for key, title, *_ in plot_specs
        }
        has_plots_expr = f"{plots_key}.voronoi || {plots_key}.nnd"

        # Two-column layout: Column 1 = Selected Diagnostic Plot, Column 2 = Cell Summary
        with v3.VRow(align="stretch", classes="mb-3"):
            plot_col_lg = (
                (f"({scope_key} === 'cell') ? 7 : 12",)
                if show_cell_summary_card
                else 12
            )
            with v3.VCol(v_if=has_plots_expr, cols="12", lg=plot_col_lg):
                with v3.VCard(
                    variant="outlined",
                    classes="kanam-surface fill-height d-flex flex-column",
                ):
                    with html.Div(
                        classes="py-2 px-4 d-flex flex-wrap align-center justify-space-between ga-2"
                    ):
                        with html.Div(
                            classes="d-flex align-center flex-wrap ga-2 flex-grow-1",
                            style="min-width: 0;",
                        ):
                            v3.VSelect(
                                model_value=(active_fig_key, "voronoi"),
                                update_modelValue=(
                                    self.select_stats_figure,
                                    f"['{prefix}', $event]",
                                ),
                                items=(f"{prefix}_stats_plot_items", plot_select_items),
                                item_title="title",
                                item_value="value",
                                label="Diagnostic Plot",
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                                style="min-width: 220px; max-width: 340px;",
                            )
                            for fig_key, _, badge_expr, _, _ in plot_specs:
                                v3.VChip(
                                    "{{ " + badge_expr + " }}",
                                    v_if=f"{active_fig_key} === '{fig_key}' && {badge_expr}",
                                    size="x-small",
                                    variant="tonal",
                                    color="primary",
                                )

                        with html.Div(classes="d-flex align-center ga-1 flex-shrink-0"):
                            v3.VBtn(
                                icon="mdi-fullscreen",
                                size="small",
                                variant="text",
                                title="Maximise figure",
                                click=f"{popout_key} = true",
                            )
                            for fig_key, _, _, special_opt, special_label in plot_specs:
                                with html.Div(
                                    v_if=f"{active_fig_key} === '{fig_key}'",
                                    classes="d-flex align-center ga-1",
                                ):
                                    with v3.VMenu(location="bottom end"):
                                        with v3.Template(v_slot_activator="{ props }"):
                                            v3.VBtn(
                                                icon="mdi-download-outline",
                                                size="small",
                                                variant="text",
                                                title="Download Figure",
                                                v_bind="props",
                                            )
                                        with v3.VList(density="compact"):
                                            for dl_label, dl_fmt, dl_mime in (
                                                ("Download PNG", "png", "image/png"),
                                                ("Download PDF", "pdf", "application/pdf"),
                                                ("Download SVG", "svg", "image/svg+xml"),
                                            ):
                                                v3.VListItem(
                                                    title=dl_label,
                                                    prepend_icon="mdi-file-download-outline",
                                                    click=(
                                                        f"utils.download({fname_prefix_js} + '_{fig_key}.{dl_fmt}', "
                                                        f"trigger('{fig_trigger_name}', ['{fig_key}', '{dl_fmt}']), '{dl_mime}')"
                                                    ),
                                                )
                                    with v3.VMenu(
                                        location="bottom end",
                                        close_on_content_click=False,
                                    ):
                                        with v3.Template(v_slot_activator="{ props }"):
                                            v3.VBtn(
                                                icon="mdi-tune-variant",
                                                size="small",
                                                variant="text",
                                                title="Figure Options",
                                                v_bind="props",
                                            )
                                        with v3.VCard(min_width="230", classes="pa-3"):
                                            html.Div(
                                                "Figure Options",
                                                classes="text-caption font-weight-bold mb-2",
                                            )
                                            v3.VSwitch(
                                                model_value=(
                                                    f"{fig_opts_key}['{fig_key}'].show_grid",
                                                ),
                                                update_modelValue=(
                                                    self.update_stats_figure_option,
                                                    f"['{prefix}', '{fig_key}', 'show_grid', $event]",
                                                ),
                                                label="Show Grid",
                                                color="primary",
                                                density="compact",
                                                hide_details=True,
                                            )
                                            v3.VSwitch(
                                                model_value=(
                                                    f"{fig_opts_key}['{fig_key}'].show_legend",
                                                ),
                                                update_modelValue=(
                                                    self.update_stats_figure_option,
                                                    f"['{prefix}', '{fig_key}', 'show_legend', $event]",
                                                ),
                                                label="Show Legend",
                                                color="primary",
                                                density="compact",
                                                hide_details=True,
                                            )
                                            v3.VSwitch(
                                                model_value=(
                                                    f"{fig_opts_key}['{fig_key}'].{special_opt}",
                                                ),
                                                update_modelValue=(
                                                    self.update_stats_figure_option,
                                                    f"['{prefix}', '{fig_key}', '{special_opt}', $event]",
                                                ),
                                                label=special_label,
                                                color="primary",
                                                density="compact",
                                                hide_details=True,
                                            )
                                            v3.VSelect(
                                                model_value=(
                                                    f"{fig_opts_key}['{fig_key}'].dpi",
                                                ),
                                                update_modelValue=(
                                                    self.update_stats_figure_option,
                                                    f"['{prefix}', '{fig_key}', 'dpi', $event]",
                                                ),
                                                items=([100, 130, 200, 300],),
                                                label="Resolution (DPI)",
                                                variant="outlined",
                                                density="compact",
                                                hide_details=True,
                                                classes="mt-2",
                                            )

                    v3.VDivider()
                    # Directly display the active figure image without extra collapsing
                    with html.Div(
                        classes="pa-4 d-flex align-center justify-center flex-grow-1"
                    ):
                        for fig_key, _, _, _, _ in plot_specs:
                            src_key = f"{plots_key}.{fig_key}"
                            with html.Div(
                                v_if=f"{active_fig_key} === '{fig_key}' && {src_key}",
                                classes="rounded-lg pa-2 d-inline-flex justify-center",
                                style="background-color: #ffffff; max-width: 100%; cursor: zoom-in;",
                                title="Click to pop out figure",
                                click=f"{popout_key} = true",
                            ):
                                html.Img(
                                    src=(src_key,),
                                    style="max-width: 100%; max-height: 460px; width: auto; height: auto; object-fit: contain;",
                                )

            if show_cell_summary_card:
                with v3.VCol(
                    v_if=f"{scope_key} === 'cell'",
                    cols="12",
                    lg=(f"({has_plots_expr}) ? 5 : 12",),
                ):
                    self._build_metrics_card(
                        metrics_key=metrics_key,
                        has_solver_key=has_solver_key,
                        fill_height=True,
                    )

        # Pop-out dialog for enlarged view of the active figure
        with v3.VDialog(v_model=(popout_key, False), max_width="1100"):
            with v3.VCard(classes="kanam-surface"):
                with html.Div(
                    classes="py-2 px-4 d-flex align-center justify-space-between ga-2"
                ):
                    with html.Div(
                        classes="d-flex align-center ga-2 text-truncate",
                        style="min-width: 0;",
                    ):
                        html.Span(
                            "{{ " + f"{titles_key}[{active_fig_key}] || ''" + " }}",
                            classes="text-subtitle-2 font-weight-bold text-truncate",
                        )
                        for fig_key, _, badge_expr, _, _ in plot_specs:
                            v3.VChip(
                                "{{ " + badge_expr + " }}",
                                v_if=f"{active_fig_key} === '{fig_key}' && {badge_expr}",
                                size="x-small",
                                variant="tonal",
                                color="primary",
                            )
                    with html.Div(classes="d-flex align-center ga-1 flex-shrink-0"):
                        with v3.VMenu(location="bottom end"):
                            with v3.Template(v_slot_activator="{ props }"):
                                v3.VBtn(
                                    "Download",
                                    size="small",
                                    variant="text",
                                    prepend_icon="mdi-download-outline",
                                    append_icon="mdi-chevron-down",
                                    v_bind="props",
                                )
                            with v3.VList(density="compact"):
                                for dl_label, dl_fmt, dl_mime in (
                                    ("Download PNG", "png", "image/png"),
                                    ("Download PDF", "pdf", "application/pdf"),
                                    ("Download SVG", "svg", "image/svg+xml"),
                                ):
                                    v3.VListItem(
                                        title=dl_label,
                                        prepend_icon="mdi-file-download-outline",
                                        click=(
                                            f"utils.download({fname_prefix_js} + '_' + {active_fig_key} + '.{dl_fmt}', "
                                            f"trigger('{fig_trigger_name}', [{active_fig_key}, '{dl_fmt}']), '{dl_mime}')"
                                        ),
                                    )
                        v3.VBtn(
                            icon="mdi-close",
                            size="small",
                            variant="text",
                            title="Close",
                            click=f"{popout_key} = false",
                        )
                v3.VDivider()
                with html.Div(classes="pa-4 d-flex justify-center"):
                    with html.Div(
                        classes="rounded-lg pa-2 d-inline-flex justify-center",
                        style="background-color: #ffffff; max-width: 100%;",
                    ):
                        html.Img(
                            src=(f"{plots_key}[{active_fig_key}]",),
                            style="max-width: 100%; max-height: 78vh; width: auto; height: auto; object-fit: contain;",
                        )

        # Combined Mode: Per-Cell Breakdown Table
        with v3.VCard(
            v_if=f"{scope_key} === 'combined' && {per_cell_key}.length > 0",
            variant="outlined",
            classes="mb-3 kanam-surface",
        ):
            v3.VCardTitle(
                "Per-Cell Statistical Breakdown",
                classes="text-subtitle-2 font-weight-bold py-2 px-4",
            )
            v3.VDivider()
            with v3.VCardText(classes="pa-0"):
                with v3.VTable(density="compact"):
                    with html.Thead():
                        with html.Tr():
                            for col_label in (
                                "Cell",
                                "Seed",
                                "N",
                                "VF",
                                "Ref R",
                                "Voronoi CV",
                                "NND1 / R",
                                "NND2 / R",
                                "Theta KS p",
                                "Tail G(r)",
                                "Min Gap",
                                "",
                            ):
                                html.Th(col_label, classes="text-caption font-weight-bold")
                    with html.Tbody():
                        with html.Tr(
                            v_for=f"row in {per_cell_key}",
                            key=("row.pos",),
                        ):
                            html.Td("{{ row.index }}")
                            html.Td("{{ row.seed }}")
                            html.Td("{{ row.num_primary }}")
                            html.Td("{{ row.realized_vf }}")
                            html.Td("{{ row.reference_radius }}")
                            html.Td("{{ row.voronoi_cv }}")
                            html.Td("{{ row.nnd1_norm_mean }}")
                            html.Td("{{ row.nnd2_norm_mean }}")
                            html.Td("{{ row.theta_ks_pvalue }}")
                            html.Td("{{ row.g_tail_mean }}")
                            html.Td("{{ row.min_surface_gap }}")
                            with html.Td():
                                v3.VBtn(
                                    "Inspect",
                                    size="x-small",
                                    variant="text",
                                    color="primary",
                                    click=(select_cell_cb, "[row.pos]"),
                                )


def create_app(server: Any = None) -> KanamApp:
    """
    Instantiate and initialize the Kanam Trame application.

    Parameters
    ----------
    server : trame_server.core.Server or None, optional
        Optional Trame server instance.

    Returns
    -------
    KanamApp
        Configured Trame application ready to serve.
    """
    logging.getLogger("trame_client").setLevel(logging.WARNING)
    logging.getLogger("trame_server").setLevel(logging.WARNING)
    return KanamApp(server=server)


def _is_port_available(host: str, port: int) -> bool:
    """Return True if binding ``(host, port)`` with TCP succeeds."""
    bind_host = "0.0.0.0" if host in ("", "0.0.0.0") else host
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((bind_host, port))
            return True
        except OSError:
            return False


def _find_available_port(
    host: str = "localhost",
    start_port: int = 8080,
    max_attempts: int = 25,
) -> int:
    """Find the first free TCP port starting from ``start_port``."""
    for offset in range(max_attempts):
        candidate = start_port + offset
        if candidate > 65535:
            break
        if _is_port_available(host, candidate):
            return candidate

    bind_host = "0.0.0.0" if host in ("", "0.0.0.0") else host
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((bind_host, 0))
        return int(sock.getsockname()[1])


def _parse_explicit_host(argv: Sequence[str] | None = None) -> str | None:
    """Return the explicit ``--host`` CLI argument if supplied, else ``None``."""
    args = list(sys.argv[1:] if argv is None else argv)
    explicit: str | None = None
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok == "--host" and i + 1 < len(args):
            explicit = args[i + 1]
            i += 2
            continue
        if tok.startswith("--host="):
            explicit = tok.split("=", 1)[1]
        i += 1
    return explicit


def _resolve_bind_host(
    server: Any,
    *,
    host: str | None = None,
    argv: Sequence[str] | None = None,
) -> str:
    """Resolve effective bind host without letting TRAME_DEFAULT_HOST clobber explicit --host."""
    if host is not None:
        return host
    explicit = _parse_explicit_host(argv=argv)
    if explicit is not None:
        return explicit
    options, _ = server.cli.parse_known_args(
        args=list(argv) if argv is not None else None
    )
    opt_host = getattr(options, "host", "localhost")
    if opt_host == "localhost":
        return os.environ.get("TRAME_DEFAULT_HOST", "localhost")
    return str(opt_host)


def _resolve_listen_port(
    server: Any,
    *,
    port: int | None = None,
    host: str | None = None,
    argv: Sequence[str] | None = None,
) -> int:
    """
    Resolve an available TCP port for ``server.start`` without port-in-use crashes.

    Honors explicit ``port`` kwargs or ``--port`` / ``-p`` CLI arguments when the
    port is free (or ``0``), and falls back to the next open port if busy.
    """
    options, _ = server.cli.parse_known_args(args=list(argv) if argv is not None else None)
    eff_host = _resolve_bind_host(server, host=host, argv=argv)
    requested = int(port) if port is not None else int(getattr(options, "port", 8080))
    if requested == 0:
        return 0
    if _is_port_available(eff_host, requested):
        return requested
    fallback = _find_available_port(eff_host, requested + 1)
    print(
        f"[kanam-ui] Port {requested} is already in use; "
        f"using available port {fallback} instead."
    )
    return fallback


def _print_connection_info(server: Any) -> None:
    """Print browser-ready connection URLs (avoiding unclickable 0.0.0.0 links)."""
    options = getattr(server, "server_options", None)
    raw_host = (
        getattr(options, "host", "localhost")
        if options is not None
        else "localhost"
    )
    port = getattr(server, "port", 8080)
    public_host = os.environ.get("KANAM_PUBLIC_HOST", "").strip()
    public_port = os.environ.get("KANAM_PUBLIC_PORT", "").strip() or str(port)
    in_docker = os.environ.get("KANAM_DOCKER") == "1" or os.path.exists("/.dockerenv")
    is_wildcard = raw_host in ("0.0.0.0", "::", "")

    print("\nApp running at:")
    if public_host:
        print(f" - Local:   http://{public_host}:{public_port}/")
        print(f"   (Container listening on {raw_host or '0.0.0.0'}:{port})")
    elif is_wildcard:
        print(f" - Local:   http://127.0.0.1:{public_port}/")
        print(f" - Local:   http://localhost:{public_port}/")
        try:
            host_ip = socket.gethostbyname(socket.gethostname())
            if (
                host_ip
                and not host_ip.startswith("127.")
                and host_ip != "0.0.0.0"
            ):
                print(f" - Network: http://{host_ip}:{port}/")
        except OSError:
            pass
        print(f"   (Listening on all interfaces: {raw_host or '0.0.0.0'}:{port})")
    else:
        print(f" - Local:   http://{raw_host}:{public_port}/")
        if in_docker and raw_host in ("127.0.0.1", "localhost"):
            print(
                "   Note: Binding to loopback inside a container only works with "
                "'--network host'. For '-p 8080:8080', omit '--host' "
                "(and use '-p 127.0.0.1:8080:8080' on the host instead)."
            )
    print(flush=True)


def main(**kwargs: Any) -> None:
    """
    CLI entry point for launching the ``kanam-ui`` web application.

    Automatically resolves a free port when the default or requested port is
    already occupied, prints lifecycle guidance, and delegates to ``server.start``.

    Parameters
    ----------
    **kwargs : Any
        Keyword arguments forwarded directly to ``server.start`` (in addition to
        standard Trame CLI flags such as ``--port``, ``--host``, and ``--server``).
    """
    app = create_app()
    start_kwargs = dict(kwargs)
    resolved_host = _resolve_bind_host(
        app.server,
        host=start_kwargs.get("host"),
    )
    start_kwargs["host"] = resolved_host

    if "port" not in start_kwargs or start_kwargs["port"] is not None:
        resolved_port = _resolve_listen_port(
            app.server,
            port=start_kwargs.get("port"),
            host=resolved_host,
        )
        if resolved_port != 0 or "port" in start_kwargs:
            start_kwargs["port"] = resolved_port

    show_info = start_kwargs.pop("show_connection_info", True)
    reverse_url = getattr(
        app.server.cli.parse_known_args()[0], "reverse_url", None
    )
    if (
        show_info
        and not reverse_url
        and start_kwargs.get("exec_mode", "main") != "task"
    ):
        app.server.controller.on_server_ready.add(
            lambda **_: _print_connection_info(app.server)
        )
    start_kwargs["show_connection_info"] = False

    print("Starting Kanam Studio (keep this terminal open, press Ctrl+C to stop)...")
    app.server.start(**start_kwargs)
