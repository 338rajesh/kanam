"""
Structured Form Schema & YAML Synchronization Helpers for Generate Studio.
=========================================================================

Converts Kanam YAML configurations into a JSON-serializable widget state
dictionary (``cfg_form``) and serializes widget edits back into valid Kanam
YAML text. Discovers geometric parameter schemas for both built-in and
dynamically registered custom shapes.
"""

from __future__ import annotations

import copy
import inspect
from typing import Any

import yaml
from scipy import stats

from ..config import ALLOWABLE_EXPORT_FORMATS
from ..registry import ShapeRegistry
from ..utils import DistributionSpec

LOG_LEVEL_OPTIONS: list[str] = ["debug", "info", "warning", "error"]

DOMAIN_SHAPE_OPTIONS: list[dict[str, str]] = [
    {"title": "Rectangle (2D)", "value": "rectangle"},
    {"title": "Cuboid (3D)", "value": "cuboid"},
]

INIT_METHOD_OPTIONS: list[dict[str, str]] = [
    {"title": "Sobol", "value": "sobol"},
    {"title": "LHS", "value": "lhs"},
    {"title": "Uniform", "value": "uniform"},
]

OPTIMISER_OPTIONS: list[str] = ["nmspg"]

DOF_MODE_OPTIONS: list[dict[str, str]] = [
    {"title": "5-DOF (Axisymmetric)", "value": "5dof"},
    {"title": "6-DOF (Rigid Body)", "value": "6dof"},
]

COLOR_MODE_OPTIONS: list[str] = ["rgb", "grayscale", "binary"]

EXPORT_FORMAT_OPTIONS: list[str] = [
    fmt
    for fmt in (
        "png",
        "jpg",
        "jpeg",
        "pdf",
        "npy",
        "npz",
        "json",
        "jsonl",
        "pkl",
        "pickle",
        "yaml",
        "yml",
        "vtk",
        "vtu",
        "stl",
    )
    if fmt in ALLOWABLE_EXPORT_FORMATS
]

REGULAR_DISTRIBUTIONS: tuple[str, ...] = (
    "uniform",
    "norm",
    "halfnorm",
    "expon",
    "rayleigh",
    "laplace",
    "logistic",
)


def discover_scipy_distributions() -> tuple[list[str], list[str]]:
    """
    Discover all ``scipy.stats`` continuous distributions compatible with
    Kanam's ``<dist>(loc, scale)`` signature (i.e. ``numargs == 0``).

    Returns
    -------
    tuple[list[str], list[str]]
        ``(regular_distributions, rare_distributions)`` lists.
    """
    available: set[str] = set()
    for name in dir(stats):
        obj = getattr(stats, name, None)
        if isinstance(obj, stats.rv_continuous) and getattr(obj, "numargs", -1) == 0:
            available.add(name)

    regular = [d for d in REGULAR_DISTRIBUTIONS if d in available]
    rare = sorted(d for d in available if d not in regular)
    return regular, rare


_REGULAR_DISTS, _RARE_DISTS = discover_scipy_distributions()

DISTRIBUTION_OPTIONS: list[str] = [*_REGULAR_DISTS, *_RARE_DISTS]

PARAM_TYPE_OPTIONS: list[dict[str, Any]] = [
    {"title": "Constant", "value": "Constant"},
    {
        "title": "— Regular Distributions —",
        "value": "__hdr_regular__",
        "props": {"disabled": True},
    },
    *[{"title": d, "value": d} for d in _REGULAR_DISTS],
    {
        "title": "— All scipy.stats —",
        "value": "__hdr_rare__",
        "props": {"disabled": True},
    },
    *[{"title": d, "value": d} for d in _RARE_DISTS],
]

_ANGLE_PARAM_KEYS: frozenset[str] = frozenset(
    {"major_axis_angle", "orientation", "angle", "theta", "c_theta"}
)

_SKIP_INIT_PARAMS: frozenset[str] = frozenset(
    {"self", "centre", "center", "orientation", "major_axis_angle", "angle", "theta"}
)

_BUILTIN_SHAPE_SCHEMAS: dict[str, list[dict[str, Any]]] = {
    "circle": [
        {
            "key": "radius",
            "label": "Radius",
            "default": 1.0,
            "min": 0.05,
            "max": 10.0,
            "step": 0.05,
        },
    ],
    "ellipse": [
        {
            "key": "semi_major_length",
            "label": "Semi-major length",
            "default": 2.0,
            "min": 0.1,
            "max": 10.0,
            "step": 0.05,
        },
        {
            "key": "semi_minor_length",
            "label": "Semi-minor length",
            "default": 1.0,
            "min": 0.1,
            "max": 10.0,
            "step": 0.05,
        },
        {
            "key": "major_axis_angle",
            "label": "Major axis angle (rad)",
            "default": "uniform(0.0, 3.14159)",
            "min": 0.0,
            "max": 6.28319,
            "step": 0.05,
        },
    ],
    "sphere": [
        {
            "key": "radius",
            "label": "Radius",
            "default": 0.8,
            "min": 0.05,
            "max": 10.0,
            "step": 0.05,
        },
    ],
}


def is_3d_domain_shape(shape_name: Any) -> bool:
    """Return True if ``shape_name`` selects a 3D domain (``'cuboid'`` or ``'box'``)."""
    return str(shape_name or "").strip().lower() in ("cuboid", "box")


def format_param_label(key: str) -> str:
    """Convert a snake_case parameter key into a concise display label."""
    return key.replace("_", " ").strip().capitalize()


def build_shape_select_options(dim: int) -> list[dict[str, str]]:
    """
    Build ``VSelect`` items ``[{title, value}]`` for registered shapes in ``dim``.
    """
    options: list[dict[str, str]] = []
    for name in sorted(ShapeRegistry.available_shapes(dim=dim)):
        try:
            cls_obj = ShapeRegistry.get(name, dim=dim)
            title = cls_obj.__name__
        except KeyError:
            title = name.title()
        options.append({"title": title, "value": name})
    return options


def _slider_bounds_for_param(
    key: str,
    value: float,
    loc: float,
    scale: float,
) -> dict[str, float]:
    """Compute sensible slider min/max/step bounds accommodating current values."""
    is_angle = key.strip().lower() in _ANGLE_PARAM_KEYS
    if is_angle:
        max_v = max(6.28319, abs(value) * 1.5, abs(loc) * 1.5, abs(scale) * 1.5)
        return {"min": 0.0, "max": round(max_v, 4), "step": 0.05}

    peak = max(abs(value), abs(loc), abs(scale), 1.0)
    max_v = max(10.0, round(peak * 2.0, 2))
    scale_max = max(5.0, round(max(abs(scale), 1.0) * 2.0, 2))
    loc_min = min(0.0, round(loc - max(5.0, abs(loc)), 2))
    return {
        "min": 0.01,
        "max": max_v,
        "step": 0.05,
        "loc_min": loc_min,
        "loc_max": max_v,
        "scale_max": scale_max,
    }


def make_param_entry(
    key: str,
    raw_val: Any = 1.0,
    *,
    label: str | None = None,
) -> dict[str, Any]:
    """
    Build a structured widget parameter entry from a raw YAML value or default.
    """
    mode = "constant"
    value = 1.0
    dist = "uniform"
    loc = 1.0
    scale = 0.0

    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        value = float(raw_val)
        loc = value
        scale = 0.0
    elif isinstance(raw_val, DistributionSpec):
        mode = "distribution"
        dist = raw_val.distribution
        loc = float(raw_val.loc)
        scale = float(raw_val.scale)
        value = loc
    elif isinstance(raw_val, str):
        try:
            spec = DistributionSpec.from_signature(raw_val.strip())
            mode = "distribution"
            dist = spec.distribution
            loc = float(spec.loc)
            scale = float(spec.scale)
            value = loc
        except Exception:
            try:
                value = float(raw_val)
                loc = value
            except ValueError:
                mode = "constant"
                value = 1.0
                loc = 1.0

    bounds = _slider_bounds_for_param(key, value, loc, scale)
    return {
        "key": key,
        "label": label or format_param_label(key),
        "mode": mode,
        "value": value,
        "dist": dist,
        "loc": loc,
        "scale": scale,
        "min": bounds["min"],
        "max": bounds["max"],
        "step": bounds["step"],
        "loc_min": bounds.get("loc_min", bounds["min"]),
        "loc_max": bounds.get("loc_max", bounds["max"]),
        "scale_max": bounds.get("scale_max", bounds["max"]),
    }


def discover_shape_param_specs(
    shape_name: str,
    *,
    dim: int | None = None,
) -> list[dict[str, Any]]:
    """
    Return default parameter entries for a built-in or registered custom shape.
    """
    key = shape_name.strip().lower()
    if key in _BUILTIN_SHAPE_SCHEMAS:
        return [
            make_param_entry(s["key"], s["default"], label=s["label"])
            for s in _BUILTIN_SHAPE_SCHEMAS[key]
        ]

    discovered: list[dict[str, Any]] = []
    try:
        shape_cls = ShapeRegistry.get(key, dim=dim)
        sig = inspect.signature(shape_cls.__init__)
        for p_name, param in sig.parameters.items():
            if p_name in _SKIP_INIT_PARAMS:
                continue
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            default_val: Any = 1.0
            if isinstance(param.default, (int, float)) and not isinstance(
                param.default, bool
            ):
                default_val = float(param.default) if float(param.default) > 0 else 1.0
            discovered.append(make_param_entry(p_name, default_val))
    except Exception:
        pass

    if not discovered:
        discovered.append(make_param_entry("radius", 1.0))
    return discovered


def _coerce_float(val: Any, default: float) -> float:
    try:
        if isinstance(val, bool):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _coerce_int(val: Any, default: int) -> int:
    try:
        if isinstance(val, bool):
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


def default_config_form(*, dim: int = 2) -> dict[str, Any]:
    """Return a clean default structured config form for 2D or 3D."""
    is_3d = dim == 3
    shape_name = "sphere" if is_3d else "circle"
    return {
        "num_cells": 1,
        "num_workers": 1,
        "metadata": {
            "title": "kanam-demo",
            "rng_seed": 42,
            "log_level": "info",
        },
        "domain": {
            "shape": "cuboid" if is_3d else "rectangle",
            "bounds": {
                "x_min": 0.0,
                "y_min": 0.0,
                "z_min": 0.0,
                "x_max": 15.0 if is_3d else 20.0,
                "y_max": 15.0 if is_3d else 20.0,
                "z_max": 15.0,
            },
        },
        "custom_shapes": [],
        "shapes": [
            {
                "name": shape_name,
                "volume_fraction": 0.25,
                "params": discover_shape_param_specs(shape_name, dim=dim),
            }
        ],
        "packing": {
            "periodicity": True,
            "min_gap_ratio": 0.05,
            "proj_buffer_ratio": 1.0,
            "adjust_bounds_to_exact_vf": False,
        },
        "solver": {
            "init_method": "sobol",
            "optimiser": {
                "name": "nmspg",
                "iter_max": 1000,
                "iter_memory": 10,
                "epsilon": 1.0e-6,
                "f_tol": 1.0e-6,
                "dof_mode": "5dof",
                "iter_key": "iter_max",
                "extra": {},
            },
        },
        "export": {
            "output_dir": "./outputs/demo",
            "bundle": False,
            "save_initial": False,
            "save_convergence_plot": False,
            "color_mode": "rgb",
            "formats": ["png", "json"],
            "background": 0,
            "facecolor": 255,
            "width": 512,
            "height": 512,
            "dpi": 100,
        },
    }


def yaml_text_to_form(yaml_text: str) -> dict[str, Any]:
    """
    Parse YAML configuration text into a structured ``cfg_form`` dictionary.

    Raises
    ------
    ValueError
        If ``yaml_text`` is empty, malformed YAML, or not a YAML mapping.
    """
    if not yaml_text or not yaml_text.strip():
        raise ValueError("YAML configuration cannot be empty.")
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("YAML root must be a mapping/dictionary.")

    base = default_config_form(dim=2)
    meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    dom = raw.get("domain") if isinstance(raw.get("domain"), dict) else {}
    bounds = dom.get("bounds") if isinstance(dom.get("bounds"), dict) else {}
    pack = raw.get("packing") if isinstance(raw.get("packing"), dict) else {}
    solver = raw.get("solver") if isinstance(raw.get("solver"), dict) else {}
    opt = (
        solver.get("optimiser")
        if isinstance(solver.get("optimiser"), dict)
        else {}
    )
    exp = raw.get("export") if isinstance(raw.get("export"), dict) else {}

    dom_shape_raw = str(dom.get("shape", "rectangle")).strip().lower()
    is_3d = is_3d_domain_shape(dom_shape_raw) or (
        "z_min" in bounds or "z_max" in bounds
    )
    if dom_shape_raw in ("cuboid", "box"):
        dom_shape = "cuboid"
    elif dom_shape_raw == "rectangle":
        dom_shape = "rectangle"
    else:
        dom_shape = "cuboid" if is_3d else "rectangle"

    custom_shapes_raw = raw.get("custom_shapes")
    custom_shapes = (
        [str(item) for item in custom_shapes_raw if item is not None]
        if isinstance(custom_shapes_raw, list)
        else []
    )

    shapes_raw = raw.get("shapes")
    parsed_shapes: list[dict[str, Any]] = []
    if isinstance(shapes_raw, list) and shapes_raw:
        for entry in shapes_raw:
            if not isinstance(entry, dict):
                continue
            s_name = str(entry.get("name", "circle")).strip().lower()
            vf = _coerce_float(entry.get("volume_fraction"), 0.2)
            raw_params = (
                entry.get("params")
                if isinstance(entry.get("params"), dict)
                else {}
            )
            param_entries = [
                make_param_entry(str(k), v) for k, v in raw_params.items()
            ]
            if not param_entries:
                param_entries = discover_shape_param_specs(
                    s_name, dim=3 if is_3d else 2
                )
            parsed_shapes.append(
                {
                    "name": s_name,
                    "volume_fraction": round(vf, 4),
                    "params": param_entries,
                }
            )
    if not parsed_shapes:
        parsed_shapes = default_config_form(dim=3 if is_3d else 2)["shapes"]

    iter_key = "max_iter" if "max_iter" in opt and "iter_max" not in opt else "iter_max"
    known_opt_keys = {
        "name",
        "iter_max",
        "max_iter",
        "iter_memory",
        "epsilon",
        "f_tol",
        "dof_mode",
    }
    extra_opt = {k: v for k, v in opt.items() if k not in known_opt_keys}

    img_dims = exp.get("image_dimensions")
    if isinstance(img_dims, (list, tuple)) and len(img_dims) == 2:
        width = _coerce_int(img_dims[0], 512)
        height = _coerce_int(img_dims[1], 512)
    else:
        width, height = 512, 512

    raw_formats = exp.get("formats")
    if isinstance(raw_formats, (list, tuple)):
        formats = [
            str(f).strip().lower().lstrip(".")
            for f in raw_formats
            if isinstance(f, str) and str(f).strip()
        ]
    else:
        formats = list(base["export"]["formats"])

    log_level = str(meta.get("log_level", "info")).strip().lower()
    if log_level not in LOG_LEVEL_OPTIONS:
        log_level = "info"

    init_method = str(solver.get("init_method", "sobol")).strip().lower()
    color_mode = str(exp.get("color_mode", "rgb")).strip().lower()

    return {
        "num_cells": max(1, _coerce_int(raw.get("num_cells"), 1)),
        "num_workers": max(-1, _coerce_int(raw.get("num_workers"), 1)),
        "metadata": {
            "title": str(meta.get("title", "kanam-demo")),
            "rng_seed": _coerce_int(meta.get("rng_seed"), 42),
            "log_level": log_level,
        },
        "domain": {
            "shape": dom_shape,
            "bounds": {
                "x_min": _coerce_float(bounds.get("x_min"), 0.0),
                "y_min": _coerce_float(bounds.get("y_min"), 0.0),
                "z_min": _coerce_float(bounds.get("z_min"), 0.0),
                "x_max": _coerce_float(bounds.get("x_max"), 20.0),
                "y_max": _coerce_float(bounds.get("y_max"), 20.0),
                "z_max": _coerce_float(bounds.get("z_max"), 20.0),
            },
        },
        "custom_shapes": custom_shapes,
        "shapes": parsed_shapes,
        "packing": {
            "periodicity": bool(pack.get("periodicity", True)),
            "min_gap_ratio": _coerce_float(pack.get("min_gap_ratio"), 0.05),
            "proj_buffer_ratio": _coerce_float(pack.get("proj_buffer_ratio"), 1.0),
            "adjust_bounds_to_exact_vf": bool(
                pack.get("adjust_bounds_to_exact_vf", False)
            ),
        },
        "solver": {
            "init_method": init_method,
            "optimiser": {
                "name": str(opt.get("name", "nmspg")),
                "iter_max": max(1, _coerce_int(opt.get("iter_max", opt.get("max_iter")), 1000)),
                "iter_memory": max(1, _coerce_int(opt.get("iter_memory"), 10)),
                "epsilon": _coerce_float(opt.get("epsilon"), 1.0e-6),
                "f_tol": _coerce_float(opt.get("f_tol"), 1.0e-6),
                "dof_mode": str(opt.get("dof_mode", "5dof")),
                "iter_key": iter_key,
                "extra": extra_opt,
            },
        },
        "export": {
            "output_dir": str(exp.get("output_dir", "./outputs/demo")),
            "bundle": bool(exp.get("bundle", False)),
            "save_initial": bool(exp.get("save_initial", False)),
            "save_convergence_plot": bool(exp.get("save_convergence_plot", False)),
            "color_mode": color_mode if color_mode in COLOR_MODE_OPTIONS else "rgb",
            "formats": formats,
            "background": max(0, min(255, _coerce_int(exp.get("background"), 0))),
            "facecolor": max(0, min(255, _coerce_int(exp.get("facecolor"), 255))),
            "width": max(1, width),
            "height": max(1, height),
            "dpi": max(1, _coerce_int(exp.get("dpi"), 100)),
        },
    }


def _display_shape_name(shape_name: str, *, dim: int) -> str:
    """Resolve canonical class name (e.g. ``'Circle'``, ``'CShape'``) for YAML."""
    try:
        return ShapeRegistry.get(shape_name, dim=dim).__name__
    except KeyError:
        return shape_name.title()


def form_to_yaml_dict(form: dict[str, Any]) -> dict[str, Any]:
    """
    Serialize a structured ``cfg_form`` dictionary into a plain Kanam config dict.
    """
    f = copy.deepcopy(form)
    dom = f.get("domain", {})
    dom_shape = str(dom.get("shape", "rectangle")).strip().lower()
    is_3d = is_3d_domain_shape(dom_shape)
    dim = 3 if is_3d else 2
    b = dom.get("bounds", {})
    bounds_dict: dict[str, float] = {
        "x_min": _coerce_float(b.get("x_min"), 0.0),
        "y_min": _coerce_float(b.get("y_min"), 0.0),
    }
    if is_3d:
        bounds_dict["z_min"] = _coerce_float(b.get("z_min"), 0.0)
    bounds_dict["x_max"] = _coerce_float(b.get("x_max"), 20.0)
    bounds_dict["y_max"] = _coerce_float(b.get("y_max"), 20.0)
    if is_3d:
        bounds_dict["z_max"] = _coerce_float(b.get("z_max"), 20.0)

    shapes_list: list[dict[str, Any]] = []
    for s in f.get("shapes", []):
        params_dict: dict[str, Any] = {}
        for p in s.get("params", []):
            p_key = str(p.get("key", "")).strip()
            if not p_key:
                continue
            if p.get("mode") == "distribution":
                dist = str(p.get("dist", "uniform")).strip() or "uniform"
                loc = _coerce_float(p.get("loc"), 1.0)
                scale = max(0.0, _coerce_float(p.get("scale"), 0.0))
                params_dict[p_key] = f"{dist}({loc}, {scale})"
            else:
                params_dict[p_key] = _coerce_float(p.get("value"), 1.0)

        shapes_list.append(
            {
                "name": _display_shape_name(str(s.get("name", "circle")), dim=dim),
                "volume_fraction": round(
                    _coerce_float(s.get("volume_fraction"), 0.2), 4
                ),
                "params": params_dict,
            }
        )

    solver = f.get("solver", {})
    opt = solver.get("optimiser", {})
    iter_key = str(opt.get("iter_key") or "iter_max")
    if iter_key not in ("iter_max", "max_iter"):
        iter_key = "iter_max"
    optimiser_dict: dict[str, Any] = {
        "name": str(opt.get("name", "nmspg")),
        iter_key: max(1, _coerce_int(opt.get("iter_max"), 1000)),
        "iter_memory": max(1, _coerce_int(opt.get("iter_memory"), 10)),
        "epsilon": _coerce_float(opt.get("epsilon"), 1.0e-6),
        "f_tol": _coerce_float(opt.get("f_tol"), 1.0e-6),
    }
    if is_3d:
        optimiser_dict["dof_mode"] = str(opt.get("dof_mode", "5dof"))
    extra_opt = opt.get("extra")
    if isinstance(extra_opt, dict):
        for k, v in extra_opt.items():
            optimiser_dict[k] = v

    meta = f.get("metadata", {})
    pack = f.get("packing", {})
    exp = f.get("export", {})

    out: dict[str, Any] = {
        "num_cells": max(1, _coerce_int(f.get("num_cells"), 1)),
        "num_workers": max(-1, _coerce_int(f.get("num_workers"), 1)),
        "metadata": {
            "title": str(meta.get("title", "kanam-demo")),
            "rng_seed": _coerce_int(meta.get("rng_seed"), 42),
            "log_level": str(meta.get("log_level", "info")),
        },
        "domain": {
            "shape": dom_shape,
            "bounds": bounds_dict,
        },
    }
    custom_shapes = [
        str(c).strip() for c in f.get("custom_shapes", []) if str(c).strip()
    ]
    if custom_shapes:
        out["custom_shapes"] = custom_shapes

    out["shapes"] = shapes_list
    out["packing"] = {
        "periodicity": bool(pack.get("periodicity", True)),
        "min_gap_ratio": _coerce_float(pack.get("min_gap_ratio"), 0.05),
        "proj_buffer_ratio": _coerce_float(pack.get("proj_buffer_ratio"), 1.0),
        "adjust_bounds_to_exact_vf": bool(
            pack.get("adjust_bounds_to_exact_vf", False)
        ),
    }
    out["solver"] = {
        "init_method": str(solver.get("init_method", "sobol")),
        "optimiser": optimiser_dict,
    }
    out["export"] = {
        "output_dir": str(exp.get("output_dir", "./outputs/demo")),
        "bundle": bool(exp.get("bundle", False)),
        "save_initial": bool(exp.get("save_initial", False)),
        "save_convergence_plot": bool(exp.get("save_convergence_plot", False)),
        "color_mode": str(exp.get("color_mode", "rgb")),
        "formats": list(exp.get("formats", ["png", "json"])),
        "background": max(0, min(255, _coerce_int(exp.get("background"), 0))),
        "facecolor": max(0, min(255, _coerce_int(exp.get("facecolor"), 255))),
        "image_dimensions": [
            max(1, _coerce_int(exp.get("width"), 512)),
            max(1, _coerce_int(exp.get("height"), 512)),
        ],
        "dpi": max(1, _coerce_int(exp.get("dpi"), 100)),
    }
    return out


def form_to_yaml_text(form: dict[str, Any]) -> str:
    """Serialize a structured ``cfg_form`` dictionary into formatted YAML text."""
    return yaml.safe_dump(
        form_to_yaml_dict(form),
        sort_keys=False,
        default_flow_style=False,
    )
