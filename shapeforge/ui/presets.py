"""
Built-in Demo Presets and Reference Links for the ShapeForge UI.
================================================================

Provides self-contained YAML presets and reference URLs displayed on the
Home view and loaded directly into the Generate Studio workspace.
"""

from __future__ import annotations

from dataclasses import dataclass

DOCS_URL: str = "https://shapeforge.readthedocs.io"
REPO_URL: str = "https://github.com/338rajesh/shapeforge"

_CSHAPE_PYTHON_CODE = '''from __future__ import annotations

from typing import Self

import gbox as gb
import numpy as np

from shapeforge import register_shape


@register_shape("cshape")
class CShape(gb.Shape2D):
    """C-shaped inclusion formed by sweeping disk r_small along arc r_curve."""

    def __init__(
        self,
        r_small: float,
        r_curve: float,
        c_theta: float | gb.Angle = 0.0,
        centre=(0.0, 0.0),
        orientation: float | gb.Angle | None = None,
    ):
        self._r_small = float(r_small)
        self._r_curve = float(r_curve)
        self._c_theta = (
            c_theta
            if isinstance(c_theta, gb.Angle)
            else gb.Angle.rad(float(c_theta))
        )
        ori = (
            orientation
            if isinstance(orientation, gb.Angle)
            else gb.Angle.rad(float(orientation or 0.0))
        )
        self._position = gb.shapes_2d.Shape2DPose(centre[0], centre[1], ori)

    @property
    def position(self) -> gb.shapes_2d.Shape2DPose:
        return self._position

    @position.setter
    def position(self, pos) -> None:
        self._position = pos

    @property
    def area(self) -> float:
        ends_area = np.pi * self._r_small**2
        strip_area = 2.0 * self._r_curve * self._r_small * self._c_theta.radians
        return float(ends_area + strip_area)

    def union_of_circles(self) -> gb.CirclesArray:
        th = np.linspace(0, self._c_theta.radians, 20)
        xs = self._r_curve * np.cos(th)
        ys = self._r_curve * np.sin(th)
        points = gb.PointArray2D.from_named_dims(xs=xs, ys=ys)
        points = points.transform(
            dx=self._position.x,
            dy=self._position.y,
            angle=self._position.orientation,
        )
        return gb.CirclesArray(points, np.full_like(th, self._r_small))

    def boundary_points(self) -> np.ndarray:
        th_c = self._c_theta.radians
        r_out = self._r_curve + self._r_small
        r_in = self._r_curve - self._r_small

        th_out = np.linspace(0, th_c, 30)
        phi = np.linspace(th_c, th_c + np.pi, 15)
        th_in = np.linspace(th_c, 0, 30)
        psi = np.linspace(np.pi, 2 * np.pi, 15)

        x_out, y_out = r_out * np.cos(th_out), r_out * np.sin(th_out)
        x_cap_end = self._r_curve * np.cos(th_c) + self._r_small * np.cos(phi)
        y_cap_end = self._r_curve * np.sin(th_c) + self._r_small * np.sin(phi)
        x_in, y_in = r_in * np.cos(th_in), r_in * np.sin(th_in)
        x_cap_start = self._r_curve + self._r_small * np.cos(psi)
        y_cap_start = self._r_small * np.sin(psi)

        xs = np.concatenate(
            [x_out, x_cap_end[1:], x_in[1:], x_cap_start[1:-1]]
        )
        ys = np.concatenate(
            [y_out, y_cap_end[1:], y_in[1:], y_cap_start[1:-1]]
        )

        points = gb.PointArray2D.from_named_dims(xs=xs, ys=ys)
        transformed = points.transform(
            dx=self._position.x,
            dy=self._position.y,
            angle=self._position.orientation,
        )
        return transformed.coordinates

    @property
    def bounding_box(self) -> gb.Bounds2DRectangular:
        pts = self.boundary_points()
        return gb.Bounds2DRectangular(
            float(np.min(pts[:, 0])),
            float(np.min(pts[:, 1])),
            float(np.max(pts[:, 0])),
            float(np.max(pts[:, 1])),
        )

    def clone(self) -> Self:
        c = self.__class__(
            self._r_small,
            self._r_curve,
            self._c_theta.radians,
            (self._position.x, self._position.y),
            self._position.orientation,
        )
        if getattr(self, "is_periodic_copy", False):
            c.is_periodic_copy = True
        return c

    @classmethod
    def from_params(cls, position_params: dict, size_params: dict) -> Self:
        ori = position_params.get("major_axis_angle") or position_params.get(
            "orientation"
        )
        return cls(
            size_params["r_small"],
            size_params["r_curve"],
            size_params["c_theta"],
            centre=(position_params["xc"], position_params["yc"]),
            orientation=ori,
        )

    def to_dict(self) -> dict:
        return {
            "r_small": self._r_small,
            "r_curve": self._r_curve,
            "c_theta": self._c_theta.radians,
            "centre": [self._position.x, self._position.y],
            "orientation": self._position.orientation.radians,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        return cls(
            d["r_small"],
            d["r_curve"],
            d["c_theta"],
            d.get("centre", (0.0, 0.0)),
            d.get("orientation", 0.0),
        )

    @property
    def perimeter(self) -> float:
        return float(
            2.0 * np.pi * self._r_small
            + 2.0 * self._r_curve * self._c_theta.radians
        )

    def contains_point(self, point) -> int:
        return -1
'''


@dataclass(frozen=True, slots=True)
class PresetSpec:
    """
    Self-contained configuration preset for quick UI exploration.

    Parameters
    ----------
    id : str
        Unique preset identifier.
    title : str
        Human-readable preset display title.
    subtitle : str
        Short summary of what the preset demonstrates.
    badge : str
        Short tag shown on Home preset cards.
    yaml_text : str
        Complete YAML configuration text.
    custom_shape_filename : str or None, optional
        Optional Python filename defining custom shapes referenced in ``yaml_text``.
    custom_shape_code : str or None, optional
        Source code for ``custom_shape_filename``.
    """

    id: str
    title: str
    subtitle: str
    badge: str
    yaml_text: str
    custom_shape_filename: str | None = None
    custom_shape_code: str | None = None


PRESETS: dict[str, PresetSpec] = {
    "polydisperse_circles": PresetSpec(
        id="polydisperse_circles",
        title="Polydisperse Circles",
        subtitle="Single periodic 20x20 unit cell with uniform radius distribution.",
        badge="Quick Start",
        yaml_text="""num_cells: 1
metadata:
  title: polydisperse-circles
  rng_seed: 42
  log_level: info

domain:
  shape: rectangle
  bounds:
    x_min: 0.0
    y_min: 0.0
    x_max: 20.0
    y_max: 20.0

shapes:
  - name: Circle
    volume_fraction: 0.35
    params:
      radius: uniform(0.7, 0.6)

packing:
  periodicity: true
  min_gap_ratio: 0.05
  proj_buffer_ratio: 1.0
  adjust_bounds_to_exact_vf: false

solver:
  init_method: sobol
  optimiser:
    name: nmspg
    iter_max: 1000
    iter_memory: 10
    epsilon: 1.0e-6

export:
  output_dir: ./output_circles
  as_array: false
  formats:
    - png
    - json
  background: 0
  facecolor: 255
  image_dimensions: [512, 512]
  dpi: 100
""",
    ),
    "periodic_multiphase": PresetSpec(
        id="periodic_multiphase",
        title="Periodic Multi-Phase (2 Cells)",
        subtitle="Two stochastic realizations combining Circles and oriented Ellipses.",
        badge="Multi-Cell",
        yaml_text="""num_cells: 2
metadata:
  title: dual-phase-composite
  rng_seed: 5
  log_level: info

domain:
  shape: rectangle
  bounds:
    x_min: 0.0
    y_min: 0.0
    x_max: 30.0
    y_max: 30.0

shapes:
  - name: Circle
    volume_fraction: 0.20
    params:
      radius: 1.0
  - name: Ellipse
    volume_fraction: 0.30
    params:
      semi_major_length: 2.0
      semi_minor_length: 1.0
      major_axis_angle: uniform(0.0, 3.14159)

packing:
  periodicity: true
  min_gap_ratio: 0.08
  proj_buffer_ratio: 1.0
  adjust_bounds_to_exact_vf: false

solver:
  init_method: sobol
  optimiser:
    name: nmspg
    iter_max: 1000
    iter_memory: 15
    epsilon: 1.0e-6

export:
  output_dir: ./output_multiphase
  as_array: false
  formats:
    - png
    - json
  background: 0
  facecolor: 255
  image_dimensions: [512, 512]
  dpi: 100
""",
    ),
    "custom_cshape": PresetSpec(
        id="custom_cshape",
        title="Custom C-Shape Composite",
        subtitle="Circles, Ellipses, and user-defined arc CShape via @register_shape.",
        badge="Custom Shape",
        custom_shape_filename="cshape.py",
        custom_shape_code=_CSHAPE_PYTHON_CODE,
        yaml_text="""num_cells: 1
metadata:
  title: custom-cshape-demo
  rng_seed: 5
  log_level: info

domain:
  shape: rectangle
  bounds:
    x_min: 0.0
    y_min: 0.0
    x_max: 30.0
    y_max: 30.0

custom_shapes:
  - "cshape.py"

shapes:
  - name: Circle
    volume_fraction: 0.20
    params:
      radius: 1.0
  - name: Ellipse
    volume_fraction: 0.15
    params:
      semi_major_length: 2.0
      semi_minor_length: 1.0
      major_axis_angle: uniform(0.0, 3.0)
  - name: CShape
    volume_fraction: 0.15
    params:
      r_small: 0.4
      r_curve: 1.0
      c_theta: uniform(1.0, 2.0)

packing:
  periodicity: true
  min_gap_ratio: 0.1
  proj_buffer_ratio: 1.0
  adjust_bounds_to_exact_vf: false

solver:
  init_method: sobol
  optimiser:
    name: nmspg
    iter_max: 1000
    iter_memory: 20
    epsilon: 1.0e-6

export:
  output_dir: ./output_cshape
  as_array: false
  formats:
    - png
    - json
  background: 0
  facecolor: 255
  image_dimensions: [512, 512]
  dpi: 100
""",
    ),
    "periodic_spheres_3d": PresetSpec(
        id="periodic_spheres_3d",
        title="3D Periodic Spheres",
        subtitle="3D cuboid RVE packed with polydisperse spherical inclusions and PBC.",
        badge="3D RVE",
        yaml_text="""num_cells: 1
metadata:
  title: spheres-3d-rve
  rng_seed: 42
  log_level: info

domain:
  shape: cuboid
  bounds:
    x_min: 0.0
    y_min: 0.0
    z_min: 0.0
    x_max: 15.0
    y_max: 15.0
    z_max: 15.0

shapes:
  - name: Sphere
    volume_fraction: 0.25
    params:
      radius: uniform(0.8, 0.5)

packing:
  periodicity: true
  min_gap_ratio: 0.05
  proj_buffer_ratio: 1.0
  adjust_bounds_to_exact_vf: false

solver:
  init_method: sobol
  optimiser:
    name: nmspg
    iter_max: 500
    iter_memory: 10
    epsilon: 1.0e-6

export:
  output_dir: ./output_3d_spheres
  as_array: false
  formats:
    - png
    - json
  background: 20
  facecolor: 235
  image_dimensions: [512, 512]
  dpi: 100
""",
    ),
}
