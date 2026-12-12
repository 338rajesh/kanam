"""
3D Geometric Primitives, Bounds, and Shape Abstractions for ShapeForge.
========================================================================

Provides 3D cuboid domain bounds (:class:`Bounds3DCuboid`), 6-DOF pose
containers (:class:`Shape3DPose`), the abstract :class:`Shape3D` base class
(designed for both spherical and future non-spherical 3D inclusions), and
the built-in :class:`Sphere` inclusion class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import gbox as gb
import numpy as np
from gbox.core.utils import Validator

from .utils import PI


def euler_xyz_rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """
    Compute the $3 \\times 3$ extrinsic XYZ (equivalently $R_z R_y R_x$) rotation matrix.

    Parameters
    ----------
    rx : float
        Rotation angle around the x-axis in radians.
    ry : float
        Rotation angle around the y-axis in radians.
    rz : float
        Rotation angle around the z-axis in radians.

    Returns
    -------
    np.ndarray
        Orthonormal $3 \\times 3$ rotation matrix.
    """
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    return np.array(
        [
            [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
            [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
            [-sy, cy * sx, cx * cy],
        ],
        dtype=float,
    )


@dataclass(slots=True)
class Shape3DPose:
    """
    Rigid-body 6-DOF pose container for 3D inclusions.

    Stores translational center coordinates ``(x, y, z)`` along with Euler
    orientation angles ``(rx, ry, rz)`` in radians so both isotropic spheres and
    anisotropic non-spherical 3D shapes share a uniform pose representation.

    Parameters
    ----------
    x : float, optional
        Center x-coordinate (default: 0.0).
    y : float, optional
        Center y-coordinate (default: 0.0).
    z : float, optional
        Center z-coordinate (default: 0.0).
    rx : float, optional
        X-axis rotation angle in radians (default: 0.0).
    ry : float, optional
        Y-axis rotation angle in radians (default: 0.0).
    rz : float, optional
        Z-axis rotation angle in radians (default: 0.0).
    """

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0

    def __post_init__(self) -> None:
        self.x = float(self.x)
        self.y = float(self.y)
        self.z = float(self.z)
        self.rx = float(self.rx)
        self.ry = float(self.ry)
        self.rz = float(self.rz)

    @property
    def centre(self) -> tuple[float, float, float]:
        """Return translational center ``(x, y, z)``."""
        return (self.x, self.y, self.z)

    @property
    def angles(self) -> tuple[float, float, float]:
        """Return Euler orientation angles ``(rx, ry, rz)`` in radians."""
        return (self.rx, self.ry, self.rz)

    def rotation_matrix(self) -> np.ndarray:
        """Return the $3 \\times 3$ rotation matrix for ``(rx, ry, rz)``."""
        return euler_xyz_rotation_matrix(self.rx, self.ry, self.rz)

    def as_array(self) -> np.ndarray:
        """Return 1D vector ``[x, y, z, rx, ry, rz]``."""
        return np.array(
            [self.x, self.y, self.z, self.rx, self.ry, self.rz], dtype=float
        )

    @classmethod
    def coerce(cls, value: Shape3DPose | Sequence[float]) -> Shape3DPose:
        """Convert a ``Shape3DPose`` or 3-/6-element sequence into a ``Shape3DPose``."""
        if isinstance(value, cls):
            return cls(value.x, value.y, value.z, value.rx, value.ry, value.rz)
        arr = [float(v) for v in value]
        if len(arr) == 3:
            return cls(arr[0], arr[1], arr[2], 0.0, 0.0, 0.0)
        if len(arr) == 6:
            return cls(*arr)
        raise ValueError(
            f"Expected Shape3DPose or 3-/6-element sequence, got length {len(arr)}."
        )


class Bounds3DCuboid(gb.Bounds):
    """
    Axis-aligned 3D cuboid spatial boundary container.

    Parameters
    ----------
    x_min : float
        Minimum x-coordinate.
    y_min : float
        Minimum y-coordinate.
    z_min : float
        Minimum z-coordinate.
    x_max : float
        Maximum x-coordinate (must be $> x_{\\min}$).
    y_max : float
        Maximum y-coordinate (must be $> y_{\\min}$).
    z_max : float
        Maximum z-coordinate (must be $> z_{\\min}$).

    Raises
    ------
    ValueError
        If any maximum bound is less than or equal to its corresponding minimum bound.
    """

    __slots__ = ("_x_max", "_x_min", "_y_max", "_y_min", "_z_max", "_z_min")

    def __init__(
        self,
        x_min: float,
        y_min: float,
        z_min: float,
        x_max: float,
        y_max: float,
        z_max: float,
    ) -> None:
        super().__init__()
        self._x_min = Validator.as_float(x_min, name="x_min")
        self._y_min = Validator.as_float(y_min, name="y_min")
        self._z_min = Validator.as_float(z_min, name="z_min")
        self._x_max = Validator.as_float(
            x_max, low=self._x_min, closed_bounds=False, name="x_max"
        )
        self._y_max = Validator.as_float(
            y_max, low=self._y_min, closed_bounds=False, name="y_max"
        )
        self._z_max = Validator.as_float(
            z_max, low=self._z_min, closed_bounds=False, name="z_max"
        )

    @property
    def x_min(self) -> float:
        return self._x_min

    @property
    def y_min(self) -> float:
        return self._y_min

    @property
    def z_min(self) -> float:
        return self._z_min

    @property
    def x_max(self) -> float:
        return self._x_max

    @property
    def y_max(self) -> float:
        return self._y_max

    @property
    def z_max(self) -> float:
        return self._z_max

    @property
    def bounds(self) -> dict[str, float]:
        """Return bounds mapping ``{x_min, y_min, z_min, x_max, y_max, z_max}``."""
        return self.to_dict()

    @property
    def dimensions(self) -> tuple[float, float, float]:
        """Return cuboid edge lengths ``(Lx, Ly, Lz)``."""
        return (
            self._x_max - self._x_min,
            self._y_max - self._y_min,
            self._z_max - self._z_min,
        )

    @property
    def volume(self) -> float:
        """Compute total enclosed cuboid volume $L_x L_y L_z$."""
        lx, ly, lz = self.dimensions
        return float(lx * ly * lz)

    @classmethod
    def from_sequence(cls, s: Sequence[float]) -> Self:
        """
        Construct from a 6-element sequence ``(x_min, y_min, z_min, x_max, y_max, z_max)``.
        """
        vals = Validator.as_sequence(s, ele_type=(int, float), length=6, name="bounds")
        return cls(*[float(v) for v in vals])

    @classmethod
    def from_mapping(cls, d: Mapping[str, float]) -> Self:
        """
        Construct from a mapping with keys ``x_min, y_min, z_min, x_max, y_max, z_max``.
        """
        data = Validator.as_dict(
            dict(d),
            keys=["x_min", "y_min", "z_min", "x_max", "y_max", "z_max"],
            types=[(int, float)] * 6,
            reject_extra_keys=True,
            name="bounds",
        )
        return cls(**data)

    def to_dict(self) -> dict[str, float]:
        """Serialize bounds to a dictionary."""
        return {
            "x_min": self._x_min,
            "y_min": self._y_min,
            "z_min": self._z_min,
            "x_max": self._x_max,
            "y_max": self._y_max,
            "z_max": self._z_max,
        }

    def overlaps(self, bb: gb.Bounds) -> bool:
        """Return True if this cuboid overlaps another ``Bounds3DCuboid``."""
        other = bb.bounds
        return (
            self._x_min < other["x_max"]
            and self._x_max > other["x_min"]
            and self._y_min < other["y_max"]
            and self._y_max > other["y_min"]
            and self._z_min < other["z_max"]
            and self._z_max > other["z_min"]
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Bounds3DCuboid):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        return (
            f"Bounds3DCuboid(x_min={self._x_min}, y_min={self._y_min}, "
            f"z_min={self._z_min}, x_max={self._x_max}, y_max={self._y_max}, "
            f"z_max={self._z_max})"
        )


class Shape3D(ABC):
    """
    Abstract base class for all 3D inclusions in ShapeForge.

    Designed so built-in spherical inclusions and future non-spherical
    inclusions (ellipsoids, cylinders, capsules, or user-defined custom shapes)
    share a uniform geometric, optimization, serialization, and visualization
    contract via :meth:`union_of_spheres`.
    """

    @property
    @abstractmethod
    def position(self) -> Shape3DPose:
        """Current 6-DOF pose of the shape."""

    @position.setter
    @abstractmethod
    def position(self, pos: Shape3DPose | Sequence[float]) -> None:
        """Update the shape's 6-DOF pose."""

    @property
    @abstractmethod
    def volume(self) -> float:
        """Enclosed 3D volume of the shape."""

    @property
    @abstractmethod
    def bounding_box(self) -> Bounds3DCuboid:
        """Axis-aligned 3D bounding cuboid in world coordinates."""

    @abstractmethod
    def union_of_spheres(self) -> list[tuple[float, float, float, float]]:
        """
        Represent the shape as a union of approximating world-frame spheres.

        Returns
        -------
        list of tuple of (float, float, float, float)
            Sequence of ``(cx, cy, cz, radius)`` spheres in world coordinates.
        """

    @abstractmethod
    def clone(self) -> Self:
        """Create an independent deep copy of this 3D shape."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize shape parameters and pose to a dictionary."""

    @classmethod
    @abstractmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """Reconstruct a 3D shape instance from a serialized dictionary."""

    @classmethod
    @abstractmethod
    def from_params(
        cls,
        position_params: Mapping[str, Any],
        size_params: Mapping[str, Any],
    ) -> Self:
        """Instantiate the shape from sampled position and size dictionaries."""


class Sphere(Shape3D):
    """
    3D spherical inclusion geometry.

    Parameters
    ----------
    radius : float
        Sphere radius ($r > 0$).
    centre : Sequence[float], optional
        3D center coordinates ``(x, y, z)`` (default: ``(0.0, 0.0, 0.0)``).
    orientation : Sequence[float] or None, optional
        Optional Euler angles ``(rx, ry, rz)`` in radians (default: None -> zero angles).

    Raises
    ------
    ValueError
        If ``radius <= 0`` or ``centre`` does not have length 3.
    """

    __slots__ = ("_position", "_radius", "is_periodic_copy")

    def __init__(
        self,
        radius: float,
        centre: Sequence[float] = (0.0, 0.0, 0.0),
        orientation: Sequence[float] | None = None,
    ) -> None:
        self._radius: float = Validator.as_float(
            radius, low=0.0, closed_bounds=False, name="radius"
        )
        c_seq = Validator.as_sequence(
            centre, ele_type=(int, float), length=3, name="centre"
        )
        if orientation is not None:
            o_seq = Validator.as_sequence(
                orientation, ele_type=(int, float), length=3, name="orientation"
            )
            rx, ry, rz = float(o_seq[0]), float(o_seq[1]), float(o_seq[2])
        else:
            rx, ry, rz = 0.0, 0.0, 0.0

        self._position: Shape3DPose = Shape3DPose(
            float(c_seq[0]), float(c_seq[1]), float(c_seq[2]), rx, ry, rz
        )
        self.is_periodic_copy: bool = False

    @property
    def radius(self) -> float:
        """Sphere radius."""
        return self._radius

    @property
    def centre(self) -> tuple[float, float, float]:
        """Center coordinates ``(x, y, z)``."""
        return self._position.centre

    @property
    def position(self) -> Shape3DPose:
        """6-DOF pose container."""
        return self._position

    @position.setter
    def position(self, pos: Shape3DPose | Sequence[float]) -> None:
        self._position = Shape3DPose.coerce(pos)

    @property
    def volume(self) -> float:
        """Volume of the sphere $\\frac{4}{3} \\pi r^3$."""
        return float((4.0 / 3.0) * PI * (self._radius**3))

    @property
    def surface_area(self) -> float:
        """Surface area of the sphere $4 \\pi r^2$."""
        return float(4.0 * PI * (self._radius**2))

    @property
    def bounding_box(self) -> Bounds3DCuboid:
        """Axis-aligned bounding cuboid around the sphere."""
        x, y, z = self._position.x, self._position.y, self._position.z
        r = self._radius
        return Bounds3DCuboid(x - r, y - r, z - r, x + r, y + r, z + r)

    def union_of_spheres(self) -> list[tuple[float, float, float, float]]:
        """Return single-sphere decomposition ``[(x, y, z, radius)]``."""
        return [
            (
                self._position.x,
                self._position.y,
                self._position.z,
                self._radius,
            )
        ]

    def clone(self) -> Self:
        """Create an independent copy preserving radius, pose, and periodicity flag."""
        copied = self.__class__(
            self._radius,
            centre=self._position.centre,
            orientation=self._position.angles,
        )
        if getattr(self, "is_periodic_copy", False):
            copied.is_periodic_copy = True
        return copied

    def to_dict(self) -> dict[str, Any]:
        """Serialize sphere parameters and pose to a dictionary."""
        return {
            "radius": self._radius,
            "centre": [self._position.x, self._position.y, self._position.z],
            "orientation": [
                self._position.rx,
                self._position.ry,
                self._position.rz,
            ],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """Reconstruct a ``Sphere`` from a serialized dictionary."""
        return cls(
            radius=float(d["radius"]),
            centre=d.get("centre", (0.0, 0.0, 0.0)),
            orientation=d.get("orientation"),
        )

    @classmethod
    def from_params(
        cls,
        position_params: Mapping[str, Any],
        size_params: Mapping[str, Any],
    ) -> Self:
        """Instantiate a ``Sphere`` from sampled position and size parameters."""
        radius = size_params.get("radius", size_params.get("r"))
        if radius is None:
            raise KeyError("Sphere requires 'radius' (or 'r') in size_params.")
        centre = (
            float(position_params.get("xc", 0.0)),
            float(position_params.get("yc", 0.0)),
            float(position_params.get("zc", 0.0)),
        )
        return cls(radius=float(radius), centre=centre)

    def __repr__(self) -> str:
        return f"Sphere(radius={self._radius}, centre={self._position.centre})"


SHAPES_3D_MAPPING: dict[str, type[Shape3D]] = {
    "sphere": Sphere,
}
