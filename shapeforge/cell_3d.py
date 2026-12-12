"""
3D Domain, Inclusion Collections, Samplers, and Periodicity Utilities.
======================================================================

Provides 3D cuboid domain bounds (:class:`CellDomain3D`), inclusion containers
(:class:`Inclusions3D`), spatial and parametric samplers (:class:`PositionSampler3D`,
:class:`Inclusion3DSampler`), 26-neighbor periodic boundary copy generation, and
the 3D cell initializer (:func:`initialise_shapes_3d`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any, Self

import numpy as np
from gbox.core.utils import Validator
from scipy import stats

from .config import ShapeConfig
from .registry import ShapeRegistry
from .shapes_3d import Bounds3DCuboid, Shape3D, Shape3DPose, Sphere
from .utils import PI, DistributionSampler, DistributionSpec, get_logger

logger = get_logger(__name__)


def _shape_3d_to_dict(shape: Shape3D) -> dict[str, Any]:
    """Serialize a 3D shape instance into a dictionary."""
    d_inner = shape.to_dict()
    d: dict[str, Any] = {"shape": shape.__class__.__name__.lower(), **d_inner}
    if getattr(shape, "is_periodic_copy", False):
        d["is_periodic_copy"] = True
    return d


def _shape_3d_from_dict(d: dict[str, Any]) -> Shape3D:
    """Deserialize a 3D shape instance from a serialized dictionary."""
    d = dict(d)
    shape_type = Validator.as_string(
        d.pop("shape"), name="shape_from_dict.shape"
    ).lower()
    is_periodic = bool(d.pop("is_periodic_copy", False))
    shape_cls = ShapeRegistry.get(shape_type, dim=3)
    obj = shape_cls.from_dict(d)
    if is_periodic:
        obj.is_periodic_copy = True
    return obj


class CellDomain3D:
    """
    3D cuboid spatial domain bounding a unit cell or RVE.

    Parameters
    ----------
    bounds : Bounds3DCuboid or Mapping[str, float] or Sequence[float]
        Bounding coordinates specified as ``[x_min, y_min, z_min, x_max, y_max, z_max]``
        or a mapping with those six keys.
    """

    __slots__ = ("_bounds",)

    def __init__(
        self,
        bounds: Bounds3DCuboid | Mapping[str, float] | Sequence[float],
    ) -> None:
        if isinstance(bounds, Bounds3DCuboid):
            coerced = bounds
        elif isinstance(bounds, Mapping):
            coerced = Bounds3DCuboid.from_mapping(bounds)
        elif isinstance(bounds, Sequence):
            coerced = Bounds3DCuboid.from_sequence(bounds)
        else:
            raise TypeError(
                f"bounds must be Bounds3DCuboid, Mapping, or Sequence, "
                f"not {type(bounds).__name__}"
            )
        self._bounds: Bounds3DCuboid = coerced

    @property
    def bounds(self) -> Bounds3DCuboid:
        """Copy of the 3D cuboid bounds object."""
        return Bounds3DCuboid.from_mapping(self._bounds.bounds)

    @property
    def domain(self) -> Bounds3DCuboid:
        """Direct internal ``Bounds3DCuboid`` reference."""
        return self._bounds

    @property
    def x_bounds(self) -> tuple[float, float]:
        """Tuple ``(x_min, x_max)``."""
        return self._bounds.x_min, self._bounds.x_max

    @property
    def y_bounds(self) -> tuple[float, float]:
        """Tuple ``(y_min, y_max)``."""
        return self._bounds.y_min, self._bounds.y_max

    @property
    def z_bounds(self) -> tuple[float, float]:
        """Tuple ``(z_min, z_max)``."""
        return self._bounds.z_min, self._bounds.z_max

    @property
    def volume(self) -> float:
        """Total enclosed domain volume."""
        return self._bounds.volume

    @property
    def area(self) -> float:
        """Alias returning total enclosed volume for generic domain helpers."""
        return self._bounds.volume

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """Construct a ``CellDomain3D`` from a dictionary containing ``'bounds'``."""
        d = Validator.as_dict(d, keys=["bounds"], types=[dict])
        return cls(Bounds3DCuboid.from_mapping(d["bounds"]))

    def to_dict(self) -> dict[str, Any]:
        """Serialize domain bounds to a dictionary."""
        return {"bounds": dict(self._bounds.bounds)}


def sphere_intersects_box(
    cx: float,
    cy: float,
    cz: float,
    r: float,
    xmin: float,
    ymin: float,
    zmin: float,
    xmax: float,
    ymax: float,
    zmax: float,
) -> bool:
    """
    Test whether a 3D sphere intersects an axis-aligned cuboid box.

    Returns True iff the minimum Euclidean distance from ``(cx, cy, cz)`` to
    the box is strictly less than ``r``.
    """
    dx = max(xmin - cx, 0.0, cx - xmax)
    dy = max(ymin - cy, 0.0, cy - ymax)
    dz = max(zmin - cz, 0.0, cz - zmax)
    return (dx * dx + dy * dy + dz * dz) < (r * r)


def get_shape_spheres(shape: Shape3D) -> list[tuple[float, float, float, float]]:
    """
    Extract world-frame sphere representations ``(cx, cy, cz, r)`` for a 3D shape.
    """
    return list(shape.union_of_spheres())


def shape_intersects_bounds_3d(
    shape: Shape3D, bounds: Bounds3DCuboid
) -> bool:
    """
    Check whether a 3D shape physically intersects a cuboid domain boundary.
    """
    if not shape.bounding_box.overlaps(bounds):
        return False
    b = bounds.bounds
    xmin, ymin, zmin = b["x_min"], b["y_min"], b["z_min"]
    xmax, ymax, zmax = b["x_max"], b["y_max"], b["z_max"]
    for cx, cy, cz, r in get_shape_spheres(shape):
        if sphere_intersects_box(cx, cy, cz, r, xmin, ymin, zmin, xmax, ymax, zmax):
            return True
    return False


def generate_periodic_copies_3d(
    inclusions: Inclusions3D,
    domain: CellDomain3D,
) -> Inclusions3D:
    """
    Generate periodic ghost copies across the 26 neighboring periodic shifts.
    """
    x_min, x_max = domain.x_bounds
    y_min, y_max = domain.y_bounds
    z_min, z_max = domain.z_bounds
    lx = x_max - x_min
    ly = y_max - y_min
    lz = z_max - z_min

    copies: list[Shape3D] = []
    for shape in inclusions:
        if getattr(shape, "is_periodic_copy", False):
            continue

        bb = shape.bounding_box.bounds
        dx_opts = [0.0]
        if bb["x_min"] < x_min:
            dx_opts.append(lx)
        if bb["x_max"] > x_max:
            dx_opts.append(-lx)

        dy_opts = [0.0]
        if bb["y_min"] < y_min:
            dy_opts.append(ly)
        if bb["y_max"] > y_max:
            dy_opts.append(-ly)

        dz_opts = [0.0]
        if bb["z_min"] < z_min:
            dz_opts.append(lz)
        if bb["z_max"] > z_max:
            dz_opts.append(-lz)

        pos = shape.position
        for dx, dy, dz in product(dx_opts, dy_opts, dz_opts):
            if dx == 0.0 and dy == 0.0 and dz == 0.0:
                continue
            shifted = shape.clone()
            shifted.position = Shape3DPose(
                pos.x + dx,
                pos.y + dy,
                pos.z + dz,
                pos.rx,
                pos.ry,
                pos.rz,
            )
            if shape_intersects_bounds_3d(shifted, domain.domain):
                shifted.is_periodic_copy = True
                copies.append(shifted)

    return Inclusions3D(copies)


class Inclusions3D:
    """
    Container managing a collection of 3D inclusion shapes within a unit cell.

    Supports volume tracking, per-phase grouping, 6-DOF vectorized pose arrays
    of shape ``(N, 6)``, bounding-box overlap queries, and periodic ghost wrapping.
    """

    __slots__ = ("_inclusions", "_strict")

    def __init__(
        self,
        inclusions: Iterable[Shape3D] | None = None,
        strict: bool = False,
    ) -> None:
        self._inclusions: list[Shape3D] = []
        self._strict: bool = strict
        if inclusions:
            self.extend(inclusions)

    def __len__(self) -> int:
        return len(self._inclusions)

    def __iter__(self) -> Iterator[Shape3D]:
        return iter(self._inclusions)

    def __contains__(self, item: object) -> bool:
        return item in self._inclusions

    def add(self, inclusion: Shape3D) -> None:
        """Append a 3D shape instance to the collection."""
        Validator.is_type(inclusion, Shape3D, name="inclusion")
        if self._strict and inclusion in self:
            logger.warning(f"{inclusion} is already in {self}. Not added.")
            return
        self._inclusions.append(inclusion)

    def extend(self, inclusions: Iterable[Shape3D]) -> None:
        """Append all 3D shapes from an iterable."""
        for inc in inclusions:
            self.add(inc)

    @property
    def primary_inclusions(self) -> list[Shape3D]:
        """List containing only primary (non-periodic-copy) inclusions."""
        return [
            inc
            for inc in self._inclusions
            if not getattr(inc, "is_periodic_copy", False)
        ]

    @property
    def periodic_copies(self) -> list[Shape3D]:
        """List containing only periodic ghost copy inclusions."""
        return [
            inc
            for inc in self._inclusions
            if getattr(inc, "is_periodic_copy", False)
        ]

    @property
    def volume(self) -> float:
        """Total enclosed volume of primary inclusions."""
        primary = self.primary_inclusions
        items = primary if primary else self._inclusions
        return float(sum(inc.volume for inc in items))

    @property
    def area(self) -> float:
        """Alias returning total inclusion volume for generic inspection helpers."""
        return self.volume

    def volume_fraction(self, domain_volume: float) -> float:
        """Compute realized inclusion volume fraction ``volume / domain_volume``."""
        if domain_volume <= 0:
            raise ValueError("domain_volume must be greater than zero.")
        return self.volume / domain_volume

    def area_fraction(self, domain_volume: float) -> float:
        """Alias for :meth:`volume_fraction`."""
        return self.volume_fraction(domain_volume)

    def get_by_shape(self, shape: type[Shape3D]) -> list[Shape3D]:
        """Return all inclusions that are instances of ``shape``."""
        return [inc for inc in self._inclusions if isinstance(inc, shape)]

    def get_count(self) -> dict[type[Shape3D], int]:
        """Return per-class inclusion counts."""
        counts: dict[type[Shape3D], int] = defaultdict(int)
        for inc in self._inclusions:
            counts[type(inc)] += 1
        return dict(counts)

    def make_periodic(self, domain: CellDomain3D) -> Self:
        """Return a new ``Inclusions3D`` with wrapped primaries and periodic ghost copies."""
        x_min, x_max = domain.x_bounds
        y_min, y_max = domain.y_bounds
        z_min, z_max = domain.z_bounds
        lx = x_max - x_min
        ly = y_max - y_min
        lz = z_max - z_min

        primary: list[Shape3D] = []
        for shape in self.primary_inclusions:
            pos = shape.position
            wx = float(x_min + ((pos.x - x_min) % lx))
            wy = float(y_min + ((pos.y - y_min) % ly))
            wz = float(z_min + ((pos.z - z_min) % lz))
            s_wrapped = shape.clone()
            s_wrapped.position = Shape3DPose(wx, wy, wz, pos.rx, pos.ry, pos.rz)
            primary.append(s_wrapped)

        copies = generate_periodic_copies_3d(Inclusions3D(primary), domain)
        return self.__class__(primary + list(copies))

    def clear(self) -> None:
        """Remove all inclusions."""
        self._inclusions.clear()

    def clone(self) -> Self:
        """Return a deep copy of the 3D inclusions collection."""
        return self.__class__([inc.clone() for inc in self._inclusions])

    def to_dict(self) -> dict[str, Any]:
        """Serialize all inclusions to a JSON/YAML-compatible dictionary."""
        return {
            "inclusions": [_shape_3d_to_dict(inc) for inc in self._inclusions]
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """Reconstruct an ``Inclusions3D`` collection from a dictionary."""
        d = Validator.as_dict(
            d, key_type_map={"inclusions": Sequence}, reject_extra_keys=True
        )
        return cls([_shape_3d_from_dict(item) for item in d["inclusions"]])

    def get_positions(self, flat: bool = False) -> np.ndarray:
        """
        Extract 6-DOF poses of all inclusions.

        Parameters
        ----------
        flat : bool, optional
            If False (default), returns shape ``(N, 6)`` with columns
            ``[x, y, z, rx, ry, rz]``. If True, returns Fortran-flattened
            shape ``(6 * N,)``.
        """
        if not self._inclusions:
            arr = np.zeros((0, 6), dtype=float)
            return arr.flatten(order="F") if flat else arr
        positions = np.vstack([inc.position.as_array() for inc in self._inclusions])
        return positions.flatten(order="F") if flat else positions

    def set_positions(self, poses: np.ndarray) -> None:
        """Update 6-DOF poses from an array of shape ``(len(self), 6)``."""
        num_inc = len(self)
        arr = np.asarray(poses, dtype=float)
        if arr.shape != (num_inc, 6):
            raise ValueError(
                f"Expected an array of shape ({num_inc}, 6), got {arr.shape}"
            )
        for i in range(num_inc):
            self._inclusions[i].position = Shape3DPose(*arr[i])

    def get_equivalent_sphere_radii(self) -> np.ndarray:
        """Compute volume-equivalent sphere radii $(3V / 4\\pi)^{1/3}$ for all inclusions."""
        return np.array(
            [((3.0 * inc.volume) / (4.0 * PI)) ** (1.0 / 3.0) for inc in self],
            dtype=float,
        )

    def get_bbox_overlap_pairs(self) -> set[tuple[int, int]]:
        """Find all index pairs ``(i, j)`` with $i > j$ whose 3D bounding boxes overlap."""
        n = len(self)
        pairs: set[tuple[int, int]] = set()
        for i in range(n):
            for j in range(i):
                if self._inclusions[i].bounding_box.overlaps(
                    self._inclusions[j].bounding_box
                ):
                    pairs.add((i, j))
        return pairs


@dataclass
class PositionSampler3D:
    """3D stochastic / QMC position and orientation sampler."""

    xc_sampler: DistributionSampler | None = None
    yc_sampler: DistributionSampler | None = None
    zc_sampler: DistributionSampler | None = None
    rx_sampler: DistributionSampler | float | None = None
    ry_sampler: DistributionSampler | float | None = None
    rz_sampler: DistributionSampler | float | None = None
    qmc_sampler: Any | None = None
    bounds: tuple[float, float, float, float, float, float] | None = None

    def sample(self) -> dict[str, Any]:
        """Sample a 3D coordinate dictionary ``{xc, yc, zc[, orientation]}``."""
        out: dict[str, Any] = {}
        if self.qmc_sampler is not None and self.bounds is not None:
            pt = self.qmc_sampler.random(1)[0]
            x_min, x_max, y_min, y_max, z_min, z_max = self.bounds
            out["xc"] = float(x_min + pt[0] * (x_max - x_min))
            out["yc"] = float(y_min + pt[1] * (y_max - y_min))
            out["zc"] = float(z_min + pt[2] * (z_max - z_min))
        else:
            if isinstance(self.xc_sampler, DistributionSampler):
                out["xc"] = float(self.xc_sampler.sample())
            if isinstance(self.yc_sampler, DistributionSampler):
                out["yc"] = float(self.yc_sampler.sample())
            if isinstance(self.zc_sampler, DistributionSampler):
                out["zc"] = float(self.zc_sampler.sample())

        angles = []
        has_ori = False
        for samp in (self.rx_sampler, self.ry_sampler, self.rz_sampler):
            if isinstance(samp, DistributionSampler):
                angles.append(float(samp.sample()))
                has_ori = True
            elif isinstance(samp, (int, float)):
                angles.append(float(samp))
                has_ori = True
            else:
                angles.append(0.0)
        if has_ori:
            out["orientation"] = tuple(angles)
        return out


@dataclass(slots=True)
class Inclusion3DSampler:
    """Combined 3D spatial position and size sampler for registered ``Shape3D`` classes."""

    shape: str | type[Shape3D]
    pos_sampler: PositionSampler3D
    size_samplers: dict[str, float | DistributionSampler]

    def sample(self) -> Shape3D:
        """Draw a single realized ``Shape3D`` instance."""
        pos_params = self.pos_sampler.sample()
        size_params = {
            name: (s.sample() if isinstance(s, DistributionSampler) else float(s))
            for name, s in self.size_samplers.items()
        }
        shape_cls = (
            ShapeRegistry.get(self.shape, dim=3)
            if isinstance(self.shape, str)
            else self.shape
        )
        return shape_cls.from_params(pos_params, size_params)


def _normalize_shape_size_params_3d(
    shape_name: str, params: dict[str, Any]
) -> dict[str, Any]:
    """Normalize parameter aliases for built-in 3D shapes."""
    normalized: dict[str, Any] = {}
    if shape_name == "sphere":
        for k, v in params.items():
            normalized["radius" if k in ("radius", "r") else k] = v
    else:
        normalized = dict(params)
    return normalized


def initialise_shapes_3d(
    cell_domain: CellDomain3D,
    shapes_config: Sequence[ShapeConfig],
    rng: np.random.Generator,
    init_method: str = "uniform",
) -> Inclusions3D:
    """
    Initialize and scatter 3D inclusions across a cuboid domain to satisfy volume fractions.

    Parameters
    ----------
    cell_domain : CellDomain3D
        Host 3D cuboid domain.
    shapes_config : Sequence of ShapeConfig
        Phase specifications defining shape names, target volume fractions, and
        parameter distributions.
    rng : np.random.Generator
        Reproducible NumPy random generator.
    init_method : {'uniform', 'lhs', 'sobol'}, optional
        Spatial sampling strategy (default: ``'uniform'``).

    Returns
    -------
    Inclusions3D
        Collection of initialized 3D inclusions.
    """
    x_min, x_max = cell_domain.x_bounds
    y_min, y_max = cell_domain.y_bounds
    z_min, z_max = cell_domain.z_bounds

    qmc_sampler = None
    method_lower = init_method.lower() if isinstance(init_method, str) else "uniform"
    if method_lower in ("lhs", "latin_hypercube"):
        qmc_sampler = stats.qmc.LatinHypercube(d=3, seed=rng)
    elif method_lower in ("sobol", "sobol_sequence"):
        qmc_sampler = stats.qmc.Sobol(d=3, seed=rng)

    inclusions = Inclusions3D()
    cum_vf = 0.0
    for a_shape_cfg in shapes_config:
        cum_vf += a_shape_cfg.volume_fraction
        if cum_vf > 1.0:
            raise ValueError(
                "Cumulative volume fraction of given shapes exceeds 1.0."
            )

        shape_name = Validator.as_string(a_shape_cfg.name).lower()
        shape_cls = ShapeRegistry.get(shape_name, dim=3)
        is_spherical = issubclass(shape_cls, Sphere)

        raw_params = dict(a_shape_cfg.params)
        rx_sampler: DistributionSampler | float | None = None
        ry_sampler: DistributionSampler | float | None = None
        rz_sampler: DistributionSampler | float | None = None

        if not is_spherical:
            def _to_sampler(spec: Any, default_range: float = 2.0 * PI) -> DistributionSampler | float:
                if spec is None:
                    return DistributionSampler.from_signature(
                        f"uniform(0.0, {default_range})", rng=rng
                    )
                if isinstance(spec, (int, float)):
                    return float(spec)
                if isinstance(spec, DistributionSpec):
                    return DistributionSampler(spec, rng)
                if isinstance(spec, str):
                    return DistributionSampler.from_signature(spec, rng)
                raise TypeError(f"Invalid orientation spec: {spec!r}")

            rx_sampler = _to_sampler(raw_params.pop("rx", None))
            ry_sampler = _to_sampler(raw_params.pop("ry", None))
            rz_sampler = _to_sampler(raw_params.pop("rz", None))

        pos_sampler = PositionSampler3D(
            xc_sampler=DistributionSampler.from_signature(
                f"uniform({x_min}, {x_max - x_min})", rng=rng
            ),
            yc_sampler=DistributionSampler.from_signature(
                f"uniform({y_min}, {y_max - y_min})", rng=rng
            ),
            zc_sampler=DistributionSampler.from_signature(
                f"uniform({z_min}, {z_max - z_min})", rng=rng
            ),
            rx_sampler=rx_sampler,
            ry_sampler=ry_sampler,
            rz_sampler=rz_sampler,
            qmc_sampler=qmc_sampler,
            bounds=(x_min, x_max, y_min, y_max, z_min, z_max),
        )

        size_params_specs = _normalize_shape_size_params_3d(shape_name, raw_params)
        size_samplers: dict[str, float | DistributionSampler] = {}
        for p_name, p_spec in size_params_specs.items():
            if isinstance(p_spec, (int, float)):
                size_samplers[p_name] = float(p_spec)
            elif isinstance(p_spec, DistributionSpec):
                size_samplers[p_name] = DistributionSampler(p_spec, rng)
            elif isinstance(p_spec, str):
                size_samplers[p_name] = DistributionSampler.from_signature(p_spec, rng)
            else:
                raise TypeError(
                    f"Invalid distribution spec type: {type(p_spec).__name__}"
                )

        incl_sampler = Inclusion3DSampler(
            shape=shape_name,
            pos_sampler=pos_sampler,
            size_samplers=size_samplers,
        )

        required_volume = cell_domain.volume * a_shape_cfg.volume_fraction
        cumulative_volume = 0.0
        while cumulative_volume < required_volume:
            inc = incl_sampler.sample()
            inclusions.add(inc)
            cumulative_volume += inc.volume

    return inclusions
