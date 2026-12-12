"""
Overlap potential formulation and spatial contact evaluation.
=============================================================

Defines the mathematical contact potential and analytic gradient evaluation
for multi-body shape arrangements in 2D bounded or periodic domains.

Each geometric shape is represented as a union of bounding disks
(obtained via ``shape.union_of_circles()``). Inter-particle penetration is
evaluated using accelerated $k$-d tree spatial queries (``scipy.spatial.cKDTree``)
with periodic toroidal distance metrics when periodicity is enabled.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from gbox.shapes.shapes_2d import Shape2DPose
from scipy.spatial import cKDTree

from .cell import (
    CellDomain,
    CellDomain2D,
    CellDomain3D,
    Inclusions,
    Inclusions2D,
    Inclusions3D,
)
from .optim import OptimisationProblem
from .shapes_3d import Shape3DPose
from .utils import PI


class ShapesOverlap(OptimisationProblem):
    """
    Base optimization problem formulation for multi-body overlap minimization.

    Parameters
    ----------
    domain : CellDomain
        Spatial bounding domain.
    shapes : Inclusions
        Collection of inclusions to be packed.
    periodicity : bool, optional
        Whether to enforce periodic boundary conditions across domain edges
        (default: False).
    buffer_thickness_ratio : float, optional
        Minimum surface-to-surface gap buffer specified as a fraction of each
        shape's equivalent circle radius (default: 0.05).
    proj_buffer_ratio : float, optional
        Buffer ratio used for boundary clipping in non-periodic domains
        (default: 2.0).
    rng : np.random.Generator, optional
        NumPy random number generator for randomized projection damping.
        If None, ``np.random.default_rng()`` is used.

    Attributes
    ----------
    num_inclusions : int
        Number of inclusions in the system.
    periodicity : bool
        Flag indicating whether boundary conditions are periodic.
    x0 : np.ndarray
        Flattened initial pose vector of shape ``(3 * N,)``.
    """

    def __init__(
        self,
        domain: CellDomain,
        shapes: Inclusions,
        *,
        periodicity: bool = False,
        buffer_thickness_ratio: float = 0.05,
        proj_buffer_ratio: float = 2.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        self.num_inclusions: int = len(shapes)
        self.periodicity: bool = periodicity
        self.x0: np.ndarray = shapes.get_positions(flat=True)

        self.shapes: Inclusions = shapes
        self.domain: CellDomain = domain
        self.buffer_thickness_ratio: float = buffer_thickness_ratio
        self.proj_buffer_ratio: float = proj_buffer_ratio
        self.rng: np.random.Generator = (
            rng if rng is not None else np.random.default_rng()
        )

    def _as_flat(self, x: np.ndarray) -> np.ndarray:
        """
        Flatten an $(N, 3)$ pose matrix into a $1$D Fortran-ordered vector.

        Parameters
        ----------
        x : np.ndarray
            Matrix of shape ``(N, 3)`` where columns represent $x$, $y$, $\\theta$.

        Returns
        -------
        np.ndarray
            Flattened 1D array of shape ``(3 * N,)``.
        """
        return x.flatten(order="F")

    def _as_matrix(self, x: np.ndarray) -> np.ndarray:
        """
        Reshape a $1$D flattened vector of length $3N$ into an $(N, 3)$ pose matrix.

        Parameters
        ----------
        x : np.ndarray
            Flattened 1D parameter array of shape ``(3 * N,)``.

        Returns
        -------
        np.ndarray
            Matrix of shape ``(N, 3)``.
        """
        return x.reshape(self.num_inclusions, -1, order="F")


class CellShapes2DOverlap(ShapesOverlap):
    r"""
    Overlap penalty cost and analytic gradient for 2D cell packing.

    Approximates each inclusion as a union of body-frame disks. Computes the
    aggregate overlap potential:

    $$f(x) = \sum_{k < l} \max\left(0, (r_k^{\text{eff}} + r_l^{\text{eff}}) - d_{kl}\right)^2$$

    and its analytic gradient $\nabla f(x) = [\nabla_x f, \nabla_y f, \nabla_\theta f]$
    via the kinematic chain rule.

    Parameters
    ----------
    domain : CellDomain2D
        The 2D rectangular domain.
    shapes : Inclusions2D
        The collection of 2D inclusions to arrange.
    periodicity : bool, optional
        Whether periodic toroidal boundary conditions are enabled (default: False).
    buffer_thickness_ratio : float, optional
        Buffer gap fraction applied to effective radii (default: 0.05).
    proj_buffer_ratio : float, optional
        Projection boundary buffer ratio for non-periodic domains (default: 2.0).
    rng : np.random.Generator, optional
        Random generator for projection damping. If None, default generator is used.

    Examples
    --------
    >>> import gbox as gb
    >>> from shapeforge.cell import CellDomain2D, Inclusions2D
    >>> from shapeforge.overlap_optim import CellShapes2DOverlap
    >>> domain = CellDomain2D([0, 0, 10, 10])
    >>> shapes = Inclusions2D([gb.Circle(1.0, centre=[2, 2]), gb.Circle(1.0, centre=[2.5, 2])])
    >>> prob = CellShapes2DOverlap(domain, shapes)
    >>> cost = prob.func(prob.x0)
    >>> cost > 0.0
    True
    """

    def __init__(
        self,
        domain: CellDomain2D,
        shapes: Inclusions2D,
        *,
        periodicity: bool = False,
        buffer_thickness_ratio: float = 0.05,
        proj_buffer_ratio: float = 2.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            domain,
            shapes,
            periodicity=periodicity,
            buffer_thickness_ratio=buffer_thickness_ratio,
            proj_buffer_ratio=proj_buffer_ratio,
            rng=rng,
        )
        bounds_dict = domain.bounds.to_dict()
        self._xmin: float = float(bounds_dict["x_min"])
        self._xmax: float = float(bounds_dict["x_max"])
        self._ymin: float = float(bounds_dict["y_min"])
        self._ymax: float = float(bounds_dict["y_max"])
        self._Lx: float = self._xmax - self._xmin
        self._Ly: float = self._ymax - self._ymin
        self._boxsize: np.ndarray | None = (
            np.array([self._Lx, self._Ly], dtype=float)
            if periodicity
            else None
        )

        if self.periodicity:
            self.x0 = self.projection(self.x0)

        equivalent_circle_radii = shapes.get_equivalent_circle_radii()
        self._ssd: np.ndarray = equivalent_circle_radii * buffer_thickness_ratio
        self._radii: np.ndarray = equivalent_circle_radii

        self._templates: list[np.ndarray] = self._build_templates()
        self._build_circle_arrays()
        self._cache_x: np.ndarray | None = None
        self._cache: tuple[float, np.ndarray] | None = None

    def _build_circle_arrays(self) -> None:
        """Precompute flattened circle attributes for vectorized cKDTree queries."""
        shape_idx_list = []
        px_list = []
        py_list = []
        r_list = []
        ssd_list = []
        for i, tpl in enumerate(self._templates):
            for row in tpl:
                shape_idx_list.append(i)
                px_list.append(row[0])
                py_list.append(row[1])
                r_list.append(row[2])
                ssd_list.append(self._ssd[i])

        self._shape_idx = np.array(shape_idx_list, dtype=int)
        self._local_px = np.array(px_list, dtype=float)
        self._local_py = np.array(py_list, dtype=float)
        self._circle_radii = np.array(r_list, dtype=float)
        self._circle_ssds = np.array(ssd_list, dtype=float)
        self._circle_eff_radii = self._circle_radii + self._circle_ssds

        if len(self._circle_eff_radii) >= 2:
            sorted_eff = np.sort(self._circle_eff_radii)
            self._max_reach = float(sorted_eff[-1] + sorted_eff[-2])
        elif len(self._circle_eff_radii) == 1:
            self._max_reach = float(2.0 * self._circle_eff_radii[0])
        else:
            self._max_reach = 0.0

    def _build_templates(self) -> list[np.ndarray]:
        """
        Extract body-frame circle representations $(c_x, c_y, r)$ at pose $(0, 0, 0)$.

        Returns
        -------
        list of np.ndarray
            List of template arrays for each shape, where each array has shape
            ``(M_i, 3)``.
        """
        templates = []
        for shape in self.shapes:
            original_pose = shape.position
            shape.position = Shape2DPose(0.0, 0.0, 0.0)
            circles = [
                (c.centre[0], c.centre[1], c.radius)
                for c in shape.union_of_circles()
            ]
            shape.position = original_pose
            templates.append(np.asarray(circles, dtype=float))
        return templates

    def _circles_at(
        self, positions: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Transform body-frame circles to world coordinates for given poses.

        Parameters
        ----------
        positions : np.ndarray
            Matrix of poses with shape ``(N, 3)``.

        Returns
        -------
        list of tuple
            List of tuples ``(world_cx, world_cy, radii)`` per shape.
        """
        out = []
        for (x, y, th), tpl in zip(positions, self._templates):
            c, s = np.cos(th), np.sin(th)
            px, py, r = tpl[:, 0], tpl[:, 1], tpl[:, 2]
            out.append((x + c * px - s * py, y + s * px + c * py, r))
        return out

    def _evaluate(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Evaluate cost and analytic gradient jointly, caching on parameter array `x`.

        Parameters
        ----------
        x : np.ndarray
            Flattened pose vector of shape ``(3 * N,)``.

        Returns
        -------
        tuple of (float, np.ndarray)
            Tuple containing the scalar overlap cost and 1D gradient array.
        """
        x = np.asarray(x, dtype=float)
        if self._cache_x is not None and np.array_equal(x, self._cache_x):
            return self._cache

        pos = self._as_matrix(x)
        N = self.num_inclusions
        K = len(self._shape_idx)

        xs = pos[:, 0]
        ys = pos[:, 1]
        ths = pos[:, 2]

        c_th = np.cos(ths)
        s_th = np.sin(ths)

        # Vectorized world-frame circle centres across all shapes
        cx = (
            xs[self._shape_idx]
            + c_th[self._shape_idx] * self._local_px
            - s_th[self._shape_idx] * self._local_py
        )
        cy = (
            ys[self._shape_idx]
            + s_th[self._shape_idx] * self._local_px
            + c_th[self._shape_idx] * self._local_py
        )

        if self.periodicity:
            cx_tree = np.mod(cx - self._xmin, self._Lx)
            cx_tree = np.clip(cx_tree, 0.0, np.nextafter(self._Lx, 0.0))
            cy_tree = np.mod(cy - self._ymin, self._Ly)
            cy_tree = np.clip(cy_tree, 0.0, np.nextafter(self._Ly, 0.0))
            pts = np.column_stack((cx_tree, cy_tree))
            tree = cKDTree(pts, boxsize=self._boxsize)
        else:
            pts = np.column_stack((cx, cy))
            tree = cKDTree(pts)

        pairs = tree.query_pairs(r=self._max_reach, output_type="ndarray")

        cost = 0.0
        gcx = np.zeros(K, dtype=float)
        gcy = np.zeros(K, dtype=float)

        if len(pairs) > 0:
            k = pairs[:, 0]
            l = pairs[:, 1]
            shape_k = self._shape_idx[k]
            shape_l = self._shape_idx[l]
            diff_shape = shape_k != shape_l

            if diff_shape.any():
                k = k[diff_shape]
                l = l[diff_shape]

                if self.periodicity:
                    dx = cx_tree[k] - cx_tree[l]
                    dy = cy_tree[k] - cy_tree[l]
                    dx = dx - self._Lx * np.round(dx / self._Lx)
                    dy = dy - self._Ly * np.round(dy / self._Ly)
                else:
                    dx = cx[k] - cx[l]
                    dy = cy[k] - cy[l]

                d = np.hypot(dx, dy)
                c = (
                    self._circle_eff_radii[k] + self._circle_eff_radii[l]
                ) - d

                mask = c > 0.0
                if mask.any():
                    k_act = k[mask]
                    l_act = l[mask]
                    c_act = c[mask]
                    d_act = d[mask]
                    dx_act = dx[mask]
                    dy_act = dy[mask]

                    cost = float(np.sum(c_act**2))
                    w = -2.0 * c_act / np.maximum(d_act, 1e-12)
                    w_dx = w * dx_act
                    w_dy = w * dy_act

                    np.add.at(gcx, k_act, w_dx)
                    np.add.at(gcx, l_act, -w_dx)
                    np.add.at(gcy, k_act, w_dy)
                    np.add.at(gcy, l_act, -w_dy)

        gx = np.zeros(N, dtype=float)
        gy = np.zeros(N, dtype=float)
        gth = np.zeros(N, dtype=float)

        np.add.at(gx, self._shape_idx, gcx)
        np.add.at(gy, self._shape_idx, gcy)
        dth_k = gcx * (
            -s_th[self._shape_idx] * self._local_px
            - c_th[self._shape_idx] * self._local_py
        ) + gcy * (
            c_th[self._shape_idx] * self._local_px
            - s_th[self._shape_idx] * self._local_py
        )
        np.add.at(gth, self._shape_idx, dth_k)

        grad = np.concatenate([gx, gy, gth])
        self._cache_x = x.copy()
        self._cache = (cost, grad)
        return self._cache

    def func(self, x: np.ndarray) -> float:
        """
        Evaluate scalar overlap cost at pose vector `x`.

        Parameters
        ----------
        x : np.ndarray
            Flattened pose vector of shape ``(3 * N,)``.

        Returns
        -------
        float
            Sum of squared overlapping penetrations across all shape pairs.
        """
        self._eval_count["func"] += 1
        return self._evaluate(x)[0]

    def grad(self, x: np.ndarray) -> np.ndarray:
        """
        Evaluate the analytic gradient vector at pose vector `x`.

        Parameters
        ----------
        x : np.ndarray
            Flattened pose vector of shape ``(3 * N,)``.

        Returns
        -------
        np.ndarray
            1D gradient array of shape ``(3 * N,)`` ordered as
            ``[gx_1, ..., gx_N, gy_1, ..., gy_N, gth_1, ..., gth_N]``.
        """
        self._eval_count["grad"] += 1
        return self._evaluate(x)[1]

    def projection(self, x: np.ndarray) -> np.ndarray:
        """
        Project candidate poses onto the domain bounding constraints.

        In periodic mode, the projection is identity (all poses on the torus
        manifold are feasible). In non-periodic mode, coordinates are clipped
        within domain boundaries with randomized buffer damping.

        Parameters
        ----------
        x : np.ndarray
            Candidate pose vector of shape ``(3 * N,)``.

        Returns
        -------
        np.ndarray
            Feasible projected pose vector of shape ``(3 * N,)``.
        """
        if self.periodicity:
            self._eval_count["proj"] += 1
            return x.copy()

        positions = self._as_matrix(x)
        bounds = self.domain.bounds.to_dict()
        xlb, xub = bounds["x_min"], bounds["x_max"]
        ylb, yub = bounds["y_min"], bounds["y_max"]

        olb, oub = 0.0, 2.0 * PI

        for i in range(self.num_inclusions):
            buf_len = min(
                self.proj_buffer_ratio * self._radii[i] * float(self.rng.random()),
                0.5 * (xub - xlb),
            )
            if positions[i, 0] > xub:
                positions[i, 0] = xub - buf_len
            elif positions[i, 0] < xlb:
                positions[i, 0] = xlb + buf_len

            buf_len = min(
                self.proj_buffer_ratio * self._radii[i] * float(self.rng.random()),
                0.5 * (yub - ylb),
            )
            if positions[i, 1] > yub:
                positions[i, 1] = yub - buf_len
            elif positions[i, 1] < ylb:
                positions[i, 1] = ylb + buf_len

            if positions[i, 2] > oub:
                positions[i, 2] = oub
            elif positions[i, 2] < olb:
                positions[i, 2] = olb

        self._eval_count["proj"] += 1
        return self._as_flat(positions)


class CellShapes3DOverlap(ShapesOverlap):
    r"""
    Overlap penalty cost and analytic gradient for 3D cell packing.

    Approximates each 3D inclusion as a union of body-frame spheres obtained via
    :meth:`~shapeforge.shapes_3d.Shape3D.union_of_spheres`. Computes the aggregate
    overlap potential:

    $$f(x) = \sum_{k < l} \max\left(0, (r_k^{\text{eff}} + r_l^{\text{eff}}) - d_{kl}\right)^2$$

    and its 6-DOF analytic gradient
    $\nabla f(x) = [\nabla_x f, \nabla_y f, \nabla_z f, \nabla_{r_x} f, \nabla_{r_y} f, \nabla_{r_z} f]$.
    For origin-centered spherical inclusions, rotational trigonometry and torque
    evaluations are skipped automatically for zero-overhead performance.

    Parameters
    ----------
    domain : CellDomain3D
        The 3D cuboid domain.
    shapes : Inclusions3D
        The collection of 3D inclusions to pack.
    periodicity : bool, optional
        Whether 3-torus periodic boundary conditions are enabled (default: False).
    buffer_thickness_ratio : float, optional
        Minimum gap fraction applied to equivalent sphere radii (default: 0.05).
    proj_buffer_ratio : float, optional
        Projection boundary damping ratio for non-periodic domains (default: 2.0).
    rng : np.random.Generator, optional
        Random generator for projection damping.
    dof_mode : {'5dof', '6dof'}, optional
        Rotational parameterization mode (default: ``'5dof'``):

        * ``'5dof'``: Closed-form spherical-angle formulation
          ``(x, y, z, theta, phi)`` following Nakka et al. (2022) for spheres and
          axisymmetric inclusions (fibers, cylinders, spheroids aligned along
          local $Z$), eliminating the redundant roll DOF.
        * ``'6dof'``: Full rigid-body translation + Euler XYZ angles
          ``(x, y, z, rx, ry, rz)`` for arbitrary non-axisymmetric 3D shapes
          (e.g., triaxial ellipsoids, curved fibers, platelets).
    """

    def __init__(
        self,
        domain: CellDomain3D,
        shapes: Inclusions3D,
        *,
        periodicity: bool = False,
        buffer_thickness_ratio: float = 0.05,
        proj_buffer_ratio: float = 2.0,
        rng: np.random.Generator | None = None,
        dof_mode: Literal["6dof", "5dof"] = "5dof",
    ) -> None:
        dof_mode_l = str(dof_mode).lower()
        if dof_mode_l not in ("6dof", "5dof"):
            raise ValueError(
                f"Invalid dof_mode '{dof_mode}'. Expected '6dof' or '5dof'."
            )
        self.dof_mode: Literal["6dof", "5dof"] = dof_mode_l  # type: ignore[assignment]

        super().__init__(
            domain,
            shapes,
            periodicity=periodicity,
            buffer_thickness_ratio=buffer_thickness_ratio,
            proj_buffer_ratio=proj_buffer_ratio,
            rng=rng,
        )
        if self.dof_mode == "5dof":
            poses_6 = shapes.get_positions(flat=False)
            poses_5 = poses_6[:, [0, 1, 2, 5, 4]]
            self.x0 = self._as_flat(poses_5)

        bounds_dict = domain.bounds.to_dict()
        self._xmin = float(bounds_dict["x_min"])
        self._xmax = float(bounds_dict["x_max"])
        self._ymin = float(bounds_dict["y_min"])
        self._ymax = float(bounds_dict["y_max"])
        self._zmin = float(bounds_dict["z_min"])
        self._zmax = float(bounds_dict["z_max"])
        self._Lx = self._xmax - self._xmin
        self._Ly = self._ymax - self._ymin
        self._Lz = self._zmax - self._zmin
        self._boxsize: np.ndarray | None = (
            np.array([self._Lx, self._Ly, self._Lz], dtype=float)
            if periodicity
            else None
        )

        if self.periodicity:
            self.x0 = self.projection(self.x0)

        eq_radii = shapes.get_equivalent_sphere_radii()
        self._ssd = eq_radii * buffer_thickness_ratio
        self._radii = eq_radii

        self._templates = self._build_templates()
        self._build_sphere_arrays()
        self._cache_x: np.ndarray | None = None
        self._cache: tuple[float, np.ndarray] | None = None

    def _build_templates(self) -> list[np.ndarray]:
        """Extract body-frame spheres ``(px, py, pz, r)`` at pose ``(0..0)``."""
        templates: list[np.ndarray] = []
        zero_pose = Shape3DPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for shape in self.shapes:
            original_pose = shape.position
            shape.position = zero_pose
            spheres = shape.union_of_spheres()
            shape.position = original_pose
            templates.append(np.asarray(spheres, dtype=float))
        return templates

    def _build_sphere_arrays(self) -> None:
        """Flatten sphere templates into vectorized NumPy buffers."""
        shape_idx_list = []
        px_list = []
        py_list = []
        pz_list = []
        r_list = []
        ssd_list = []
        for i, tpl in enumerate(self._templates):
            for row in tpl:
                shape_idx_list.append(i)
                px_list.append(row[0])
                py_list.append(row[1])
                pz_list.append(row[2])
                r_list.append(row[3])
                ssd_list.append(self._ssd[i])

        self._shape_idx = np.array(shape_idx_list, dtype=int)
        self._local_px = np.array(px_list, dtype=float)
        self._local_py = np.array(py_list, dtype=float)
        self._local_pz = np.array(pz_list, dtype=float)
        self._sphere_radii = np.array(r_list, dtype=float)
        self._sphere_ssds = np.array(ssd_list, dtype=float)
        self._sphere_eff_radii = self._sphere_radii + self._sphere_ssds

        self._all_origin_centered = bool(
            np.all(self._local_px == 0.0)
            and np.all(self._local_py == 0.0)
            and np.all(self._local_pz == 0.0)
        )

        if len(self._sphere_eff_radii) >= 2:
            sorted_eff = np.sort(self._sphere_eff_radii)
            self._max_reach = float(sorted_eff[-1] + sorted_eff[-2])
        elif len(self._sphere_eff_radii) == 1:
            self._max_reach = float(2.0 * self._sphere_eff_radii[0])
        else:
            self._max_reach = 0.0

    def to_pose_matrix_6dof(self, x: np.ndarray) -> np.ndarray:
        """
        Convert a 5-DOF or 6-DOF flattened pose vector into an ``(N, 6)`` matrix.
        """
        mat = self._as_matrix(x)
        if self.dof_mode == "6dof":
            return mat
        out = np.zeros((self.num_inclusions, 6), dtype=float)
        out[:, 0:3] = mat[:, 0:3]
        out[:, 4] = mat[:, 4]  # ry = phi
        out[:, 5] = mat[:, 3]  # rz = theta
        return out

    def _evaluate(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Evaluate 3D overlap cost and analytic gradient (5-DOF or 6-DOF) jointly."""
        x = np.asarray(x, dtype=float)
        if self._cache_x is not None and np.array_equal(x, self._cache_x):
            return self._cache

        pos = self._as_matrix(x)
        N = self.num_inclusions
        K = len(self._shape_idx)

        xs = pos[:, 0]
        ys = pos[:, 1]
        zs = pos[:, 2]

        if self._all_origin_centered:
            cx = xs[self._shape_idx]
            cy = ys[self._shape_idx]
            cz = zs[self._shape_idx]
        elif self.dof_mode == "5dof":
            theta = pos[:, 3]
            phi = pos[:, 4]
            cth, sth = np.cos(theta), np.sin(theta)
            cph, sph = np.cos(phi), np.sin(phi)

            idx = self._shape_idx
            cthi, sthi = cth[idx], sth[idx]
            cphi, sphi = cph[idx], sph[idx]
            px, py, pz = self._local_px, self._local_py, self._local_pz

            dx_rel = cphi * cthi * px - sthi * py + cthi * sphi * pz
            dy_rel = cphi * sthi * px + cthi * py + sthi * sphi * pz
            dz_rel = -sphi * px + cphi * pz

            cx = xs[idx] + dx_rel
            cy = ys[idx] + dy_rel
            cz = zs[idx] + dz_rel
        else:
            rx = pos[:, 3]
            ry = pos[:, 4]
            rz = pos[:, 5]
            crx, srx = np.cos(rx), np.sin(rx)
            cry, sry = np.cos(ry), np.sin(ry)
            crz, srz = np.cos(rz), np.sin(rz)

            idx = self._shape_idx
            cxi, sxi = crx[idx], srx[idx]
            cyi, syi = cry[idx], sry[idx]
            czi, szi = crz[idx], srz[idx]
            px, py, pz = self._local_px, self._local_py, self._local_pz

            r00 = cyi * czi
            r01 = czi * sxi * syi - cxi * szi
            r02 = cxi * czi * syi + sxi * szi
            r10 = cyi * szi
            r11 = cxi * czi + sxi * syi * szi
            r12 = cxi * syi * szi - czi * sxi
            r20 = -syi
            r21 = cyi * sxi
            r22 = cxi * cyi

            cx = xs[idx] + r00 * px + r01 * py + r02 * pz
            cy = ys[idx] + r10 * px + r11 * py + r12 * pz
            cz = zs[idx] + r20 * px + r21 * py + r22 * pz

        if self.periodicity:
            cx_tree = np.clip(
                np.mod(cx - self._xmin, self._Lx),
                0.0,
                np.nextafter(self._Lx, 0.0),
            )
            cy_tree = np.clip(
                np.mod(cy - self._ymin, self._Ly),
                0.0,
                np.nextafter(self._Ly, 0.0),
            )
            cz_tree = np.clip(
                np.mod(cz - self._zmin, self._Lz),
                0.0,
                np.nextafter(self._Lz, 0.0),
            )
            pts = np.column_stack((cx_tree, cy_tree, cz_tree))
            tree = cKDTree(pts, boxsize=self._boxsize)
        else:
            pts = np.column_stack((cx, cy, cz))
            tree = cKDTree(pts)

        pairs = tree.query_pairs(r=self._max_reach, output_type="ndarray")

        cost = 0.0
        gcx = np.zeros(K, dtype=float)
        gcy = np.zeros(K, dtype=float)
        gcz = np.zeros(K, dtype=float)

        if len(pairs) > 0:
            k = pairs[:, 0]
            l = pairs[:, 1]
            diff_shape = self._shape_idx[k] != self._shape_idx[l]

            if diff_shape.any():
                k = k[diff_shape]
                l = l[diff_shape]

                if self.periodicity:
                    dx = cx_tree[k] - cx_tree[l]
                    dy = cy_tree[k] - cy_tree[l]
                    dz = cz_tree[k] - cz_tree[l]
                    dx = dx - self._Lx * np.round(dx / self._Lx)
                    dy = dy - self._Ly * np.round(dy / self._Ly)
                    dz = dz - self._Lz * np.round(dz / self._Lz)
                else:
                    dx = cx[k] - cx[l]
                    dy = cy[k] - cy[l]
                    dz = cz[k] - cz[l]

                d = np.sqrt(dx * dx + dy * dy + dz * dz)
                c = (
                    self._sphere_eff_radii[k] + self._sphere_eff_radii[l]
                ) - d
                mask = c > 0.0
                if mask.any():
                    k_act = k[mask]
                    l_act = l[mask]
                    c_act = c[mask]
                    d_act = d[mask]

                    cost = float(np.sum(c_act**2))
                    w = -2.0 * c_act / np.maximum(d_act, 1e-12)
                    w_dx = w * dx[mask]
                    w_dy = w * dy[mask]
                    w_dz = w * dz[mask]

                    np.add.at(gcx, k_act, w_dx)
                    np.add.at(gcx, l_act, -w_dx)
                    np.add.at(gcy, k_act, w_dy)
                    np.add.at(gcy, l_act, -w_dy)
                    np.add.at(gcz, k_act, w_dz)
                    np.add.at(gcz, l_act, -w_dz)

        gx = np.zeros(N, dtype=float)
        gy = np.zeros(N, dtype=float)
        gz = np.zeros(N, dtype=float)
        np.add.at(gx, self._shape_idx, gcx)
        np.add.at(gy, self._shape_idx, gcy)
        np.add.at(gz, self._shape_idx, gcz)

        if self.dof_mode == "5dof":
            gtheta = np.zeros(N, dtype=float)
            gphi = np.zeros(N, dtype=float)
            if not self._all_origin_centered:
                dtheta_k = (-dy_rel) * gcx + dx_rel * gcy
                dphi_xy = -sphi * px + cphi * pz
                dphi_k = (
                    gcx * (cthi * dphi_xy)
                    + gcy * (sthi * dphi_xy)
                    + gcz * (-cphi * px - sphi * pz)
                )
                np.add.at(gtheta, idx, dtheta_k)
                np.add.at(gphi, idx, dphi_k)
            grad = np.concatenate([gx, gy, gz, gtheta, gphi])
        else:
            grx = np.zeros(N, dtype=float)
            gry = np.zeros(N, dtype=float)
            grz = np.zeros(N, dtype=float)

            if not self._all_origin_centered:
                drx_01 = czi * cxi * syi + sxi * szi
                drx_02 = -sxi * czi * syi + cxi * szi
                drx_11 = -sxi * czi + cxi * syi * szi
                drx_12 = -sxi * syi * szi - czi * cxi
                drx_21 = cyi * cxi
                drx_22 = -sxi * cyi

                dry_00 = -syi * czi
                dry_01 = czi * sxi * cyi
                dry_02 = cxi * czi * cyi
                dry_10 = -syi * szi
                dry_11 = sxi * cyi * szi
                dry_12 = cxi * cyi * szi
                dry_20 = -cyi
                dry_21 = -syi * sxi
                dry_22 = -cxi * syi

                drz_00 = -r10
                drz_01 = -r11
                drz_02 = -r12
                drz_10 = r00
                drz_11 = r01
                drz_12 = r02

                drx_k = (
                    gcx * (drx_01 * py + drx_02 * pz)
                    + gcy * (drx_11 * py + drx_12 * pz)
                    + gcz * (drx_21 * py + drx_22 * pz)
                )
                dry_k = (
                    gcx * (dry_00 * px + dry_01 * py + dry_02 * pz)
                    + gcy * (dry_10 * px + dry_11 * py + dry_12 * pz)
                    + gcz * (dry_20 * px + dry_21 * py + dry_22 * pz)
                )
                drz_k = (
                    gcx * (drz_00 * px + drz_01 * py + drz_02 * pz)
                    + gcy * (drz_10 * px + drz_11 * py + drz_12 * pz)
                )
                np.add.at(grx, idx, drx_k)
                np.add.at(gry, idx, dry_k)
                np.add.at(grz, idx, drz_k)

            grad = np.concatenate([gx, gy, gz, grx, gry, grz])

        self._cache_x = x.copy()
        self._cache = (cost, grad)
        return self._cache

    def func(self, x: np.ndarray) -> float:
        """Evaluate scalar 3D overlap cost at flattened 6-DOF pose vector ``x``."""
        self._eval_count["func"] += 1
        return self._evaluate(x)[0]

    def grad(self, x: np.ndarray) -> np.ndarray:
        """Evaluate analytic 6-DOF gradient vector at pose vector ``x``."""
        self._eval_count["grad"] += 1
        return self._evaluate(x)[1]

    def projection(self, x: np.ndarray) -> np.ndarray:
        """Project candidate 6-DOF poses onto the 3D domain constraints."""
        if self.periodicity:
            self._eval_count["proj"] += 1
            return x.copy()

        positions = self._as_matrix(x)
        xlb, xub = self._xmin, self._xmax
        ylb, yub = self._ymin, self._ymax
        zlb, zub = self._zmin, self._zmax
        olb, oub = 0.0, 2.0 * PI

        for i in range(self.num_inclusions):
            for col, (lb, ub) in enumerate(((xlb, xub), (ylb, yub), (zlb, zub))):
                buf_len = min(
                    self.proj_buffer_ratio * self._radii[i] * float(self.rng.random()),
                    0.5 * (ub - lb),
                )
                if positions[i, col] > ub:
                    positions[i, col] = ub - buf_len
                elif positions[i, col] < lb:
                    positions[i, col] = lb + buf_len

            for col in range(3, positions.shape[1]):
                if positions[i, col] > oub:
                    positions[i, col] = oub
                elif positions[i, col] < olb:
                    positions[i, col] = olb

        self._eval_count["proj"] += 1
        return self._as_flat(positions)
