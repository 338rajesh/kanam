from __future__ import annotations

import asyncio
import sys

import numpy as np
import pytest
import yaml

from shapeforge.cell import Cell
from shapeforge.cell_3d import (
    CellDomain3D,
    Inclusions3D,
    generate_periodic_copies_3d,
    initialise_shapes_3d,
    sphere_intersects_box,
)
from shapeforge.config import ShapeForgeConfig
from shapeforge.main import generate_cell_3d, main
from shapeforge.overlap_optim import CellShapes3DOverlap
from shapeforge.registry import ShapeRegistry, register_shape
from shapeforge.shapes_3d import (
    Bounds3DCuboid,
    Shape3D,
    Shape3DPose,
    Sphere,
    euler_xyz_rotation_matrix,
)
from shapeforge.utils import PI


@pytest.fixture(autouse=True)
def reset_registry():
    ShapeRegistry.reset()
    yield
    ShapeRegistry.reset()


def test_bounds_3d_cuboid():
    b = Bounds3DCuboid(0.0, 1.0, 2.0, 10.0, 11.0, 12.0)
    assert b.dimensions == (10.0, 10.0, 10.0)
    assert b.volume == pytest.approx(1000.0)
    assert Bounds3DCuboid.from_sequence([0, 1, 2, 10, 11, 12]) == b
    assert Bounds3DCuboid.from_mapping(b.to_dict()) == b

    b2 = Bounds3DCuboid(5.0, 5.0, 5.0, 15.0, 15.0, 15.0)
    b_far = Bounds3DCuboid(20.0, 20.0, 20.0, 30.0, 30.0, 30.0)
    assert b.overlaps(b2)
    assert not b.overlaps(b_far)

    with pytest.raises(ValueError):
        Bounds3DCuboid(5.0, 0.0, 0.0, 2.0, 5.0, 5.0)


def test_sphere_geometry_and_serialization():
    s = Sphere(radius=1.5, centre=(2.0, 3.0, 4.0))
    assert s.volume == pytest.approx((4.0 / 3.0) * PI * 1.5**3)
    assert s.surface_area == pytest.approx(4.0 * PI * 1.5**2)
    assert s.union_of_spheres() == [(2.0, 3.0, 4.0, 1.5)]
    bb = s.bounding_box
    assert bb == Bounds3DCuboid(0.5, 1.5, 2.5, 3.5, 4.5, 5.5)

    reloaded = Sphere.from_dict(s.to_dict())
    assert reloaded.radius == pytest.approx(1.5)
    assert reloaded.centre == pytest.approx((2.0, 3.0, 4.0))

    fp = Sphere.from_params({"xc": 1.0, "yc": 2.0, "zc": 3.0}, {"radius": 0.5})
    assert fp.centre == (1.0, 2.0, 3.0)
    assert fp.radius == 0.5


def test_registry_3d_builtin_and_custom():
    assert ShapeRegistry.has("sphere", dim=3)
    assert not ShapeRegistry.has("sphere", dim=2)
    assert "sphere" in ShapeRegistry.available_shapes(dim=3)

    @register_shape("capsule3d")
    class Capsule3D(Shape3D):
        def __init__(self, r=0.5, half_len=0.5, centre=(0, 0, 0), orientation=None):
            self._r = float(r)
            self._hl = float(half_len)
            rx, ry, rz = orientation or (0.0, 0.0, 0.0)
            self._pos = Shape3DPose(centre[0], centre[1], centre[2], rx, ry, rz)

        @property
        def position(self):
            return self._pos

        @position.setter
        def position(self, pos):
            self._pos = Shape3DPose.coerce(pos)

        @property
        def volume(self):
            return float((4.0 / 3.0) * PI * self._r**3 + PI * self._r**2 * (2 * self._hl))

        @property
        def bounding_box(self):
            pts = self.union_of_spheres()
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            zs = [p[2] for p in pts]
            return Bounds3DCuboid(
                min(xs) - self._r,
                min(ys) - self._r,
                min(zs) - self._r,
                max(xs) + self._r,
                max(ys) + self._r,
                max(zs) + self._r,
            )

        def union_of_spheres(self):
            rot = euler_xyz_rotation_matrix(self._pos.rx, self._pos.ry, self._pos.rz)
            p1 = rot @ np.array([-self._hl, 0.0, 0.0]) + np.array(self._pos.centre)
            p2 = rot @ np.array([self._hl, 0.0, 0.0]) + np.array(self._pos.centre)
            return [
                (float(p1[0]), float(p1[1]), float(p1[2]), self._r),
                (float(p2[0]), float(p2[1]), float(p2[2]), self._r),
            ]

        def clone(self):
            return Capsule3D(self._r, self._hl, self._pos.centre, self._pos.angles)

        def to_dict(self):
            return {
                "r": self._r,
                "half_len": self._hl,
                "centre": list(self._pos.centre),
                "orientation": list(self._pos.angles),
            }

        @classmethod
        def from_dict(cls, d):
            return cls(d["r"], d["half_len"], d["centre"], d.get("orientation"))

        @classmethod
        def from_params(cls, position_params, size_params):
            return cls(
                size_params.get("r", 0.5),
                size_params.get("half_len", 0.5),
                (position_params["xc"], position_params["yc"], position_params["zc"]),
                position_params.get("orientation"),
            )

    assert ShapeRegistry.has("capsule3d", dim=3)
    assert not ShapeRegistry.has("capsule3d", dim=2)


def test_3d_periodicity_26_neighbors_and_cell_roundtrip(tmp_path):
    domain = CellDomain3D([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    # Sphere near corner (0.2, 0.2, 0.2) with radius 1.0 intersects 3 orthogonal walls -> 7 ghost copies!
    corner_sphere = Sphere(radius=1.0, centre=(0.2, 0.2, 0.2))
    inc = Inclusions3D([corner_sphere])
    copies = generate_periodic_copies_3d(inc, domain)
    assert len(copies) == 7
    assert all(sphere_intersects_box(*c.centre, c.radius, 0, 0, 0, 10, 10, 10) for c in copies)

    cell = Cell(domain, inc)
    assert cell.dimension == 3
    p_cell = cell.make_periodic()
    assert len(p_cell.primary_shapes) == 1
    assert len(p_cell.periodic_shapes) == 7
    assert len(p_cell.shapes) == 8

    for ext in ("json", "yaml", "pkl", "npz"):
        fp = tmp_path / f"cell3d.{ext}"
        p_cell.save(fp, overwrite=True)
        loaded = Cell.load(fp)
        assert loaded.dimension == 3
        assert len(loaded.shapes) == 8
        assert loaded.domain.volume == pytest.approx(1000.0)


def test_3d_overlap_analytic_gradient_6dof():
    """Verify exact 6-DOF analytical gradients against central finite differences."""

    @register_shape("test_rod3d")
    class Rod3D(Shape3D):
        def __init__(self, centre=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0)):
            self._pos = Shape3DPose(*centre, *orientation)

        @property
        def position(self):
            return self._pos

        @position.setter
        def position(self, pos):
            self._pos = Shape3DPose.coerce(pos)

        @property
        def volume(self):
            return 2.0 * (4.0 / 3.0) * PI * 0.8**3

        @property
        def bounding_box(self):
            return Bounds3DCuboid(-3, -3, -3, 13, 13, 13)

        def union_of_spheres(self):
            rot = euler_xyz_rotation_matrix(self._pos.rx, self._pos.ry, self._pos.rz)
            p1 = rot @ np.array([-0.7, 0.2, -0.1]) + np.array(self._pos.centre)
            p2 = rot @ np.array([0.7, -0.2, 0.3]) + np.array(self._pos.centre)
            return [
                (float(p1[0]), float(p1[1]), float(p1[2]), 0.8),
                (float(p2[0]), float(p2[1]), float(p2[2]), 0.8),
            ]

        def clone(self):
            return Rod3D(self._pos.centre, self._pos.angles)

        def to_dict(self):
            return {"centre": list(self._pos.centre), "orientation": list(self._pos.angles)}

        @classmethod
        def from_dict(cls, d):
            return cls(d["centre"], d["orientation"])

        @classmethod
        def from_params(cls, p, s):
            return cls((p["xc"], p["yc"], p["zc"]), p.get("orientation", (0, 0, 0)))

    domain = CellDomain3D([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    shapes = Inclusions3D(
        [
            Rod3D(centre=(5.0, 5.0, 5.0), orientation=(0.3, 0.7, 1.1)),
            Rod3D(centre=(5.9, 5.2, 4.8), orientation=(1.2, 0.4, 0.5)),
        ]
    )
    prob = CellShapes3DOverlap(
        domain,
        shapes,
        periodicity=True,
        buffer_thickness_ratio=0.05,
        dof_mode="6dof",
    )
    x = prob.x0.copy()
    assert len(x) == 12
    grad_analytic = prob.grad(x)

    eps = 1e-6
    grad_fd = np.zeros_like(x)
    for idx in range(len(x)):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        grad_fd[idx] = (prob.func(xp) - prob.func(xm)) / (2.0 * eps)

    np.testing.assert_allclose(grad_analytic, grad_fd, rtol=1e-4, atol=1e-5)


def test_3d_overlap_analytic_gradient_5dof():
    """Verify exact 5-DOF (x, y, z, theta, phi) analytic gradients and solve."""

    @register_shape("test_fiber5dof")
    class Fiber3D(Shape3D):
        def __init__(self, centre=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0)):
            self._pos = Shape3DPose(*centre, *orientation)

        @property
        def position(self):
            return self._pos

        @position.setter
        def position(self, pos):
            self._pos = Shape3DPose.coerce(pos)

        @property
        def volume(self):
            return 2.0 * (4.0 / 3.0) * PI * 0.7**3

        @property
        def bounding_box(self):
            return Bounds3DCuboid(-3, -3, -3, 13, 13, 13)

        def union_of_spheres(self):
            rot = euler_xyz_rotation_matrix(0.0, self._pos.ry, self._pos.rz)
            p1 = rot @ np.array([0.0, 0.0, -0.7]) + np.array(self._pos.centre)
            p2 = rot @ np.array([0.0, 0.0, 0.7]) + np.array(self._pos.centre)
            return [
                (float(p1[0]), float(p1[1]), float(p1[2]), 0.7),
                (float(p2[0]), float(p2[1]), float(p2[2]), 0.7),
            ]

        def clone(self):
            return Fiber3D(self._pos.centre, self._pos.angles)

        def to_dict(self):
            return {"centre": list(self._pos.centre), "orientation": list(self._pos.angles)}

        @classmethod
        def from_dict(cls, d):
            return cls(d["centre"], d["orientation"])

        @classmethod
        def from_params(cls, p, s):
            return cls((p["xc"], p["yc"], p["zc"]), p.get("orientation", (0, 0, 0)))

    domain = CellDomain3D([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    shapes = Inclusions3D(
        [
            Fiber3D(centre=(5.0, 5.0, 5.0), orientation=(0.0, 0.7, 1.1)),
            Fiber3D(centre=(5.6, 5.2, 4.9), orientation=(0.0, 0.4, 0.5)),
        ]
    )
    prob = CellShapes3DOverlap(
        domain,
        shapes,
        periodicity=True,
        buffer_thickness_ratio=0.05,
    )
    assert prob.dof_mode == "5dof"
    x = prob.x0.copy()
    assert len(x) == 10  # 5 DOFs * 2 inclusions
    grad_analytic = prob.grad(x)

    eps = 1e-6
    grad_fd = np.zeros_like(x)
    for idx in range(len(x)):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        grad_fd[idx] = (prob.func(xp) - prob.func(xm)) / (2.0 * eps)

    np.testing.assert_allclose(grad_analytic, grad_fd, rtol=1e-4, atol=1e-5)

    sol = prob.solve(method="nmspg", iter_max=200, epsilon=1e-6, p_bar=False)
    assert sol.status == "success"
    assert sol.f_history[-1] <= 1e-6
    poses_6 = prob.to_pose_matrix_6dof(sol.x_optimal)
    assert poses_6.shape == (2, 6)
    np.testing.assert_allclose(poses_6[:, 3], 0.0)


def test_3d_spheres_config_generation_and_cli(tmp_path, monkeypatch):
    out_dir = tmp_path / "out_3d"
    cfg_path = tmp_path / "config_3d.yaml"
    cfg_dict = {
        "num_cells": 1,
        "metadata": {"title": "spheres-3d-test", "rng_seed": 42, "log_level": "warning"},
        "domain": {
            "shape": "cuboid",
            "bounds": {
                "x_min": 0.0,
                "y_min": 0.0,
                "z_min": 0.0,
                "x_max": 12.0,
                "y_max": 12.0,
                "z_max": 12.0,
            },
        },
        "shapes": [
            {
                "name": "Sphere",
                "volume_fraction": 0.20,
                "params": {"radius": "uniform(0.6, 0.3)"},
            }
        ],
        "packing": {
            "periodicity": True,
            "min_gap_ratio": 0.05,
            "proj_buffer_ratio": 1.0,
            "adjust_bounds_to_exact_vf": True,
        },
        "solver": {
            "init_method": "sobol",
            "optimiser": {"name": "nmspg", "iter_max": 500, "epsilon": 1e-6},
        },
        "export": {
            "output_dir": str(out_dir),
            "as_array": False,
            "formats": ["json", "npz"],
            "background": 20,
            "facecolor": 235,
            "image_dimensions": [128, 128],
            "dpi": 72,
        },
    }
    cfg = ShapeForgeConfig.from_dict(cfg_dict)
    assert cfg.dimension == 3
    assert cfg.shapes[0].name == "sphere"

    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg_dict, f)

    monkeypatch.setattr(sys, "argv", ["shapeforge", str(cfg_path)])
    main()

    assert (out_dir / "final_0.json").exists()
    assert (out_dir / "final_0.npz").exists()
    assert (out_dir / "fg_variation_0.png").exists()

    loaded = Cell.load(out_dir / "final_0.json")
    assert loaded.dimension == 3
    # adjust_bounds_to_exact_vf=True should match target VF closely
    assert loaded.shapes.volume_fraction(loaded.domain.volume) == pytest.approx(
        0.20, abs=1e-3
    )

    # Reject 2D circle in 3D cuboid config
    bad_cfg = dict(cfg_dict)
    bad_cfg["shapes"] = [{"name": "Circle", "volume_fraction": 0.1, "params": {"radius": 1.0}}]
    with pytest.raises(ValueError, match="Unknown 3D shape"):
        ShapeForgeConfig.from_dict(bad_cfg)


def test_3d_pyvista_plotter_and_mesh_export(tmp_path):
    pytest.importorskip("pyvista")
    from shapeforge.plotter import CellPlotter3D

    domain = CellDomain3D([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    shapes = Inclusions3D(
        [Sphere(1.0, [2.0, 2.0, 2.0]), Sphere(1.2, [7.0, 7.0, 7.0])]
    )
    cell = Cell(domain, shapes).make_periodic()

    img = cell.plot(f_path=tmp_path / "sphere3d.png", size=(128, 128), dpi=72)
    assert img.shape == (128, 128, 3)
    assert (tmp_path / "sphere3d.png").exists()

    for ext in ("vtk", "vtu", "stl"):
        p = tmp_path / f"mesh.{ext}"
        cell.save(p, overwrite=True)
        assert p.exists() and p.stat().st_size > 0

    pl = CellPlotter3D(size=(128, 128))
    mb = pl.build_multiblock(list(cell.shapes))
    assert len(mb) == len(cell.shapes)


def test_trame_3d_ui_integration():
    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    pytest.importorskip("trame_pyvista")
    from trame.app import get_server

    from shapeforge.ui.app import create_app

    server = get_server(name="test_shapeforge_3d_ui", client_type="vue3")
    app = create_app(server=server)
    assert "html-error" not in app.ui.html

    app.load_preset("periodic_spheres_3d", go_to_studio=True)
    assert app.state.config_valid
    assert app.state.dimension_mode == "3D"

    app.preview_initial()
    assert app.state.has_studio_3d is True
    assert app.state.studio_metrics["dimension"] == 3

    asyncio.run(app.run_optimisation())
    assert len(app._records) == 1
    assert app.state.has_studio_3d is True
    assert app.state.studio_metrics["phase_counts"]["Sphere"] >= 1

    vtu_bytes = app.export_studio_cell(0, "vtu")
    json_bytes = app.export_studio_cell(0, "json")
    assert len(vtu_bytes) > 0

    app._on_inspector_cell_uploaded({"name": "final_0.json", "content": json_bytes})
    assert app.state.inspector_is_3d is True
    assert len(app.export_inspector_cell("vtk")) > 0


def test_3d_nonperiodic_projection_6dof_solve_and_generate_cell_3d(tmp_path):
    """Cover non-periodic 3D projection clamping, 6-DOF solve, and generate_cell_3d()."""
    from shapeforge.main import generate_cell_3d
    from shapeforge.shapes_3d import Bounds3DCuboid, Shape3D, Shape3DPose, euler_xyz_rotation_matrix

    @register_shape("test_asymm_nonperiodic")
    class AsymmRod3D(Shape3D):
        def __init__(self, centre=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0)):
            self._pos = Shape3DPose(*centre, *orientation)

        @property
        def position(self):
            return self._pos

        @position.setter
        def position(self, pos):
            self._pos = Shape3DPose.coerce(pos)

        @property
        def volume(self):
            return 2.0 * (4.0 / 3.0) * PI * 0.6**3

        @property
        def bounding_box(self):
            return Bounds3DCuboid(-2, -2, -2, 12, 12, 12)

        def union_of_spheres(self):
            rot = euler_xyz_rotation_matrix(*self._pos.angles)
            p1 = rot @ np.array([-0.5, 0.2, 0.0]) + np.array(self._pos.centre)
            p2 = rot @ np.array([0.5, -0.2, 0.2]) + np.array(self._pos.centre)
            return [
                (float(p1[0]), float(p1[1]), float(p1[2]), 0.6),
                (float(p2[0]), float(p2[1]), float(p2[2]), 0.6),
            ]

        def clone(self):
            return AsymmRod3D(self._pos.centre, self._pos.angles)

        def to_dict(self):
            return {"centre": list(self._pos.centre), "orientation": list(self._pos.angles)}

        @classmethod
        def from_dict(cls, d):
            return cls(d["centre"], d["orientation"])

        @classmethod
        def from_params(cls, p, s):
            return cls((p["xc"], p["yc"], p["zc"]), p.get("orientation", (0, 0, 0)))

    domain = CellDomain3D([0.0, 0.0, 0.0, 8.0, 8.0, 8.0])
    shapes = Inclusions3D(
        [
            AsymmRod3D(centre=(4.0, 4.0, 4.0), orientation=(0.2, 0.5, 0.9)),
            AsymmRod3D(centre=(4.4, 4.1, 4.0), orientation=(1.1, 0.3, 0.7)),
        ]
    )
    prob = CellShapes3DOverlap(
        domain,
        shapes,
        periodicity=False,
        buffer_thickness_ratio=0.05,
        proj_buffer_ratio=1.0,
        rng=np.random.default_rng(123),
        dof_mode="6dof",
    )

    # Test out-of-bounds projection clamping on xyz and angles
    x_oob = np.array([-5.0, 12.0, -3.0, 15.0, -2.0, 14.0, -1.0, 7.5, -0.5, 8.0, 9.0, -2.0])
    proj = prob.projection(x_oob)
    mat = prob._as_matrix(proj)
    assert np.all((mat[:, 0] >= 0.0) & (mat[:, 0] <= 8.0))
    assert np.all((mat[:, 1] >= 0.0) & (mat[:, 1] <= 8.0))
    assert np.all((mat[:, 2] >= 0.0) & (mat[:, 2] <= 8.0))
    assert np.all((mat[:, 3:] >= 0.0) & (mat[:, 3:] <= 2.0 * PI))

    sol = prob.solve(method="nmspg", iter_max=200, epsilon=1e-6, p_bar=False)
    assert sol.status == "success"
    assert sol.f_history[-1] <= 1e-6

    # Also test generate_cell_3d wrapper with non-periodic config
    cfg_dict = {
        "num_cells": 1,
        "metadata": {"title": "nonp-3d", "rng_seed": 7, "log_level": "warning"},
        "domain": {
            "shape": "cuboid",
            "bounds": {
                "x_min": 0.0,
                "y_min": 0.0,
                "z_min": 0.0,
                "x_max": 10.0,
                "y_max": 10.0,
                "z_max": 10.0,
            },
        },
        "shapes": [
            {"name": "Sphere", "volume_fraction": 0.12, "params": {"radius": 0.8}}
        ],
        "packing": {
            "periodicity": False,
            "min_gap_ratio": 0.05,
            "proj_buffer_ratio": 1.0,
            "adjust_bounds_to_exact_vf": False,
        },
        "solver": {"init_method": "lhs", "optimiser": {"name": "nmspg", "iter_max": 100}},
        "export": {
            "output_dir": str(tmp_path / "g3d"),
            "as_array": False,
            "formats": ["json"],
            "background": 0,
            "facecolor": 255,
            "image_dimensions": [64, 64],
            "dpi": 72,
        },
    }
    pairs = generate_cell_3d(cfg_dict)
    assert len(pairs) == 1
    assert pairs[0][1].dimension == 3


def test_3d_sampler_orientations_inclusions3d_and_multisphere_plotter(tmp_path):
    """Cover PositionSampler3D, initialise_shapes_3d orientation specs, Inclusions3D & CellPlotter3D."""
    pytest.importorskip("pyvista")
    from shapeforge.cell import initialise_shapes_3d
    from shapeforge.config import ShapeConfig
    from shapeforge.plotter import CellPlotter3D
    from shapeforge.shapes_3d import Shape3D, Shape3DPose
    from shapeforge.utils import DistributionSpec

    @register_shape("test_dumbbell3d")
    class Dumbbell3D(Shape3D):
        def __init__(self, r=0.5, centre=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0)):
            self._r = float(r)
            self._pos = Shape3DPose(*centre, *orientation)

        @property
        def position(self):
            return self._pos

        @position.setter
        def position(self, pos):
            self._pos = Shape3DPose.coerce(pos)

        @property
        def volume(self):
            return 2.0 * (4.0 / 3.0) * PI * (self._r**3)

        @property
        def bounding_box(self):
            return Bounds3DCuboid(-1, -1, -1, 11, 11, 11)

        def union_of_spheres(self):
            cx, cy, cz = self._pos.centre
            return [(cx - 0.3, cy, cz, self._r), (cx + 0.3, cy, cz, self._r)]

        def clone(self):
            return Dumbbell3D(self._r, self._pos.centre, self._pos.angles)

        def to_dict(self):
            return {"r": self._r, "centre": list(self._pos.centre), "orientation": list(self._pos.angles)}

        @classmethod
        def from_dict(cls, d):
            return cls(d["r"], d["centre"], d["orientation"])

        @classmethod
        def from_params(cls, p, s):
            return cls(s["r"], (p["xc"], p["yc"], p["zc"]), p.get("orientation", (0, 0, 0)))

    dom = CellDomain3D([0, 0, 0, 10, 10, 10])
    scfg = ShapeConfig(
        name="test_dumbbell3d",
        volume_fraction=0.05,
        params={
            "r": DistributionSpec("uniform", 0.4, 0.1),
            "rx": 0.2,
            "ry": DistributionSpec("uniform", 0.0, 1.0),
            "rz": "uniform(0.0, 3.14)",
        },
    )
    incls = initialise_shapes_3d(dom, [scfg], rng=np.random.default_rng(1), init_method="uniform")
    assert len(incls) >= 1
    assert incls.area == pytest.approx(incls.volume)
    assert incls.area_fraction(dom.volume) == pytest.approx(incls.volume_fraction(dom.volume))
    assert len(incls.get_by_shape(Dumbbell3D)) == len(incls)

    with pytest.raises(ValueError, match="greater than zero"):
        incls.volume_fraction(0.0)
    with pytest.raises(ValueError, match="Expected an array of shape"):
        incls.set_positions(np.zeros((len(incls), 3)))

    # Multi-sphere PolyData merge + PDF output + custom CShape extrusion VTK/VTU
    pl = CellPlotter3D(size=(96, 96), dpi=72)
    pdf_path = tmp_path / "dumbbell3d.pdf"
    arr = pl.plot(list(incls), bounds=dom.domain, path=pdf_path)
    assert arr.shape == (96, 96, 3)
    assert pdf_path.exists() and pdf_path.stat().st_size > 0

    incls.clear()
    assert len(incls) == 0

    # Extrude custom concave CShape cell to VTK and VTU
    from shapeforge.ui.backend import run_generation_in_memory
    from shapeforge.ui.presets import PRESETS

    c_preset = PRESETS["custom_cshape"]
    c_records = run_generation_in_memory(
        c_preset.yaml_text,
        custom_shape_filename=c_preset.custom_shape_filename,
        custom_shape_code=c_preset.custom_shape_code,
    )
    c_cell = c_records[0].final_cell
    for ext in ("vtk", "vtu"):
        out_p = tmp_path / f"cshape.{ext}"
        c_cell.save(out_p, overwrite=True, extrude_thickness=1.5)
        assert out_p.exists() and out_p.stat().st_size > 0


def test_3d_matrix_box_and_boundary_clipping(tmp_path):
    """Verify matrix box default/toggle and watertight clipping to bounding box."""
    pv = pytest.importorskip("pyvista")
    import gbox as gb

    from shapeforge.cell import CellDomain2D, Inclusions2D
    from shapeforge.plotter import CellPlotter3D

    # 1. 3D Sphere crossing x=10 boundary
    domain_3d = CellDomain3D([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    shapes_3d = Inclusions3D([Sphere(1.5, [9.5, 5.0, 5.0])])
    cell_3d = Cell(domain_3d, shapes_3d)

    sp3d = CellPlotter3D(size=(128, 128))
    pl = pv.Plotter(off_screen=True)
    try:
        # Matrix enabled by default -> inclusion actor + matrix actor
        sp3d.populate_plotter(
            pl,
            list(cell_3d.shapes),
            bounds=cell_3d.domain.domain,
            show_domain_box=False,
            show_axes=False,
        )
        assert len(pl.actors) == 2

        # Matrix disabled -> only inclusion actor
        sp3d.populate_plotter(
            pl,
            list(cell_3d.shapes),
            bounds=cell_3d.domain.domain,
            show_domain_box=False,
            show_matrix=False,
            show_axes=False,
        )
        assert len(pl.actors) == 1
    finally:
        pl.close()

    # Clipped mesh stays inside [0, 10]^3 and remains manifold
    clipped_stl = tmp_path / "clipped_3d.stl"
    sp3d.save_mesh(cell_3d, clipped_stl)
    clipped_mesh = pv.read(clipped_stl)
    assert clipped_mesh.bounds[1] <= 10.0 + 1e-4
    assert clipped_mesh.is_manifold

    # Unclipped mesh extends past x=10.8
    unclipped_stl = tmp_path / "unclipped_3d.stl"
    sp3d.save_mesh(cell_3d, unclipped_stl, clip_to_bounds=False)
    unclipped_mesh = pv.read(unclipped_stl)
    assert unclipped_mesh.bounds[1] > 10.8

    # 2. Extruded 2D Circle crossing x=0 boundary
    cell_2d = Cell(
        CellDomain2D([0.0, 0.0, 10.0, 10.0]),
        Inclusions2D([gb.Circle(1.0, centre=[0.3, 5.0])]),
    )
    ext_stl = tmp_path / "clipped_ext_2d.stl"
    cell_2d.save(ext_stl, overwrite=True, extrude_thickness=2.0)
    ext_mesh = pv.read(ext_stl)
    assert ext_mesh.bounds[0] >= -1e-4
    assert np.isclose(ext_mesh.bounds[4], 0.0, atol=1e-4)
    assert np.isclose(ext_mesh.bounds[5], 2.0, atol=1e-4)


def test_3d_matrix_opacity_and_plane_slicing(tmp_path):
    """Verify matrix_opacity forwarding and X/Y/Z cutaway & planar section slicing."""
    pv = pytest.importorskip("pyvista")
    from shapeforge.plotter import CellPlotter3D

    dom = CellDomain3D([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
    shapes = Inclusions3D([Sphere(2.0, [5.0, 5.0, 5.0])])
    sp3d = CellPlotter3D(size=(128, 128), matrix_opacity=0.55)

    # 1. Cutaway along Z=0.5 -> z <= 5.0 for both inclusion and matrix
    pl = pv.Plotter(off_screen=True)
    try:
        sp3d.populate_plotter(
            pl,
            list(shapes),
            bounds=dom.domain,
            show_domain_box=False,
            show_axes=False,
            matrix_opacity=0.65,
            slice_axis="z",
            slice_position=0.5,
            slice_mode="cutaway",
        )
        mesh_actors = [a for a in pl.actors.values() if isinstance(a, pv.Actor)]
        assert len(mesh_actors) == 3  # inclusion + matrix box + slice frame
        inc_bounds = mesh_actors[0].mapper.dataset.bounds
        mat_actor = mesh_actors[1]
        assert inc_bounds[5] <= 5.0 + 1e-4
        assert np.isclose(mat_actor.prop.opacity, 0.65)
        # Matrix cut face is inset slightly behind slice plane (z=5.0) to prevent Z-fighting
        assert 4.95 <= mat_actor.mapper.dataset.bounds[5] < 5.0

        # 2. Cross-section along Y=0.5 -> front/back planar caps straddling y=5.0
        sp3d.populate_plotter(
            pl,
            list(shapes),
            bounds=dom.domain,
            show_domain_box=False,
            show_axes=False,
            slice_axis="y",
            slice_position=0.5,
            slice_mode="section",
        )
        sec_actors = [a for a in pl.actors.values() if isinstance(a, pv.Actor)]
        assert len(sec_actors) == 3
        sec_inc_b = sec_actors[0].mapper.dataset.bounds
        sec_mat_b = sec_actors[1].mapper.dataset.bounds
        assert sec_inc_b[2] < 5.0 < sec_inc_b[3]
        assert np.isclose(sec_inc_b[2], 5.0, atol=0.02)
        assert np.isclose(sec_inc_b[3], 5.0, atol=0.02)
        assert np.isclose(sec_mat_b[2], 5.0, atol=1e-4)
        assert np.isclose(sec_mat_b[3], 5.0, atol=1e-4)

        with pytest.raises(ValueError, match="slice_axis"):
            sp3d.populate_plotter(pl, list(shapes), bounds=dom.domain, slice_axis="w")
        with pytest.raises(ValueError, match="slice_mode"):
            sp3d.populate_plotter(
                pl, list(shapes), bounds=dom.domain, slice_axis="x", slice_mode="bad"
            )
    finally:
        pl.close()

    img = sp3d.plot(
        list(shapes),
        bounds=dom.domain,
        path=tmp_path / "sliced.png",
        slice_axis="x",
        slice_position=0.5,
        slice_mode="cutaway",
    )
    assert img.shape == (128, 128, 3)


