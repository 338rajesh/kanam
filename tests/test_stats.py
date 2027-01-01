from __future__ import annotations

import json
import sys
from pathlib import Path

import gbox as gb
import numpy as np
import pytest
import yaml

from kanam.cell import Cell, CellDomain2D, Inclusions2D
from kanam.cell_3d import CellDomain3D, Inclusions3D
from kanam.main import generate_batch, generate_cell_2d, main
from kanam.shapes_3d import Sphere
from kanam.stats import (
    BatchStatistics,
    CellStatistics,
    compute_batch_statistics,
    compute_cell_statistics,
    compute_nnd_stats,
    compute_orientation_stats,
    compute_radial_stats,
    compute_statistics_from_paths,
    compute_voronoi_stats,
    format_statistics_table,
    plot_batch_statistics,
    plot_cell_statistics,
    render_individual_stat_plots,
    save_statistics_report,
)

CUSTOM_SHAPE_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "custom_shapes.py"
)


def _make_grid_cell_2d(nx: int = 4, ny: int = 4, spacing: float = 4.0) -> Cell:
    domain = CellDomain2D([0.0, 0.0, nx * spacing, ny * spacing])
    shapes = [
        gb.Circle(radius=0.8, centre=[(i + 0.5) * spacing, (j + 0.5) * spacing])
        for i in range(nx)
        for j in range(ny)
    ]
    return Cell(domain, Inclusions2D(shapes))


def _make_grid_cell_3d(nx: int = 3, ny: int = 3, nz: int = 3, spacing: float = 4.0) -> Cell:
    domain = CellDomain3D([0.0, 0.0, 0.0, nx * spacing, ny * spacing, nz * spacing])
    shapes = [
        Sphere(
            radius=0.8,
            centre=[(i + 0.5) * spacing, (j + 0.5) * spacing, (k + 0.5) * spacing],
        )
        for i in range(nx)
        for j in range(ny)
        for k in range(nz)
    ]
    return Cell(domain, Inclusions3D(shapes))


def test_voronoi_regular_lattices_2d_and_3d():
    cell2 = _make_grid_cell_2d(4, 4, spacing=4.0)
    for per in (True, False):
        stats2 = compute_cell_statistics(
            cell2, periodic=per, include_voronoi_polygons=True
        )
        assert stats2.voronoi is not None
        assert stats2.voronoi.cv == pytest.approx(0.0, abs=1e-10)
        assert stats2.voronoi.total_measure == pytest.approx(cell2.domain.area, rel=1e-6)
        assert stats2.voronoi.polygons is not None
        assert len(stats2.voronoi.polygons) == 16
        assert stats2.nnd is not None
        assert stats2.nnd.nnd1_mean == pytest.approx(4.0, rel=1e-6)
        assert stats2.nnd.nnd2_mean == pytest.approx(4.0, rel=1e-6)
        # Degenerate zero-variance KDE should still produce finite values
        assert np.all(np.isfinite(stats2.nnd.kde_nnd1_pdf))
        assert float(np.max(stats2.nnd.kde_nnd1_pdf)) > 1.0

    cell3 = _make_grid_cell_3d(3, 3, 3, spacing=4.0)
    for per in (True, False):
        stats3 = compute_cell_statistics(cell3, periodic=per)
        assert stats3.voronoi is not None
        assert stats3.voronoi.cv == pytest.approx(0.0, abs=1e-10)
        assert stats3.voronoi.total_measure == pytest.approx(cell3.domain.volume, rel=1e-6)
        assert stats3.nnd is not None
        assert stats3.nnd.nnd1_mean == pytest.approx(4.0, rel=1e-6)


def test_voronoi_edge_cases_and_duplicates():
    bmin = np.array([0.0, 0.0])
    bmax = np.array([10.0, 10.0])

    # Empty
    v0 = compute_voronoi_stats(np.zeros((0, 2)), bmin, bmax, periodic=True)
    assert len(v0.measures) == 0

    # Single point
    v1 = compute_voronoi_stats(np.array([[2.0, 3.0]]), bmin, bmax, periodic=False, include_polygons=True)
    assert v1.cv == pytest.approx(0.0)
    assert v1.total_measure == pytest.approx(100.0)

    # Duplicate centers + boundary point
    pts_dup = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0], [8.0, 2.0]])
    for per in (True, False):
        vd = compute_voronoi_stats(pts_dup, bmin, bmax, periodic=per, include_polygons=True)
        assert len(vd.measures) == 4
        assert vd.measures[0] == pytest.approx(vd.measures[1])
        assert vd.total_measure == pytest.approx(100.0, rel=1e-6)

    # 3D boundary + duplicate
    bmin3 = np.array([0.0, 0.0, 0.0])
    bmax3 = np.array([10.0, 10.0, 10.0])
    pts3 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [8.0, 3.0, 7.0]])
    for per in (True, False):
        v3d = compute_voronoi_stats(pts3, bmin3, bmax3, periodic=per)
        assert len(v3d.measures) == 4
        assert v3d.total_measure == pytest.approx(1000.0, rel=1e-5)


def test_periodic_vs_nonperiodic_nnd_and_orientation():
    domain = CellDomain2D([0.0, 0.0, 10.0, 10.0])
    c1 = gb.Circle(0.3, centre=[0.2, 5.0])
    c2 = gb.Circle(0.3, centre=[9.7, 5.0])
    c3 = gb.Circle(0.3, centre=[5.0, 5.0])
    cell = Cell(domain, Inclusions2D([c1, c2, c3]))

    s_per = compute_cell_statistics(cell, periodic=True)
    assert s_per.nnd is not None and s_per.orientation is not None
    # c1 -> c2 across left boundary is 0.5 along -x (180 deg)
    assert s_per.nnd.nnd1[0] == pytest.approx(0.5)
    assert s_per.orientation.theta_deg[0] == pytest.approx(180.0, abs=1e-6)
    assert s_per.orientation.theta_deg[1] == pytest.approx(0.0, abs=1e-6)

    s_non = compute_cell_statistics(cell, periodic=False)
    assert s_non.nnd is not None and s_non.orientation is not None
    # Without periodicity, c1's nearest neighbor is c3 at distance 4.8 along +x (0 deg)
    assert s_non.nnd.nnd1[0] == pytest.approx(4.8)
    assert s_non.orientation.theta_deg[0] == pytest.approx(0.0, abs=1e-6)


def test_csr_ripley_rdf_and_orientation_2d_and_3d():
    rng = np.random.default_rng(1234)
    bmin2 = np.array([0.0, 0.0])
    bmax2 = np.array([20.0, 20.0])

    for per in (True, False):
        ls = []
        gs = []
        deltas_all = []
        for _ in range(15):
            pts = rng.uniform(0.0, 20.0, (250, 2))
            rad = compute_radial_stats(pts, bmin2, bmax2, periodic=per, n_bins=40)
            ls.append(rad.l_r)
            gs.append(rad.g_r)
            # NND deltas
            from kanam.stats import _compute_nn_tree_query

            _, _, dlt = _compute_nn_tree_query(pts, bmin2, bmax2 - bmin2, per)
            deltas_all.append(dlt)
        assert float(np.mean(np.abs(np.mean(ls, axis=0)))) < 0.08
        assert float(np.mean(np.mean(gs, axis=0)[4:])) == pytest.approx(1.0, abs=0.06)
        ori = compute_orientation_stats(np.vstack(deltas_all), dimension=2)
        assert ori.theta_ks_pvalue > 0.01

    # 3D CSR check
    bmin3 = np.array([0.0, 0.0, 0.0])
    bmax3 = np.array([15.0, 15.0, 15.0])
    ls3 = []
    gs3 = []
    deltas3 = []
    for _ in range(10):
        pts3 = rng.uniform(0.0, 15.0, (250, 3))
        rad3 = compute_radial_stats(pts3, bmin3, bmax3, periodic=True, n_bins=30)
        ls3.append(rad3.l_r)
        gs3.append(rad3.g_r)
        from kanam.stats import _compute_nn_tree_query

        _, _, dlt3 = _compute_nn_tree_query(pts3, bmin3, bmax3 - bmin3, True)
        deltas3.append(dlt3)
    assert float(np.mean(np.abs(np.mean(ls3, axis=0)))) < 0.1
    assert float(np.mean(np.mean(gs3, axis=0)[4:])) == pytest.approx(1.0, abs=0.08)
    ori3 = compute_orientation_stats(np.vstack(deltas3), dimension=3)
    assert ori3.theta_ks_pvalue > 0.01
    assert ori3.phi_ks_pvalue is not None and ori3.phi_ks_pvalue > 0.01

    # Periodic r_max > 0.5*L allowed via multi-tile replication; non-periodic >= L rejected
    pts_s = rng.uniform(0.0, 15.0, (50, 3))
    rad_wide = compute_radial_stats(pts_s, bmin3, bmax3, periodic=True, r_max=12.0, n_bins=24)
    assert len(rad_wide.k_r) == 24
    with pytest.raises(ValueError, match="strictly less than"):
        compute_radial_stats(pts_s, bmin3, bmax3, periodic=False, r_max=15.0, n_bins=24)


def test_shape_factor_and_surface_gap():
    domain = CellDomain2D([0.0, 0.0, 10.0, 10.0])
    # Non-overlapping ellipses
    e1 = gb.Ellipse(semi_major_length=2.0, semi_minor_length=1.0, centre=[3.0, 5.0])
    e2 = gb.Ellipse(semi_major_length=2.0, semi_minor_length=1.0, centre=[7.5, 5.0])
    cell_ok = Cell(domain, Inclusions2D([e1, e2]))
    s_ok = compute_cell_statistics(cell_ok, periodic=False)
    assert s_ok.shape_factor_mean is not None and s_ok.shape_factor_mean > 1.0
    assert s_ok.overlap_pair_count == 0
    assert s_ok.min_surface_gap is not None and s_ok.min_surface_gap > 0.0

    # Overlapping circles
    c1 = gb.Circle(radius=1.0, centre=[4.0, 5.0])
    c2 = gb.Circle(radius=1.0, centre=[5.2, 5.0])
    cell_ov = Cell(domain, Inclusions2D([c1, c2]))
    s_ov = compute_cell_statistics(cell_ov, periodic=False)
    assert s_ov.shape_factor_mean == pytest.approx(1.0)
    assert s_ov.overlap_pair_count == 1
    assert s_ov.min_surface_gap == pytest.approx(-0.8, abs=1e-6)


def test_batch_statistics_sequential_parallel_and_reports(tmp_path):
    out_dir = tmp_path / "batch_run"
    cfg = {
        "num_cells": 4,
        "num_workers": 1,
        "metadata": {"title": "stats-batch", "rng_seed": 21, "log_level": "warning"},
        "domain": {
            "shape": "rectangle",
            "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 20.0, "y_max": 20.0},
        },
        "shapes": [
            {"name": "Circle", "volume_fraction": 0.25, "params": {"radius": 1.0}},
        ],
        "packing": {
            "periodicity": True,
            "min_gap_ratio": 0.05,
            "proj_buffer_ratio": 1.0,
            "adjust_bounds_to_exact_vf": True,
        },
        "solver": {
            "init_method": "sobol",
            "optimiser": {"name": "nmspg", "max_iter": 80, "epsilon": 1e-5},
        },
        "export": {
            "output_dir": str(out_dir),
            "bundle": True,
            "formats": ["jsonl"],
            "background": 0,
            "facecolor": 255,
            "image_dimensions": [64, 64],
            "dpi": 72,
        },
    }
    generate_batch(cfg, p_bar=False)
    jsonl_path = out_dir / "batch.jsonl"
    assert jsonl_path.is_file()

    # Streaming JSONL stats: sequential vs parallel must match
    res_seq = compute_statistics_from_paths([jsonl_path], periodic=True, num_workers=1)
    res_par = compute_statistics_from_paths([jsonl_path], periodic=True, num_workers=2)
    assert isinstance(res_seq, BatchStatistics)
    assert isinstance(res_par, BatchStatistics)
    assert res_seq.num_cells == 4
    assert res_par.num_cells == 4
    assert res_seq.voronoi_cv_mean == pytest.approx(res_par.voronoi_cv_mean, rel=1e-10)
    assert res_seq.nnd1_norm_mean == pytest.approx(res_par.nnd1_norm_mean, rel=1e-10)
    np.testing.assert_allclose(res_seq.l_r_norm_mean, res_par.l_r_norm_mean, rtol=1e-10)
    np.testing.assert_allclose(res_seq.g_r_mean, res_par.g_r_mean, rtol=1e-10)

    # Selecting 1 record via indices returns CellStatistics
    res_single = compute_statistics_from_paths([jsonl_path], indices=[1], periodic=True)
    assert isinstance(res_single, CellStatistics)
    assert res_single.index == 1

    # Directory input auto-discovers batch.jsonl
    res_dir = compute_statistics_from_paths([out_dir], periodic=True)
    assert isinstance(res_dir, BatchStatistics)
    assert res_dir.num_cells == 4

    # Plots & saving reports
    plots = render_individual_stat_plots(res_seq)
    assert set(plots.keys()) == {"voronoi", "nnd", "orientation", "ripley", "rdf"}
    assert all(p.startswith(b"\x89PNG") for p in plots.values())

    report_dir = tmp_path / "reports"
    written = save_statistics_report(res_seq, report_dir, plot_format="png")
    names = {p.name for p in written}
    assert {"stats.json", "per_cell_metrics.csv", "combined_summary.csv", "stats_summary.png"} <= names
    parsed = json.loads((report_dir / "stats.json").read_text())
    assert parsed["scope"] == "combined"
    assert parsed["num_cells"] == 4
    assert len(parsed["per_cell"]) == 4

    table_txt = format_statistics_table(res_seq)
    assert "Kanam Combined RVE Statistics (4 RVEs, 2D, Periodic)" in table_txt


def test_parallel_custom_shapes_stats(tmp_path):
    out_dir = tmp_path / "custom_stats"
    cfg = {
        "num_cells": 2,
        "num_workers": 1,
        "metadata": {"title": "custom-stats", "rng_seed": 9, "log_level": "warning"},
        "custom_shapes": [str(CUSTOM_SHAPE_FIXTURE)],
        "domain": {
            "shape": "rectangle",
            "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 20.0, "y_max": 20.0},
        },
        "shapes": [
            {
                "name": "stadium",
                "volume_fraction": 0.15,
                "params": {"length": 2.0, "radius": 0.6},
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
            "optimiser": {"name": "nmspg", "max_iter": 40},
        },
        "export": {
            "output_dir": str(out_dir),
            "bundle": True,
            "formats": ["jsonl"],
            "background": 0,
            "facecolor": 255,
            "image_dimensions": [64, 64],
            "dpi": 72,
        },
    }
    generate_batch(cfg, p_bar=False)
    res = compute_statistics_from_paths(
        [out_dir / "batch.jsonl"],
        custom_shapes=[CUSTOM_SHAPE_FIXTURE],
        num_workers=2,
    )
    assert isinstance(res, BatchStatistics)
    assert res.num_cells == 2


def test_cli_stats_and_generate_with_stats(tmp_path, monkeypatch, capsys):
    # 1) kanam generate --stats when export.formats is PNG-only (no geometry saved!)
    gen_dir = tmp_path / "gen_png_only"
    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "num_cells": 2,
        "metadata": {"title": "cli-stats", "rng_seed": 31, "log_level": "warning"},
        "domain": {
            "shape": "rectangle",
            "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 18.0, "y_max": 18.0},
        },
        "shapes": [
            {"name": "Circle", "volume_fraction": 0.15, "params": {"radius": 1.0}}
        ],
        "packing": {
            "periodicity": True,
            "min_gap_ratio": 0.05,
            "proj_buffer_ratio": 1.0,
            "adjust_bounds_to_exact_vf": False,
        },
        "solver": {
            "init_method": "sobol",
            "optimiser": {"name": "nmspg", "max_iter": 30},
        },
        "export": {
            "output_dir": str(gen_dir),
            "formats": ["png"],
            "background": 0,
            "facecolor": 255,
            "image_dimensions": [64, 64],
            "dpi": 72,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg))

    monkeypatch.setattr(
        sys, "argv", ["kanam", "generate", str(cfg_path), "--stats"]
    )
    main()
    assert (gen_dir / "stats" / "stats.json").is_file()
    assert (gen_dir / "stats" / "per_cell_metrics.csv").is_file()
    assert (gen_dir / "stats" / "stats_summary.png").is_file()

    # 2) Generate JSON bundle + invoke `kanam stats` and `kanam metrics`
    gen2_dir = tmp_path / "gen_json"
    cfg["export"]["output_dir"] = str(gen2_dir)
    cfg["export"]["formats"] = ["json"]
    cfg_path.write_text(yaml.safe_dump(cfg))
    generate_batch(cfg_path, p_bar=False)

    # Single cell `--json` stdout
    capsys.readouterr()
    monkeypatch.setattr(
        sys,
        "argv",
        ["kanam", "stats", str(gen2_dir / "final_0.json"), "--json"],
    )
    main()
    out_single = json.loads(capsys.readouterr().out)
    assert out_single["scope"] == "cell"
    assert out_single["voronoi"]["cv"] >= 0.0

    # Multiple cells with `metrics` alias + `-o` + `--plot-format pdf`
    cli_out = tmp_path / "cli_stats_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kanam",
            "metrics",
            str(gen2_dir / "final_0.json"),
            str(gen2_dir / "final_1.json"),
            "-o",
            str(cli_out),
            "--plot-format",
            "pdf",
            "--per-cell",
        ],
    )
    main()
    assert (cli_out / "stats.json").is_file()
    assert (cli_out / "per_cell_metrics.csv").is_file()
    assert (cli_out / "stats_summary.pdf").is_file()
