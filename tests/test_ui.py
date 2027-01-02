import asyncio
import io
import zipfile

import numpy as np
import pytest

from kanam.main import generate_cell_2d_detailed
from kanam.optim import OptimisationProblem, nmspg
from kanam.ui.backend import (
    bytes_to_data_url,
    compute_cell_metrics,
    export_batch_zip_bytes,
    export_cell_bytes,
    load_cell_from_bytes,
    preview_initial_cells,
    render_cell_png_bytes,
    render_convergence_png_bytes,
    run_generation_in_memory,
    validate_yaml_text,
)
from kanam.ui.presets import PRESETS


def test_nmspg_callback_and_cancel():
    class SimpleQuad(OptimisationProblem):
        def f(self, x):
            return float(0.5 * np.sum(x**2))

        def grad_f(self, x):
            return x.copy()

        def projection(self, x):
            return x

    seen = []

    def cb(iteration, f_val, d_norm):
        seen.append((iteration, f_val, d_norm))
        return iteration < 2

    res = nmspg(SimpleQuad(), np.array([10.0, -5.0]), iter_max=50, callback=cb)
    assert res.status == "failure"
    assert res.failure_message is not None
    assert "cancelled" in res.failure_message.lower()
    assert len(seen) == 2


def test_generate_cell_2d_detailed_in_memory_and_callbacks(tmp_path):
    out_dir = tmp_path / "should_not_exist"
    cfg_dict = {
        "num_cells": 2,
        "metadata": {"title": "detailed-test", "rng_seed": 7, "log_level": "warning"},
        "domain": {
            "shape": "rectangle",
            "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 16.0, "y_max": 16.0},
        },
        "shapes": [
            {"name": "Circle", "volume_fraction": 0.15, "params": {"radius": 1.0}}
        ],
        "packing": {
            "periodicity": False,
            "min_gap_ratio": 0.05,
            "proj_buffer_ratio": 2.0,
            "adjust_bounds_to_exact_vf": False,
        },
        "solver": {
            "init_method": "sobol",
            "optimiser": {"name": "nmspg", "iter_max": 50},
        },
        "export": {
            "output_dir": str(out_dir),
            "formats": ["png", "json"],
            "background": 0,
            "facecolor": 255,
            "image_dimensions": [64, 64],
            "dpi": 72,
        },
    }

    progress_events = []
    completed = []

    records = generate_cell_2d_detailed(
        cfg_dict,
        export_files=False,
        p_bar=False,
        progress_callback=lambda ci, nc, it, itm, fv, dn: progress_events.append(
            (ci, nc, it)
        )
        or True,
        on_cell_complete=completed.append,
    )

    assert len(records) == 2
    assert len(completed) == 2
    assert not out_dir.exists()
    assert progress_events[0][1] == 2
    assert records[0].seed == 7
    assert records[1].seed == 8


def test_validate_yaml_text_builtin_and_custom():
    res = validate_yaml_text(PRESETS["polydisperse_circles"].yaml_text)
    assert res.valid
    assert res.summary["num_cells"] == 1
    assert res.summary["periodicity"] is True

    cshape_preset = PRESETS["custom_cshape"]
    res_c = validate_yaml_text(
        cshape_preset.yaml_text,
        custom_shape_filename=cshape_preset.custom_shape_filename,
        custom_shape_code=cshape_preset.custom_shape_code,
    )
    assert res_c.valid
    assert "cshape" in res_c.summary["phase_names"]

    bad_syntax = validate_yaml_text(":\n  - [unclosed")
    assert not bad_syntax.valid

    empty_cfg = validate_yaml_text("")
    assert not empty_cfg.valid


def test_ui_backend_render_metrics_and_exports():
    preset = PRESETS["periodic_multiphase"]
    previews = preview_initial_cells(preset.yaml_text)
    assert len(previews) == 2

    records = run_generation_in_memory(preset.yaml_text)
    assert len(records) == 2
    rec0 = records[0]

    # Single, side-by-side, periodic 2x2, and contact circles renders
    png_final = render_cell_png_bytes(rec0.final_cell, size=(128, 128), dpi=72)
    assert png_final.startswith(b"\x89PNG")
    assert bytes_to_data_url(png_final).startswith("data:image/png;base64,")

    png_sbs = render_cell_png_bytes(
        rec0.final_cell,
        mode="side_by_side",
        initial_cell=rec0.initial_cell,
        show_contact_circles=True,
        size=(128, 128),
        dpi=72,
    )
    assert png_sbs.startswith(b"\x89PNG")

    png_tile = render_cell_png_bytes(
        rec0.final_cell,
        periodic_tile=True,
        show_contact_circles=True,
        size=(128, 128),
        dpi=72,
    )
    assert png_tile.startswith(b"\x89PNG")

    conv_png = render_convergence_png_bytes(rec0.optimisation_result, dpi=72)
    assert conv_png.startswith(b"\x89PNG")

    metrics = compute_cell_metrics(rec0.final_cell, rec0)
    assert metrics["total_inclusions"] >= metrics["primary_inclusions"]
    assert metrics["seed"] == 5

    # Export and reload round-trip
    for ext in ("json", "jsonl", "yaml", "pkl"):
        payload, _ = export_cell_bytes(rec0.final_cell, ext)
        reloaded = load_cell_from_bytes(f"cell.{ext}", payload)
        assert len(reloaded.shapes) == len(rec0.final_cell.shapes)

    npy_bytes, _ = export_cell_bytes(rec0.final_cell, "npy", plot_kwargs={"size": (64, 64), "background": 0, "foreground": 255, "dpi": 72})
    arr = np.load(io.BytesIO(npy_bytes))
    assert arr.shape == (1, 3, 64, 64)

    npz_bytes, _ = export_cell_bytes(rec0.final_cell, "npz", plot_kwargs={"size": (64, 64), "background": 0, "foreground": 255, "dpi": 72})
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as archive:
        assert archive["images"].shape == (1, 3, 64, 64)

    zip_bytes = export_batch_zip_bytes(
        records, preset.yaml_text, formats=["json"], plot_kwargs={"size": (64, 64), "background": 0, "foreground": 255, "dpi": 72}
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert "config.yaml" in names
        assert "final_0.json" in names
        assert "final_1.json" in names
        assert "fg_variation_0.png" in names
        assert "fg_variation_1.png" in names


def test_trame_app_end_to_end():
    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    server = get_server(name="test_kanam_ui", client_type="vue3")
    app = create_app(server=server)
    html_str = app.ui.html
    assert "html-error" not in html_str
    assert app.state.config_valid is True

    import re

    href_btns = re.findall(r"<VBtn[^>]*href[^>]*>", html_str)
    assert len(href_btns) >= 3
    for tag in href_btns:
        assert 'target="_blank"' in tag
        assert 'rel="noopener noreferrer"' in tag

    app.load_preset("periodic_multiphase", go_to_studio=True)
    assert app.state.active_page == "studio"

    app.preview_initial()
    assert len(app.state.cell_items) == 2
    assert app.state.studio_image_url.startswith("data:image/png;base64,")

    asyncio.run(app.run_optimisation())
    assert len(app._records) == 2
    assert app.state.has_records is True
    assert app.state.convergence_image_url.startswith("data:image/png;base64,")

    # Switch multi-cell selection
    app.state.selected_cell_idx = 1
    app.refresh_studio_view()
    assert app.state.studio_metrics["seed"] == 6

    # Export triggers and Cell Inspector upload handler
    json_bytes = app.export_studio_cell(0, "json")
    zip_bytes = app.export_studio_zip()
    assert len(json_bytes) > 0
    assert len(zip_bytes) > 0

    app._on_inspector_cell_uploaded(
        {"name": "final_0.json", "content": json_bytes}
    )
    assert app.state.has_inspector_cell is True
    assert app.state.inspector_image_url.startswith("data:image/png;base64,")
    assert len(app.export_inspector_cell("png")) > 0


def test_2d_to_3d_extrusion_backend_and_app(tmp_path):
    pv = pytest.importorskip("pyvista")
    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.plotter import CellPlotter3D
    from kanam.ui.app import create_app
    from kanam.ui.backend import populate_3d_plotter

    # Generate a 2D periodic multiphase cell (Circles + Ellipses)
    preset = PRESETS["periodic_multiphase"]
    records = run_generation_in_memory(preset.yaml_text)
    cell_2d = records[0].final_cell

    # CellPlotter3D off-screen plot and mesh export with extrusion
    sp3d = CellPlotter3D(size=(128, 128), background=20, foreground=235)
    img = sp3d.plot(
        list(cell_2d.shapes),
        bounds=cell_2d.domain.domain,
        extrude_thickness=3.5,
    )
    assert img.shape == (128, 128, 3)

    stl_path = tmp_path / "extruded.stl"
    cell_2d.save(stl_path, overwrite=True, extrude_thickness=3.5)
    mesh = pv.read(stl_path)
    assert mesh.n_points > 0
    assert np.isclose(mesh.bounds[4], 0.0, atol=1e-4)
    assert np.isclose(mesh.bounds[5], 3.5, atol=1e-4)

    with pytest.raises(ValueError, match="extrude_thickness"):
        cell_2d.save(tmp_path / "missing_thickness.stl", overwrite=True)

    # Backend populate_3d_plotter and export_cell_bytes
    pl = pv.Plotter(off_screen=True)
    try:
        populate_3d_plotter(
            pl, cell_2d, periodic_tile=True, extrude_thickness=2.25
        )
        assert len(pl.actors) > 0
    finally:
        pl.close()

    stl_bytes, _ = export_cell_bytes(cell_2d, "stl", extrude_thickness=2.25)
    assert len(stl_bytes) > 0

    # Trame app 2D -> 3D extrusion switching in Generate Studio & Cell Inspector
    server = get_server(name="test_extrude_ui", client_type="vue3")
    app = create_app(server=server)
    assert "Extrude 3D" in app.ui.html
    assert "Thickness (Z)" in app.ui.html

    app.load_preset("periodic_multiphase", go_to_studio=True)
    app.preview_initial()
    assert app.state.dimension_mode == "2D"
    assert app.state.studio_is_extruded_2d is False

    app.state.studio_extrude_thickness = 4.0
    app.state.dimension_mode = "3D"
    app._on_dimension_mode_changed()
    assert app.state.studio_is_extruded_2d is True
    assert app.state.has_studio_3d is True
    studio_stl = app.export_studio_cell(0, "stl")
    assert len(studio_stl) > 0

    # Inspector upload + extrusion toggle
    json_bytes, _ = export_cell_bytes(cell_2d, "json")
    app.state.dimension_mode = "2D"
    app._on_inspector_cell_uploaded({"name": "cell_2d.json", "content": json_bytes})
    assert app.state.inspector_is_extruded_2d is False

    app.state.inspector_extrude_thickness = 2.5
    app.state.dimension_mode = "3D"
    app._on_dimension_mode_changed()
    assert app.state.inspector_is_extruded_2d is True
    assert len(app.export_inspector_cell("stl")) > 0


def test_ui_uploads_3d_exports_cancel_and_error_guards():
    pytest.importorskip("pyvista")
    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    server = get_server(name="test_ui_robustness", client_type="vue3")
    app = create_app(server=server)

    # YAML upload & invalid YAML upload handling
    app._on_yaml_uploaded(
        {"name": "uploaded.yaml", "content": PRESETS["polydisperse_circles"].yaml_text.encode("utf-8")}
    )
    assert app.state.yaml_download_name == "uploaded.yaml"
    assert app.state.config_valid is True

    app._on_yaml_uploaded({"name": "bad.yaml", "content": b"\xff\xfe"})
    assert "Failed to read uploaded YAML" in app.state.run_error
    app.state.run_error = ""

    # Custom shape upload handlers in Studio & Inspector
    c_preset = PRESETS["custom_cshape"]
    app._on_custom_shape_uploaded(
        {"name": "my_cshape.py", "content": c_preset.custom_shape_code.encode("utf-8")}
    )
    assert app.state.custom_shape_filename == "my_cshape.py"
    app._on_inspector_custom_uploaded(
        {"name": "my_cshape.py", "content": c_preset.custom_shape_code.encode("utf-8")}
    )
    assert app.state.inspector_custom_filename == "my_cshape.py"

    # Invalid extrusion thickness cleanly surfaces error without crashing
    app.load_preset("polydisperse_circles", go_to_studio=True)
    app.preview_initial()
    app.state.studio_extrude_thickness = -2.0
    app.state.dimension_mode = "3D"
    app._on_dimension_mode_changed()
    assert "Invalid extrusion thickness" in app.state.run_error

    # Restore valid thickness and verify PNG/VTK exports of extruded 2D cell
    app.state.studio_extrude_thickness = 1.5
    app.refresh_studio_view()
    assert app.state.run_error == ""
    assert len(app.export_studio_cell(0, "png")) > 0
    assert len(app.export_studio_cell(0, "vtk")) > 0

    # 3D preset initial view, run, 3D STL export, and 3D Inspector roundtrip
    app.load_preset("periodic_spheres_3d", go_to_studio=True)
    assert app.state.dimension_mode == "3D"
    asyncio.run(app.run_optimisation())
    app.state.studio_view_mode = "initial"
    app.refresh_studio_view()
    json_3d = app.export_studio_cell(0, "json")
    assert len(app.export_studio_cell(0, "stl")) > 0

    app._on_inspector_cell_uploaded({"name": "cell_3d.json", "content": json_3d})
    assert app.state.inspector_is_3d is True
    assert len(app.export_inspector_cell("vtu")) > 0

    # Cancellation flag triggers clean progress update
    app.state.is_running = True
    app.cancel_optimisation()
    assert app._cancel_event.is_set()
    app.state.is_running = False


def test_ui_port_resolution_fallback_and_installer_help():
    import socket
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("trame")
    from trame.app import get_server

    from kanam.ui.app import (
        _find_available_port,
        _is_port_available,
        _resolve_listen_port,
    )

    server = get_server(name="test_port_resolve", client_type="vue3")

    # Bind an ephemeral port to simulate an occupied port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy_sock:
        busy_sock.bind(("127.0.0.1", 0))
        busy_port = busy_sock.getsockname()[1]

        assert _is_port_available("127.0.0.1", busy_port) is False
        alt_port = _find_available_port("127.0.0.1", start_port=busy_port)
        assert alt_port != busy_port
        assert _is_port_available("127.0.0.1", alt_port) is True

        resolved = _resolve_listen_port(
            server, port=busy_port, host="127.0.0.1", argv=[]
        )
        assert resolved != busy_port
        assert _resolve_listen_port(server, port=0, host="127.0.0.1", argv=[]) == 0

    assert _resolve_listen_port(server, port=busy_port, host="127.0.0.1", argv=[]) == busy_port

    # Verify installer script existence and platform help command
    repo_root = Path(__file__).resolve().parents[1]
    sh_script = repo_root / "scripts" / "install.sh"
    ps_script = repo_root / "scripts" / "install.ps1"
    assert sh_script.exists() and ps_script.exists()

    if sys.platform == "win32":
        res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                f"Get-Help '{ps_script}' -Detailed | Out-String",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "InstallDir" in res.stdout
    else:
        res = subprocess.run(
            ["bash", str(sh_script), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--dir PATH" in res.stdout
        assert "--from-repo" in res.stdout


def test_print_connection_info_avoids_wildcard_urls(capsys, monkeypatch):
    import sys
    from types import SimpleNamespace

    from trame.app import get_server

    from kanam.ui.app import (
        _parse_explicit_host,
        _print_connection_info,
        _resolve_bind_host,
    )

    monkeypatch.delenv("KANAM_PUBLIC_HOST", raising=False)
    monkeypatch.delenv("KANAM_PUBLIC_PORT", raising=False)
    monkeypatch.delenv("KANAM_DOCKER", raising=False)

    wildcard_srv = SimpleNamespace(
        port=8080,
        server_options=SimpleNamespace(host="0.0.0.0"),
    )
    _print_connection_info(wildcard_srv)
    out = capsys.readouterr().out
    assert "http://127.0.0.1:8080/" in out
    assert "http://localhost:8080/" in out
    assert "http://0.0.0.0:8080/" not in out

    explicit_srv = SimpleNamespace(
        port=9090,
        server_options=SimpleNamespace(host="127.0.0.1"),
    )
    _print_connection_info(explicit_srv)
    out2 = capsys.readouterr().out
    assert "http://127.0.0.1:9090/" in out2

    # KANAM_PUBLIC_HOST / KANAM_PUBLIC_PORT override advertised URL
    monkeypatch.setenv("KANAM_PUBLIC_HOST", "127.0.0.1")
    monkeypatch.setenv("KANAM_PUBLIC_PORT", "9090")
    _print_connection_info(wildcard_srv)
    out3 = capsys.readouterr().out
    assert "http://127.0.0.1:9090/" in out3
    assert "0.0.0.0:8080" in out3

    # Explicit --host localhost is never clobbered by TRAME_DEFAULT_HOST
    monkeypatch.setenv("TRAME_DEFAULT_HOST", "0.0.0.0")
    srv = get_server(name="test_host_resolve", client_type="vue3")
    assert _parse_explicit_host(["--host", "localhost"]) == "localhost"
    assert _parse_explicit_host(["--host=127.0.0.1"]) == "127.0.0.1"
    assert _parse_explicit_host(["--port", "8080"]) is None
    assert _resolve_bind_host(srv, argv=["--host", "localhost"]) == "localhost"
    assert _resolve_bind_host(srv, argv=["--port", "8080"]) == "0.0.0.0"
    monkeypatch.setattr(sys, "argv", ["kanam-ui", "--host", "localhost"])
    assert _parse_explicit_host() == "localhost"
    assert _resolve_bind_host(srv) == "localhost"


def test_ui_matrix_and_trim_controls(tmp_path):
    pv = pytest.importorskip("pyvista")
    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    server = get_server(name="test_matrix_trim_ui", client_type="vue3")
    app = create_app(server=server)
    html_str = app.ui.html
    assert "Matrix" in html_str
    assert "Trim to Box" in html_str
    assert app.state.studio_matrix_3d is True
    assert app.state.studio_clip_3d is True
    assert app.state.studio_bg_3d == "#ffffff"
    assert app.state.studio_matrix_opacity_3d == 1.0
    assert app.state.inspector_matrix_3d is True
    assert app.state.inspector_clip_3d is True
    assert app.state.inspector_bg_3d == "#ffffff"
    assert app.state.inspector_matrix_opacity_3d == 1.0

    app.load_preset("periodic_spheres_3d", go_to_studio=True)
    app.preview_initial()
    assert len(app._studio_plotter.actors) >= 3  # inclusions + matrix + box outline
    assert tuple(app._studio_plotter.background_color.int_rgb) == (255, 255, 255)
    # Ensure XYZ orientation marker widget is registered with Trame for CameraSync rotation
    assert app._studio_3d_view is not None
    studio_widgets = app._studio_3d_view["get_widgets"]()
    assert len(studio_widgets) == 1
    assert studio_widgets[0] is app._studio_plotter.renderer.axes_widget
    assert app._inspector_3d_view is not None
    inspector_widgets = app._inspector_3d_view["get_widgets"]()
    assert len(inspector_widgets) == 1
    assert inspector_widgets[0] is app._inspector_plotter.renderer.axes_widget

    trimmed_stl = tmp_path / "ui_trimmed.stl"
    trimmed_stl.write_bytes(app.export_studio_cell(0, "stl"))
    trimmed_mesh = pv.read(trimmed_stl)
    assert trimmed_mesh.bounds[0] >= -1e-4
    assert trimmed_mesh.bounds[1] <= 15.0 + 1e-4

    # Disable matrix & clipping cleanly
    app.state.studio_matrix_3d = False
    app.state.studio_clip_3d = False
    app.refresh_studio_view()
    assert app.state.has_studio_3d is True

    # Verify matrix opacity slider, planar slice UI controls, background picker & exports
    assert "Matrix Opacity" in html_str
    assert "Slice Plane:" in html_str
    assert "Cutaway" in html_str
    assert "Section" in html_str
    assert "Background" in html_str

    app.state.studio_bg_3d = "#ffffff"
    app.state.studio_matrix_3d = True
    app.state.studio_matrix_opacity_3d = 0.70
    app.state.studio_slice_axis_3d = "z"
    app.state.studio_slice_pos_3d = 0.5
    app.state.studio_slice_mode_3d = "cutaway"
    app.refresh_studio_view()
    assert tuple(app._studio_plotter.background_color.int_rgb) == (255, 255, 255)
    assert len(app.export_studio_cell(0, "png")) > 0

    app.state.studio_slice_mode_3d = "section"
    app.refresh_studio_view()
    assert len(app.export_studio_cell(0, "png")) > 0

    # Verify Fullscreen + collapsible left panel support in Studio and Inspector
    assert "sf-viewport-card" in html_str
    assert "sf-viewport-maximized" in html_str
    assert "mdi-fullscreen" in html_str
    assert "mdi-fullscreen-exit" in html_str
    assert "studio_fullscreen" in html_str
    assert "inspector_fullscreen" in html_str
    assert "studio_sidebar_collapsed" in html_str
    assert "inspector_sidebar_collapsed" in html_str
    assert app.state.studio_fullscreen is False
    assert app.state.inspector_fullscreen is False
    assert app.state.studio_sidebar_collapsed is False
    assert app.state.inspector_sidebar_collapsed is False

    app.state.studio_sidebar_collapsed = True
    app.state.studio_fullscreen = True
    app._on_studio_sidebar_toggled()
    assert app.state.studio_sidebar_collapsed is True
    assert app.state.studio_fullscreen is True
    app.state.inspector_sidebar_collapsed = True
    app.state.inspector_fullscreen = True
    app._on_inspector_sidebar_toggled()
    assert app.state.inspector_sidebar_collapsed is True
    assert app.state.inspector_fullscreen is True


def test_ui_batch_parallel_bundle_zip_and_jsonl_inspector():
    import yaml

    from kanam.ui.backend import load_cells_from_bytes

    raw_cfg = yaml.safe_load(PRESETS["periodic_multiphase"].yaml_text)
    raw_cfg["num_workers"] = 2
    raw_cfg["export"]["bundle"] = True
    raw_cfg["export"]["save_initial"] = True
    raw_cfg["export"]["save_convergence_plot"] = False
    raw_cfg["export"]["formats"] = ["npy", "npz", "jsonl"]
    batch_yaml = yaml.safe_dump(raw_cfg, sort_keys=False)

    val = validate_yaml_text(batch_yaml)
    assert val.valid
    assert val.summary["num_workers"] == 2
    assert val.summary["bundle"] is True
    assert val.summary["save_initial"] is True
    assert val.summary["save_convergence_plot"] is False
    assert val.summary["formats"] == ["npy", "npz", "jsonl"]
    assert "workers=2" in val.message
    assert "bundled" in val.message

    completed = []
    records = run_generation_in_memory(
        batch_yaml, on_cell_complete=completed.append
    )
    assert len(records) == 2
    assert len(completed) == 2
    assert [r.index for r in records] == [0, 1]

    zip_bytes = export_batch_zip_bytes(
        records,
        batch_yaml,
        formats=["npy", "npz", "jsonl"],
        bundle=True,
        save_initial=True,
        save_convergence_plot=False,
        plot_kwargs={
            "size": (64, 64),
            "background": 0,
            "foreground": 255,
            "dpi": 72,
        },
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert "config.yaml" in names
        assert "batch.npy" in names
        assert "batch.npz" in names
        assert "batch.jsonl" in names
        assert "initial_batch.npy" in names
        assert "initial_batch.jsonl" in names
        assert "fg_variation_0.png" not in names

        arr = np.load(io.BytesIO(zf.read("batch.npy")))
        assert arr.shape == (2, 3, 64, 64)
        assert arr.dtype == np.uint8

        jsonl_bytes = zf.read("batch.jsonl")
        entries = load_cells_from_bytes("batch.jsonl", jsonl_bytes)
        assert len(entries) == 2
        assert [e["index"] for e in entries] == [0, 1]
        assert entries[0]["seed"] == 5
        assert entries[1]["seed"] == 6

    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    server = get_server(name="test_ui_batch_inspector", client_type="vue3")
    app = create_app(server=server)
    app._on_inspector_cell_uploaded(
        {"name": "batch.jsonl", "content": jsonl_bytes}
    )
    assert len(app.state.inspector_cell_items) == 2
    assert app.state.inspector_metrics["seed"] == 5
    app.state.inspector_selected_cell_idx = 1
    app._on_inspector_cell_selected(1)
    assert app.state.inspector_metrics["seed"] == 6
    assert "Select Cell in Batch" in app.ui.html


def test_ui_batch_export_tab_inspect_preview_and_run(tmp_path):
    from kanam.batch import load_batch_images
    from kanam.main import generate_batch
    from kanam.ui.backend import build_export_cli_command, inspect_export_source

    # Generate a tiny bundled batch with both npz and jsonl
    src_dir = tmp_path / "src"
    cfg = {
        "num_cells": 2,
        "num_workers": 1,
        "metadata": {"title": "ui-exp", "rng_seed": 3, "log_level": "warning"},
        "domain": {
            "shape": "rectangle",
            "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 16.0, "y_max": 16.0},
        },
        "shapes": [
            {"name": "Circle", "volume_fraction": 0.12, "params": {"radius": 1.0}}
        ],
        "packing": {
            "periodicity": False,
            "min_gap_ratio": 0.05,
            "proj_buffer_ratio": 1.0,
            "adjust_bounds_to_exact_vf": False,
        },
        "solver": {
            "init_method": "sobol",
            "optimiser": {"name": "nmspg", "max_iter": 20},
        },
        "export": {
            "output_dir": str(src_dir),
            "bundle": True,
            "color_mode": "rgb",
            "formats": ["npz", "jsonl"],
            "background": 0,
            "facecolor": 255,
            "image_dimensions": [32, 32],
            "dpi": 72,
        },
    }
    generate_batch(cfg, p_bar=False)
    npz_path = src_dir / "batch.npz"
    jsonl_path = src_dir / "batch.jsonl"

    # Backend helpers
    info_npz = inspect_export_source(npz_path)
    assert info_npz["kind"] == "npz"
    assert info_npz["shape"] == (2, 3, 32, 32)
    info_jsonl = inspect_export_source(jsonl_path)
    assert info_jsonl["kind"] == "jsonl"
    assert info_jsonl["count"] == 2

    cmd = build_export_cli_command(
        input_path=str(jsonl_path),
        output_path=str(tmp_path / "out.npz"),
        fmt="npz",
        size_w=64,
        size_h=64,
        color_mode="binary",
        workers=2,
        overwrite=True,
    )
    assert "kanam export" in cmd
    assert "-f npz" in cmd
    assert "--size 64 64" in cmd
    assert "--color-mode binary" in cmd
    assert "--workers 2" in cmd
    assert "--overwrite" in cmd

    # Trame UI tab rendering & end-to-end async execution
    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    server = get_server(name="test_ui_export_tab", client_type="vue3")
    app = create_app(server=server)
    assert "Generator" in app.ui.html
    assert "Inspector" in app.ui.html
    assert "Exporter" in app.ui.html
    assert "Equivalent CLI Command" in app.ui.html

    # 1) Unpack .npz -> PNGs
    png_dir = tmp_path / "png_out"
    app.state.export_input_path = str(npz_path)
    app.state.export_output_path = str(png_dir)
    app.state.export_format = "png"
    app.inspect_export_file()
    assert "shape=(2, 3, 32, 32)" in app.state.export_info_msg
    asyncio.run(app.run_batch_export())
    assert app.state.export_error == ""
    assert sorted(p.name for p in png_dir.iterdir()) == ["cell_0.png", "cell_1.png"]

    # 2) Re-render .jsonl -> 64x64 binary .npz
    bin_npz = tmp_path / "bin_64.npz"
    app.state.export_input_path = str(jsonl_path)
    app._refresh_export_cli_preview()
    assert "npz" in app.state.export_format_items
    app.state.export_output_path = str(bin_npz)
    app.state.export_format = "npz"
    app.state.export_size_w = 64
    app.state.export_size_h = 64
    app.state.export_color_mode = "binary"
    app._refresh_export_cli_preview()
    assert "--color-mode binary" in app.state.export_cli_preview
    asyncio.run(app.run_batch_export())
    assert app.state.export_error == ""
    assert bin_npz.exists()
    arr = load_batch_images(bin_npz)
    assert arr.shape == (2, 1, 64, 64)
    assert set(np.unique(arr)) == {0, 1}

    # 3) In-app server file browser dialog (works without tkinter/zenity)
    from kanam.ui.backend import list_dir_entries

    listing = list_dir_entries(src_dir, extensions=[".npz", ".npy", ".jsonl"])
    names = [e["name"] for e in listing["entries"]]
    assert "batch.npz" in names and "batch.jsonl" in names

    app.open_file_browser("input")
    assert app.state.fb_open is True
    assert app.state.fb_dirs_only is False
    app.state.fb_current_dir = str(src_dir)
    app.fb_navigate_to_current()
    assert any(e["name"] == "batch.npz" for e in app.state.fb_entries)
    app.fb_select_entry(str(npz_path), False)
    assert app.state.fb_open is False
    assert app.state.export_input_path == str(npz_path)
    assert "shape=(2, 3, 32, 32)" in app.state.export_info_msg

    app.open_file_browser("output")
    assert app.state.fb_open is True
    assert app.state.fb_dirs_only is True
    app.state.fb_current_dir = str(png_dir)
    app.fb_select_current_dir()
    assert app.state.fb_open is False
    assert app.state.export_output_path == str(png_dir)







def test_ui_statistics_metrics_tabs_single_and_combined():
    import json

    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    server = get_server(name="test_ui_stats_tabs", client_type="vue3")
    app = create_app(server=server)
    html_str = app.ui.html
    assert "html-error" not in html_str
    assert "studio_subtab" in html_str
    assert "inspector_subtab" in html_str
    plot_titles = {item["title"] for item in app.state.studio_stats_plot_items}
    assert "Voronoi Spatial Homogeneity" in plot_titles
    assert "Radial Distribution Function G(r)" in plot_titles

    # 1) Generate Studio: 2-cell multiphase preset -> Selected Cell & Combined metrics
    app.load_preset("periodic_multiphase", go_to_studio=True)
    asyncio.run(app.run_optimisation())
    assert app.state.studio_cell_count == 2

    # Switch to Metrics tab (adjacent to Cell View)
    app.state.studio_subtab = "metrics"
    app.refresh_studio_statistics()
    assert app.state.studio_stats_error == ""
    assert app.state.studio_stats_summary["scope"] == "cell"
    assert app.state.studio_stats_summary["dimension"] == 2
    assert set(app.state.studio_stats_plots.keys()) == {
        "voronoi",
        "nnd",
        "orientation",
        "ripley",
        "rdf",
    }
    assert all(
        url.startswith("data:image/png;base64,")
        for url in app.state.studio_stats_plots.values()
    )

    # Export single-cell stats JSON & PNG
    single_json = json.loads(app.export_studio_stats("json").decode("utf-8"))
    assert single_json["scope"] == "cell"
    assert app.export_studio_stats("png").startswith(b"\x89PNG")

    # Switch to Combined (2 RVEs)
    app.state.studio_stats_scope = "combined"
    app.refresh_studio_statistics()
    assert app.state.studio_stats_summary["scope"] == "combined"
    assert app.state.studio_stats_summary["num_cells"] == 2
    assert len(app.state.studio_stats_per_cell) == 2

    comb_json = json.loads(app.export_studio_stats("json").decode("utf-8"))
    assert comb_json["scope"] == "combined"
    assert len(comb_json["per_cell"]) == 2
    comb_csv = app.export_studio_stats("csv").decode("utf-8")
    assert "voronoi_cv" in comb_csv
    assert app.export_studio_stats("pdf").startswith(b"%PDF")

    # Jump to Cell 1 from Combined per-cell breakdown
    app.select_studio_cell_from_stats(1)
    assert app.state.selected_cell_idx == 1
    assert app.state.studio_stats_scope == "cell"
    assert app.state.studio_stats_summary["raw"]["index"] == 1

    # 2) Cell Inspector: upload bundled batch.jsonl -> Selected Cell & Combined metrics
    zip_bytes = app.export_studio_zip()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        j0 = json.loads(zf.read("final_0.json").decode("utf-8"))
        j1 = json.loads(zf.read("final_1.json").decode("utf-8"))
        jsonl_bytes = "\n".join(
            [
                json.dumps({"index": 0, "seed": 5, "status": "success", "cell": j0}),
                json.dumps({"index": 1, "seed": 6, "status": "success", "cell": j1}),
            ]
        ).encode("utf-8")

    app._on_inspector_cell_uploaded({"name": "batch.jsonl", "content": jsonl_bytes})
    assert app.state.inspector_cell_count == 2
    app.state.inspector_subtab = "metrics"
    app.refresh_inspector_statistics()
    assert app.state.inspector_stats_error == ""
    assert app.state.inspector_stats_summary["scope"] == "cell"

    app.state.inspector_stats_scope = "combined"
    app.refresh_inspector_statistics()
    assert app.state.inspector_stats_summary["scope"] == "combined"
    assert app.state.inspector_stats_summary["num_cells"] == 2
    assert len(app.state.inspector_stats_per_cell) == 2
    assert app.export_inspector_stats("png").startswith(b"\x89PNG")

    app.select_inspector_cell_from_stats(1)
    assert app.state.inspector_selected_cell_idx == 1
    assert app.state.inspector_stats_scope == "cell"

    # 3) 3D preset preview -> Metrics tab renders 3D Voronoi + theta/phi orientation
    app.load_preset("periodic_spheres_3d", go_to_studio=True)
    app.preview_initial()
    app.state.studio_subtab = "metrics"
    app.refresh_studio_statistics()
    assert app.state.studio_stats_error == ""
    assert app.state.studio_stats_summary["dimension"] == 3
    assert app.state.studio_stats_summary["voronoi_label"] == "c_vv (Voronoi)"
    assert app.state.studio_stats_plots["orientation"].startswith("data:image/png;base64,")


def test_studio_preset_selection_updates_editor_and_restores_after_edits():
    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    server = get_server(name="test_preset_editor_sync", client_type="vue3")
    app = create_app(server=server)
    app.state.ready()

    assert "@update:modelValue=" in app.ui.html
    assert 'placeholder="Custom / Select preset..."' in app.ui.html
    assert app.state.selected_preset == "polydisperse_circles"
    assert app.state.yaml_text == PRESETS["polydisperse_circles"].yaml_text

    # Selecting another preset via state updates editor text, custom shape & dimension
    with app.state:
        app.state.selected_preset = "periodic_multiphase"
    assert app.state.yaml_text == PRESETS["periodic_multiphase"].yaml_text
    assert app.state.config_valid is True
    assert app.state.dimension_mode == "2D"

    with app.state:
        app.state.selected_preset = "custom_cshape"
    assert app.state.yaml_text == PRESETS["custom_cshape"].yaml_text
    assert app.state.custom_shape_filename == "cshape.py"
    assert "class CShape" in app.state.custom_shape_code

    with app.state:
        app.state.selected_preset = "periodic_spheres_3d"
    assert app.state.yaml_text == PRESETS["periodic_spheres_3d"].yaml_text
    assert app.state.dimension_mode == "3D"
    assert app.state.custom_shape_code == ""

    # Editing YAML clears active preset so re-selecting the same preset reloads editor
    with app.state:
        app.state.yaml_text = PRESETS["periodic_spheres_3d"].yaml_text + "\n# edited"
    assert app.state.selected_preset is None

    app.load_preset("periodic_spheres_3d")
    assert app.state.selected_preset == "periodic_spheres_3d"
    assert app.state.yaml_text == PRESETS["periodic_spheres_3d"].yaml_text

    # Editing only custom_shape_code on custom_cshape clears selected_preset and restores on re-select
    app.load_preset("custom_cshape")
    with app.state:
        app.state.custom_shape_code = "# broken edit"
    assert app.state.selected_preset is None
    with app.state:
        app.state.selected_preset = "custom_cshape"
    assert app.state.custom_shape_code == PRESETS["custom_cshape"].custom_shape_code

    # Uploading a YAML clears active preset so selecting a preset still works
    with app.state:
        app._on_yaml_uploaded(
            {
                "name": "custom.yaml",
                "content": PRESETS["periodic_multiphase"].yaml_text.encode("utf-8"),
            }
        )
    app.load_preset("polydisperse_circles")
    assert app.state.selected_preset == "polydisperse_circles"
    assert app.state.yaml_text == PRESETS["polydisperse_circles"].yaml_text
    assert app.state.dimension_mode == "2D"


def test_ui_metrics_per_figure_collapse_maximise_download_and_options():
    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    server = get_server(name="test_metrics_fig_controls", client_type="vue3")
    app = create_app(server=server)

    # All metrics panels default to showing voronoi and closed popout dialog
    for prefix in ("studio", "inspector", "batch"):
        assert app.state[f"{prefix}_stats_active_fig"] == "voronoi"
        assert app.state[f"{prefix}_stats_popout"] is False

    html_str = app.ui.html
    assert "Maximise All" not in html_str
    assert "Minimise All" not in html_str
    assert "Minimise figure" not in html_str
    assert "Diagnostic Plot" in html_str
    assert "Export Cell" in html_str
    assert "Export Metrics" in html_str
    assert "Maximise figure" in html_str
    assert "Figure Options" in html_str
    assert "Download SVG" in html_str
    # Diagnostic Plot and Cell Summary live side-by-side inside the two-column row
    assert html_str.index("Diagnostic Plot") < html_str.index("Cell Summary")

    app.load_preset("periodic_multiphase", go_to_studio=True)
    app.preview_initial()
    app.state.studio_subtab = "metrics"
    app.refresh_studio_statistics()

    # Selecting another figure via the dropdown updates active figure state
    app.select_stats_figure("studio", "nnd")
    assert app.state.studio_stats_active_fig == "nnd"

    # Changing a per-figure option re-renders that figure in place
    old_nnd_url = app.state.studio_stats_plots["nnd"]
    app.update_stats_figure_option("studio", "nnd", "show_nnd2", False)
    assert app.state.studio_stats_fig_opts["nnd"]["show_nnd2"] is False
    assert app.state.studio_stats_plots["nnd"] != old_nnd_url

    app.update_stats_figure_option("studio", "voronoi", "show_particles", False)
    assert app.state.studio_stats_fig_opts["voronoi"]["show_particles"] is False
    app.update_stats_figure_option("studio", "rdf", "dpi", 200)
    assert app.state.studio_stats_fig_opts["rdf"]["dpi"] == 200

    # Per-figure downloads in PNG, PDF, and SVG
    assert app.export_studio_stat_figure("voronoi", "png").startswith(b"\x89PNG")
    assert app.export_studio_stat_figure("nnd", "pdf").startswith(b"%PDF")
    svg_bytes = app.export_studio_stat_figure("rdf", "svg")
    assert b"<svg" in svg_bytes


def test_ui_batch_statistics_jsonl_and_inspector_local_path(tmp_path):
    import json
    import yaml

    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    # Write a 3-cell JSONL batch to disk
    cfg_raw = yaml.safe_load(PRESETS["periodic_multiphase"].yaml_text)
    cfg_raw["num_cells"] = 3
    cfg_raw["solver"]["optimiser"]["iter_max"] = 40
    records = run_generation_in_memory(yaml.safe_dump(cfg_raw))
    jsonl_path = tmp_path / "batch_cells.jsonl"
    jsonl_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "index": r.index,
                    "seed": r.seed,
                    "status": r.optimisation_result.status,
                    "cell": r.final_cell.to_dict(),
                }
            )
            for r in records
        )
        + "\n",
        encoding="utf-8",
    )

    server = get_server(name="test_batch_jsonl_ui", client_type="vue3")
    app = create_app(server=server)
    assert "Batch Statistics (.jsonl)" in app.ui.html
    assert "Or Load Local File Path" in app.ui.html

    # 1) Select JSONL via Batch tab and evaluate all 3 cells
    app.state.export_input_path = str(jsonl_path)
    app.inspect_export_file()
    assert app.state.export_input_kind == "jsonl"

    asyncio.run(app.evaluate_batch_statistics())
    assert app.state.batch_stats_error == ""
    assert app.state.has_batch_stats is True
    assert app.state.export_subtab == "stats"
    assert app.state.batch_cell_count == 3
    assert app.state.batch_stats_summary["scope"] == "combined"
    assert len(app.state.batch_stats_per_cell) == 3
    assert app.state.batch_stats_active_fig == "voronoi"

    # Export combined and individual figure reports from Batch Statistics
    b_json = json.loads(app.export_batch_stats("json").decode("utf-8"))
    assert b_json["num_cells"] == 3
    b_csv = app.export_batch_stats("csv").decode("utf-8")
    assert b_csv.startswith("index,seed,") and "voronoi_cv" in b_csv
    assert app.export_batch_stat_figure("ripley", "svg").lstrip().startswith(b"<?xml") or b"<svg" in app.export_batch_stat_figure("ripley", "svg")

    # Save report folder to disk
    rep_dir = tmp_path / "saved_stats_report"
    app.state.batch_stats_report_dir = str(rep_dir)
    app.save_batch_statistics_report()
    assert app.state.batch_stats_error == ""
    assert (rep_dir / "stats.json").is_file()
    assert (rep_dir / "per_cell_metrics.csv").is_file()
    assert (rep_dir / "combined_summary.csv").is_file()
    assert (rep_dir / "stats_summary.png").is_file()

    # Range subset evaluation on JSONL (first 2 cells)
    app.state.export_selection_mode = "range"
    app.state.export_selection_value = "0:2"
    asyncio.run(app.evaluate_batch_statistics())
    assert app.state.batch_cell_count == 2
    assert len(app.state.batch_stats_per_cell) == 2

    # 2) Jump from Batch Statistics row into Cell Inspector, and test local file browser loader
    app.select_batch_cell_from_stats(1)
    assert app.state.active_page == "inspector"
    assert app.state.inspector_selected_cell_idx == 1
    assert app.state.inspector_cell_count == 3

    server2 = get_server(name="test_inspector_local_path", client_type="vue3")
    app2 = create_app(server=server2)
    app2.open_file_browser("inspector")
    assert app2.state.fb_open is True
    app2.state.fb_current_dir = str(tmp_path)
    app2.fb_navigate_to_current()
    assert any(e["name"] == "batch_cells.jsonl" for e in app2.state.fb_entries)
    app2.fb_select_entry(str(jsonl_path), False)
    assert app2.state.fb_open is False
    assert app2.state.has_inspector_cell is True
    assert app2.state.inspector_cell_count == 3
    assert app2.state.inspector_file_path == str(jsonl_path)


def test_config_form_roundtrip_and_custom_shape_discovery():
    from pathlib import Path

    from kanam.ui.config_form import (
        discover_shape_param_specs,
        form_to_yaml_text,
        yaml_text_to_form,
    )

    # Roundtrip all built-in presets through cfg_form -> YAML -> validate
    for preset_id, preset in PRESETS.items():
        form = yaml_text_to_form(preset.yaml_text)
        res = validate_yaml_text(
            form_to_yaml_text(form),
            custom_shape_filename=preset.custom_shape_filename,
            custom_shape_code=preset.custom_shape_code,
        )
        assert res.valid, f"{preset_id} failed roundtrip: {res.message}"

    # Demo config (uses max_iter, num_workers, bundle, color_mode, etc.)
    demo_yaml = (Path(__file__).resolve().parents[1] / "demo" / "config.yaml").read_text(
        encoding="utf-8"
    )
    demo_form = yaml_text_to_form(demo_yaml)
    assert demo_form["num_cells"] == 2
    assert demo_form["num_workers"] == 1
    assert demo_form["solver"]["optimiser"]["iter_key"] == "max_iter"
    assert demo_form["solver"]["optimiser"]["iter_max"] == 1000
    assert demo_form["shapes"][1]["params"][2]["mode"] == "distribution"
    assert demo_form["shapes"][1]["params"][2]["dist"] == "uniform"
    assert validate_yaml_text(form_to_yaml_text(demo_form)).valid

    # Custom CShape discovery (after loading via validate_yaml_text)
    c_preset = PRESETS["custom_cshape"]
    assert validate_yaml_text(
        c_preset.yaml_text,
        custom_shape_filename=c_preset.custom_shape_filename,
        custom_shape_code=c_preset.custom_shape_code,
    ).valid
    c_params = discover_shape_param_specs("cshape", dim=2)
    assert [p["key"] for p in c_params] == ["r_small", "r_curve", "c_theta"]


def test_studio_widget_builder_and_yaml_sync():
    import yaml

    pytest.importorskip("trame")
    pytest.importorskip("trame_vuetify")
    from trame.app import get_server

    from kanam.ui.app import create_app

    server = get_server(name="test_studio_widgets", client_type="vue3")
    app = create_app(server=server)
    app.state.ready()
    html_str = app.ui.html
    assert "html-error" not in html_str
    assert app.state.ui_theme == "dark"
    assert app.state.active_page == "home"
    assert ':theme="ui_theme"' in html_str
    assert ':mandatory="false"' in html_str
    assert "active_page === 'home' ? null : active_page" in html_str
    assert "active_page = ($event || active_page)" in html_str
    assert "if ($event)" not in html_str
    assert "mdi-weather-night" in html_str
    assert "mdi-weather-sunny" in html_str
    assert "VAppBarNavIcon" not in html_str
    assert "@click=\"active_page = 'home'\"" in html_str
    assert "value=\"home\"" not in html_str
    assert "2D Shapes:" not in html_str
    assert "3D Shapes:" not in html_str
    assert "Quick-Start Presets" not in html_str
    assert html_str.index("2x2 Periodic Tile") < html_str.index("sf-viewport-canvas")
    assert html_str.index("Download All (.zip)") < html_str.index("sf-viewport-canvas")
    assert "Generate" in html_str
    assert "Run Optimise" not in html_str
    assert html_str.index("Preview Initial") < html_str.index("Custom / Select preset...")
    assert "VAutocomplete" in html_str
    assert "rayleigh" in str(app.state.cfg_param_type_options)
    opt_values = [o["value"] for o in app.state.cfg_param_type_options]
    assert opt_values[0] == "Constant"
    assert opt_values.index("uniform") < opt_values.index("anglit")
    assert "VChipGroup" not in html_str
    assert "Diagnostic Plot" in html_str
    assert "studio_stats_active_fig" in html_str
    assert app.state.studio_config_mode == "form"
    assert app.state.studio_config_tab == "shapes"
    assert "studio_config_mode === 'form' ? 'YAML' : 'Widgets'" in html_str
    for tab_label in ("Setup", "Shapes", "Solver", "Export"):
        assert tab_label in html_str
    assert "Add Phase" in html_str
    assert "Volume Fraction" in html_str

    # 1) Edit scalar, packing, solver, export fields via widget callbacks
    app.update_config_field("num_cells", 2)
    app.update_config_field("metadata.rng_seed", 11)
    app.update_config_field("packing.periodicity", False)
    app.update_config_field("solver.init_method", "lhs")
    app.update_config_field("export.color_mode", "binary")
    assert app.state.selected_preset is None
    assert app.state.config_valid is True

    parsed = yaml.safe_load(app.state.yaml_text)
    assert parsed["num_cells"] == 2
    assert parsed["metadata"]["rng_seed"] == 11
    assert parsed["packing"]["periodicity"] is False
    assert parsed["solver"]["init_method"] == "lhs"
    assert parsed["export"]["color_mode"] == "binary"

    # 2) Add second shape phase, switch type to Ellipse, toggle mode & edit params
    app.add_shape_phase()
    assert len(app.state.cfg_form["shapes"]) == 2
    app.change_shape_type(1, "ellipse")
    assert [p["key"] for p in app.state.cfg_form["shapes"][1]["params"]] == [
        "semi_major_length",
        "semi_minor_length",
        "major_axis_angle",
    ]
    app.update_shape_vf(1, 0.25)
    app.update_shape_param_type(0, 0, "Constant")
    app.update_shape_param_field(0, 0, "value", 1.25)
    app.update_shape_param_type(1, 0, "norm")
    app.update_shape_param_field(1, 0, "loc", 2.0)
    app.update_shape_param_field(1, 0, "scale", 0.2)
    assert app.state.cfg_total_vf == pytest.approx(0.6)
    assert app.state.config_valid is True

    parsed2 = yaml.safe_load(app.state.yaml_text)
    assert parsed2["shapes"][0]["params"]["radius"] == pytest.approx(1.25)
    assert parsed2["shapes"][1]["params"]["semi_major_length"] == "norm(2.0, 0.2)"

    # Preview initial works directly from widget-generated YAML
    app.preview_initial()
    assert len(app.state.cell_items) == 2

    # 3) Add/remove custom param & remove phase
    app.add_shape_param(0, "extra_param")
    assert any(p["key"] == "extra_param" for p in app.state.cfg_form["shapes"][0]["params"])
    app.remove_shape_param(0, 1)
    assert len(app.state.cfg_form["shapes"][0]["params"]) == 1
    app.remove_shape_phase(1)
    assert len(app.state.cfg_form["shapes"]) == 1

    # 4) Switching to 3D preset updates cfg_is_3d, shape options, and widgets
    app.load_preset("periodic_spheres_3d", go_to_studio=True)
    assert app.state.cfg_is_3d is True
    assert app.state.cfg_form["domain"]["shape"] == "cuboid"
    assert [opt["value"] for opt in app.state.cfg_shape_options] == ["sphere"]

    # 5) Editing raw YAML syncs back into cfg_form widgets
    with app.state:
        app.state.yaml_text = PRESETS["periodic_multiphase"].yaml_text
    assert app.state.cfg_is_3d is False
    assert app.state.cfg_form["metadata"]["title"] == "dual-phase-composite"
    assert len(app.state.cfg_form["shapes"]) == 2

