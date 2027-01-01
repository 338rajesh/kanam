import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from kanam.batch import (
    export_batch_images,
    iter_batch_images,
    load_batch_cells,
    load_batch_images,
    load_batch_jsonl,
)
from kanam.main import CellSummary, generate_batch, main
from kanam.optim import OptimisationProblem, nmspg

CUSTOM_SHAPE_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "custom_shapes.py"
)


def _make_batch_cfg(
    out_dir: Path,
    *,
    num_cells: int = 3,
    num_workers: int = 1,
    bundle: bool = True,
    formats: list[str] | None = None,
    save_initial: bool = False,
    save_convergence_plot: bool = False,
    custom_shapes: list[str] | None = None,
) -> dict:
    cfg: dict = {
        "num_cells": num_cells,
        "num_workers": num_workers,
        "metadata": {
            "title": "batch-test",
            "rng_seed": 17,
            "log_level": "warning",
        },
        "domain": {
            "shape": "rectangle",
            "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 20.0, "y_max": 20.0},
        },
        "shapes": [
            {
                "name": "Circle",
                "volume_fraction": 0.12,
                "params": {"radius": 1.0},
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
            "optimiser": {"name": "nmspg", "max_iter": 40, "epsilon": 1e-4},
        },
        "export": {
            "output_dir": str(out_dir),
            "bundle": bundle,
            "save_initial": save_initial,
            "save_convergence_plot": save_convergence_plot,
            "formats": ["npy", "npz", "jsonl"] if formats is None else formats,
            "background": 0,
            "facecolor": 255,
            "image_dimensions": [64, 64],
            "dpi": 72,
        },
    }
    if custom_shapes is not None:
        cfg["custom_shapes"] = custom_shapes
        cfg["shapes"] = [
            {
                "name": "stadium",
                "volume_fraction": 0.10,
                "params": {"length": 2.0, "radius": 0.6},
            }
        ]
    return cfg


def test_bundle_outputs_minimal_and_no_initial_by_default(tmp_path):
    out_dir = tmp_path / "bundled"
    cfg = _make_batch_cfg(
        out_dir, num_cells=3, num_workers=1, bundle=True, formats=["npy", "npz", "jsonl"]
    )
    summaries = generate_batch(cfg, p_bar=False)
    assert len(summaries) == 3
    assert all(isinstance(s, CellSummary) for s in summaries)

    # No initial files or convergence plots written
    assert not list(out_dir.glob("initial_*"))
    assert not list(out_dir.glob("fg_variation_*"))
    assert not list(out_dir.glob("final_*"))

    # Bundled images always (N, C, H, W) uint8
    imgs_npy = load_batch_images(out_dir / "batch.npy")
    imgs_npz = load_batch_images(out_dir / "batch.npz")
    assert imgs_npy.shape == (3, 3, 64, 64)
    assert imgs_npy.dtype == np.uint8
    assert imgs_npz.shape == (3, 3, 64, 64)
    assert imgs_npz.dtype == np.uint8
    np.testing.assert_array_equal(imgs_npy, imgs_npz)

    # Minimal streaming JSONL records & cell reload
    records = load_batch_jsonl(out_dir / "batch.jsonl")
    assert len(records) == 3
    for i, rec in enumerate(records):
        assert set(rec.keys()) == {"index", "seed", "status", "cell"}
        assert rec["index"] == i
        assert rec["seed"] == 17 + i

    cells = load_batch_cells(out_dir / "batch.jsonl")
    assert len(cells) == 3
    assert all(len(c.shapes) > 0 for c in cells)


def test_bundle_parallel_matches_sequential(tmp_path):
    seq_dir = tmp_path / "seq"
    par_dir = tmp_path / "par"
    seq_cfg = _make_batch_cfg(seq_dir, num_cells=4, num_workers=1, bundle=True)
    par_cfg = _make_batch_cfg(par_dir, num_cells=4, num_workers=2, bundle=True)

    seq_sum = generate_batch(seq_cfg, p_bar=False)
    par_sum = generate_batch(par_cfg, p_bar=False)

    assert [s.index for s in seq_sum] == [0, 1, 2, 3]
    assert [s.index for s in par_sum] == [0, 1, 2, 3]
    assert [s.seed for s in seq_sum] == [s.seed for s in par_sum]
    assert [s.status for s in seq_sum] == [s.status for s in par_sum]

    np.testing.assert_array_equal(
        np.load(seq_dir / "batch.npy"),
        np.load(par_dir / "batch.npy"),
    )
    assert (seq_dir / "batch.jsonl").read_text() == (
        par_dir / "batch.jsonl"
    ).read_text()


def test_bundle_npz_only_cleans_temp_file(tmp_path):
    out_dir = tmp_path / "npz_only"
    cfg = _make_batch_cfg(out_dir, num_cells=2, num_workers=1, bundle=True, formats=["npz"])
    generate_batch(cfg, p_bar=False)

    assert (out_dir / "batch.npz").exists()
    assert not (out_dir / "batch.npy").exists()
    assert not (out_dir / ".batch_images.tmp.npy").exists()
    imgs = load_batch_images(out_dir / "batch.npz")
    assert imgs.shape == (2, 3, 64, 64)


def test_empty_formats_skips_output_dir(tmp_path):
    out_dir = tmp_path / "never_created"
    cfg = _make_batch_cfg(
        out_dir,
        num_cells=2,
        num_workers=1,
        bundle=True,
        formats=[],
        save_initial=False,
        save_convergence_plot=False,
    )
    summaries = generate_batch(cfg, p_bar=False)
    assert len(summaries) == 2
    assert not out_dir.exists()


def test_parallel_custom_shapes_bundle(tmp_path):
    out_dir = tmp_path / "custom_par"
    cfg = _make_batch_cfg(
        out_dir,
        num_cells=2,
        num_workers=2,
        bundle=True,
        formats=["jsonl"],
        custom_shapes=[str(CUSTOM_SHAPE_FIXTURE)],
    )
    summaries = generate_batch(cfg, p_bar=False)
    assert len(summaries) == 2
    records = load_batch_jsonl(out_dir / "batch.jsonl")
    assert len(records) == 2
    assert records[0]["cell"]["shapes"]["inclusions"]


def test_single_render_pass_for_multiple_image_formats(tmp_path, monkeypatch):
    from kanam.cell import Cell

    calls = 0
    orig_plot = Cell.plot

    def counting_plot(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_plot(self, *args, **kwargs)

    monkeypatch.setattr(Cell, "plot", counting_plot)

    out_dir = tmp_path / "single_render"
    cfg = _make_batch_cfg(
        out_dir,
        num_cells=1,
        num_workers=1,
        bundle=False,
        formats=["png", "pdf", "npy", "npz"],
    )
    generate_batch(cfg, p_bar=False)
    assert calls == 1
    assert (out_dir / "final_0.png").exists()
    assert (out_dir / "final_0.pdf").exists()
    assert (out_dir / "final_0.npy").exists()
    assert (out_dir / "final_0.npz").exists()


def test_nmspg_track_history_false():
    class SimpleQuad(OptimisationProblem):
        def f(self, x):
            return float(0.5 * np.sum(x**2))

        def grad_f(self, x):
            return x.copy()

        def projection(self, x):
            return x

    res = nmspg(
        SimpleQuad(), np.array([3.0, -4.0]), iter_max=20, track_history=False
    )
    assert res.status == "success"
    assert res.f_history is None
    assert res.g_norm_history is None
    assert res.final_f is not None
    assert res.final_f < 1e-10


def test_cli_workers_override(tmp_path, monkeypatch):
    out_dir = tmp_path / "cli_batch"
    cfg_path = tmp_path / "batch.yaml"
    cfg = _make_batch_cfg(
        out_dir, num_cells=2, num_workers=1, bundle=True, formats=["jsonl"]
    )
    cfg_path.write_text(yaml.safe_dump(cfg))

    monkeypatch.setattr(
        sys, "argv", ["kanam", "generate", str(cfg_path), "--workers", "2"]
    )
    main()

    assert (out_dir / "batch.jsonl").exists()
    assert len(load_batch_jsonl(out_dir / "batch.jsonl")) == 2


def test_iter_and_export_batch_images_npz_and_npy(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(12, 3, 24, 32), dtype=np.uint8)
    npz_path = tmp_path / "batch.npz"
    npy_path = tmp_path / "batch.npy"
    np.savez_compressed(npz_path, images=arr)
    np.save(npy_path, arr)

    # Full streaming read matches exact array
    for src in (npz_path, npy_path):
        streamed = list(iter_batch_images(src))
        assert [i for i, _ in streamed] == list(range(12))
        stacked = np.stack([f for _, f in streamed], axis=0)
        np.testing.assert_array_equal(stacked, arr)

    # Subset streaming (unordered input -> sorted single pass for npz)
    sub_npz = list(iter_batch_images(npz_path, indices=[9, 1, 5, 1]))
    assert [i for i, _ in sub_npz] == [1, 5, 9]
    for idx, frame in sub_npz:
        np.testing.assert_array_equal(frame, arr[idx])

    # Export PNGs in parallel with zero-padded filenames (indices 0..11 -> 2 digits)
    out_png = tmp_path / "pngs"
    written = export_batch_images(
        npz_path,
        out_png,
        fmt="png",
        prefix="rve",
        indices=[0, 5, 11],
        num_workers=2,
        compress_level=1,
    )
    assert [p.name for p in written] == ["rve_00.png", "rve_05.png", "rve_11.png"]
    with Image.open(written[1]) as img:
        np.testing.assert_array_equal(
            np.asarray(img), np.transpose(arr[5], (1, 2, 0))
        )

    # Refuses silent overwrite by default, succeeds with overwrite=True
    with pytest.raises(FileExistsError):
        export_batch_images(
            npz_path, out_png, fmt="png", prefix="rve", indices=[5], overwrite=False
        )
    export_batch_images(
        npz_path, out_png, fmt="png", prefix="rve", indices=[5], overwrite=True
    )

    # Error guards
    bad_npz = tmp_path / "bad.npz"
    np.savez(bad_npz, other=arr)
    with pytest.raises(ValueError, match="does not contain a 'images' array"):
        list(iter_batch_images(bad_npz))

    bad_dtype = tmp_path / "bad_dtype.npy"
    np.save(bad_dtype, arr.astype(np.float32))
    with pytest.raises(ValueError, match="uint8"):
        list(iter_batch_images(bad_dtype))

    bad_shape = tmp_path / "bad_shape.npy"
    np.save(bad_shape, arr[:, :, :, 0])
    with pytest.raises(ValueError, match="shape"):
        list(iter_batch_images(bad_shape))


def test_cli_export_subcommand(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(6, 3, 16, 16), dtype=np.uint8)
    npz_path = tmp_path / "batch.npz"
    np.savez_compressed(npz_path, images=arr)
    out_dir = tmp_path / "exported_imgs"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kanam",
            "export",
            str(npz_path),
            "-o",
            str(out_dir),
            "-f",
            "jpg",
            "--range",
            "1:6:2",
            "--prefix",
            "sample",
            "--workers",
            "2",
        ],
    )
    main()

    files = sorted(p.name for p in out_dir.iterdir())
    assert files == ["sample_1.jpg", "sample_3.jpg", "sample_5.jpg"]

    # Explicit indices + default output dir + overwrite
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kanam",
            "export",
            str(npz_path),
            "--indices",
            "0,4",
            "--overwrite",
        ],
    )
    main()
    default_dir = tmp_path / "batch_images"
    assert sorted(p.name for p in default_dir.iterdir()) == [
        "cell_0.png",
        "cell_4.png",
    ]


def test_cli_generate_output_dir_override_and_saved_config_reproducibility(
    tmp_path, monkeypatch
):
    from kanam.config import KanamConfig

    unused_dir = tmp_path / "from_yaml_should_not_exist"
    override_dir = tmp_path / "override_run"
    repro_dir = tmp_path / "repro_run"
    cfg_path = tmp_path / "src_config.yaml"

    cfg = _make_batch_cfg(
        unused_dir,
        num_cells=2,
        num_workers=1,
        bundle=True,
        formats=["npy", "jsonl"],
    )
    cfg["shapes"][0]["params"] = {"radius": "uniform(0.8, 0.2)"}
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kanam",
            "generate",
            str(cfg_path),
            "-o",
            str(override_dir),
            "--workers",
            "2",
            "--log",
            "debug",
        ],
    )
    main()

    assert not unused_dir.exists()
    saved_cfg_path = override_dir / "config.yaml"
    assert saved_cfg_path.exists()
    assert (override_dir / "batch.npy").exists()
    assert (override_dir / "batch.jsonl").exists()

    saved_cfg = KanamConfig.from_(saved_cfg_path)
    assert saved_cfg.export.output_dir == override_dir
    assert saved_cfg.num_workers == 2
    assert saved_cfg.metadata.log_level == "debug"

    # Re-generate strictly from the saved config.yaml into repro_dir
    monkeypatch.setattr(
        sys,
        "argv",
        ["kanam", "generate", str(saved_cfg_path), "-o", str(repro_dir)],
    )
    main()

    np.testing.assert_array_equal(
        np.load(override_dir / "batch.npy"),
        np.load(repro_dir / "batch.npy"),
    )
    assert (override_dir / "batch.jsonl").read_text() == (
        repro_dir / "batch.jsonl"
    ).read_text()


def test_color_mode_grayscale_and_binary(tmp_path):
    from PIL import Image

    # Grayscale mode -> (N, 1, H, W) uint8, 0..255
    gray_dir = tmp_path / "gray"
    gray_cfg = _make_batch_cfg(
        gray_dir,
        num_cells=2,
        num_workers=1,
        bundle=True,
        formats=["npy", "npz"],
    )
    gray_cfg["export"]["color_mode"] = "grayscale"
    generate_batch(gray_cfg, p_bar=False)

    gray_arr = load_batch_images(gray_dir / "batch.npy")
    assert gray_arr.shape == (2, 1, 64, 64)
    assert gray_arr.dtype == np.uint8
    assert gray_arr.max() == 255
    np.testing.assert_array_equal(gray_arr, load_batch_images(gray_dir / "batch.npz"))

    # Binary mode -> (N, 1, H, W) uint8, strictly {0, 1}
    bin_dir = tmp_path / "binary"
    bin_cfg = _make_batch_cfg(
        bin_dir,
        num_cells=2,
        num_workers=1,
        bundle=True,
        formats=["npy", "npz"],
    )
    bin_cfg["export"]["color_mode"] = "binary"
    generate_batch(bin_cfg, p_bar=False)

    bin_arr = load_batch_images(bin_dir / "batch.npy")
    assert bin_arr.shape == (2, 1, 64, 64)
    assert bin_arr.dtype == np.uint8
    assert set(np.unique(bin_arr)).issubset({0, 1})
    assert set(np.unique(bin_arr)) == {0, 1}

    # Export binary npz -> viewable {0, 255} grayscale PNGs
    png_dir = tmp_path / "bin_pngs"
    written = export_batch_images(bin_dir / "batch.npz", png_dir, fmt="png")
    assert len(written) == 2
    with Image.open(written[0]) as img:
        assert img.mode == "L"
        img_arr = np.asarray(img)
        assert set(np.unique(img_arr)) == {0, 255}
        np.testing.assert_array_equal(img_arr, bin_arr[0, 0] * 255)

    # Dark-on-light (background=255, facecolor=0): foreground must still be 1
    inv_dir = tmp_path / "binary_inv"
    inv_cfg = _make_batch_cfg(
        inv_dir,
        num_cells=1,
        num_workers=1,
        bundle=True,
        formats=["npy"],
    )
    inv_cfg["export"]["color_mode"] = "binary"
    inv_cfg["export"]["background"] = 255
    inv_cfg["export"]["facecolor"] = 0
    generate_batch(inv_cfg, p_bar=False)

    inv_arr = load_batch_images(inv_dir / "batch.npy")
    assert inv_arr.shape == (1, 1, 64, 64)
    assert set(np.unique(inv_arr)) == {0, 1}
    # Majority of domain is background (0), matching low VF (0.12)
    assert 0.05 < float(inv_arr.mean()) < 0.30


def test_cli_generate_progress_bar_suppresses_logs(
    tmp_path, monkeypatch, capsys
):
    from kanam.config import KanamConfig

    out_dir = tmp_path / "prog_run"
    cfg_path = tmp_path / "prog.yaml"
    cfg = _make_batch_cfg(
        out_dir, num_cells=3, num_workers=1, bundle=True, formats=["jsonl"]
    )
    cfg["metadata"]["log_level"] = "info"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    monkeypatch.setattr(
        sys,
        "argv",
        ["kanam", "generate", str(cfg_path), "--progress"],
    )
    main()

    captured = capsys.readouterr()
    assert "[Iteration " not in captured.out
    assert "Generating [" in captured.out
    assert "3/3 (100.0%)" in captured.out
    assert "done" in captured.out
    # Saved config still preserves configured log_level
    assert KanamConfig.from_(out_dir / "config.yaml").metadata.log_level == "info"

    # Also verify parallel progress bar
    par_dir = tmp_path / "prog_par"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kanam",
            "generate",
            str(cfg_path),
            "-o",
            str(par_dir),
            "--workers",
            "2",
            "--progress",
        ],
    )
    main()
    par_captured = capsys.readouterr()
    assert "3/3 (100.0%)" in par_captured.out
    assert "done" in par_captured.out
    assert "cell 0" not in par_captured.err


def test_cli_export_rerender_from_jsonl(tmp_path, monkeypatch, capsys):
    from kanam.batch import render_batch_jsonl
    from kanam.plotter import convert_image_mode

    src_dir = tmp_path / "src"
    cfg = _make_batch_cfg(
        src_dir,
        num_cells=3,
        num_workers=1,
        bundle=True,
        formats=["npy", "jsonl"],
    )
    generate_batch(cfg, p_bar=False)
    jsonl_path = src_dir / "batch.jsonl"
    cells = load_batch_cells(jsonl_path)

    # Re-render 64x64 rgb batch.jsonl -> 128x128 binary batch.npz (parallel + progress)
    out_npz = tmp_path / "batch_128_bin.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kanam",
            "export",
            str(jsonl_path),
            "-o",
            str(out_npz),
            "-f",
            "npz",
            "--size",
            "128",
            "128",
            "--color-mode",
            "binary",
            "--workers",
            "2",
            "--progress",
        ],
    )
    main()

    captured = capsys.readouterr()
    assert "Rendering [" in captured.out
    assert "3/3 (100.0%)" in captured.out
    assert out_npz.exists()
    assert not list(tmp_path.glob(".*.tmp.npy"))

    rerendered = load_batch_images(out_npz)
    assert rerendered.shape == (3, 1, 128, 128)
    assert rerendered.dtype == np.uint8
    assert set(np.unique(rerendered)) == {0, 1}

    # Matches direct exact vector re-render of cell 1
    direct = convert_image_mode(
        cells[1].plot(
            f_path=None, size=(128, 128), background=0, foreground=255, dpi=100
        ),
        "binary",
        background=0,
        foreground=255,
    )
    np.testing.assert_array_equal(rerendered[1], direct)

    # Subset re-render -> 32x32 grayscale .npy
    out_npy_dir = tmp_path / "sub_npy"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kanam",
            "export",
            str(jsonl_path),
            "-o",
            str(out_npy_dir),
            "-f",
            "npy",
            "--size",
            "32",
            "32",
            "--color-mode",
            "grayscale",
            "--indices",
            "0,2",
        ],
    )
    main()
    sub_arr = load_batch_images(out_npy_dir / "batch.npy")
    assert sub_arr.shape == (2, 1, 32, 32)
    assert sub_arr.dtype == np.uint8

    # Overwrite guard on array output
    with pytest.raises(FileExistsError):
        render_batch_jsonl(jsonl_path, out_npz, fmt="npz", size=(32, 32))

    # Rejects npy/npz output when input is already .npz
    monkeypatch.setattr(
        sys,
        "argv",
        ["kanam", "export", str(out_npz), "-f", "npz"],
    )
    with pytest.raises(SystemExit):
        main()


def test_export_rerender_jsonl_custom_shapes_parallel(tmp_path):
    src_dir = tmp_path / "custom_src"
    cfg = _make_batch_cfg(
        src_dir,
        num_cells=2,
        num_workers=1,
        bundle=True,
        formats=["jsonl"],
        custom_shapes=[str(CUSTOM_SHAPE_FIXTURE)],
    )
    generate_batch(cfg, p_bar=False)

    from kanam.batch import render_batch_jsonl

    out_npz = tmp_path / "custom_96.npz"
    written = render_batch_jsonl(
        src_dir / "batch.jsonl",
        out_npz,
        fmt="npz",
        size=(96, 96),
        color_mode="binary",
        custom_shapes=[str(CUSTOM_SHAPE_FIXTURE)],
        num_workers=2,
    )
    assert written == [out_npz]
    arr = load_batch_images(out_npz)
    assert arr.shape == (2, 1, 96, 96)
    assert set(np.unique(arr)) == {0, 1}
