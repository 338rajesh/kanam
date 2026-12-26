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

    # Bundled images always (N, H, W, 3) uint8
    imgs_npy = load_batch_images(out_dir / "batch.npy")
    imgs_npz = load_batch_images(out_dir / "batch.npz")
    assert imgs_npy.shape == (3, 64, 64, 3)
    assert imgs_npy.dtype == np.uint8
    assert imgs_npz.shape == (3, 64, 64, 3)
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
    assert imgs.shape == (2, 64, 64, 3)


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
    arr = rng.integers(0, 256, size=(12, 24, 32, 3), dtype=np.uint8)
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
        np.testing.assert_array_equal(np.asarray(img), arr[5])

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
    arr = rng.integers(0, 256, size=(6, 16, 16, 3), dtype=np.uint8)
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
