# Kanam

[![CI](https://github.com/338rajesh/kanam/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/338rajesh/kanam/actions/workflows/ci.yml)
[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![Documentation Status](https://readthedocs.org/projects/kanam/badge/?version=latest)](https://kanam.readthedocs.io/en/latest/?badge=latest)
[![codecov](https://codecov.io/gh/338rajesh/kanam/graph/badge.svg)](https://codecov.io/gh/338rajesh/kanam)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI Version](https://img.shields.io/pypi/v/kanam.svg?logo=pypi&logoColor=white)](https://pypi.org/project/kanam/)
 [![Downloads](https://img.shields.io/pypi/dm/kanam.svg)](https://pypi.org/project/kanam/)

A high-performance Python package for generating 2D and 3D Representative Volume Elements (RVE) and unit cells containing geometric inclusions following specified size, orientation, and spatial distributions.

---

## Table of Contents

- [Installation](#installation)
  - [Standard Python Installation (`pip` or `uv`)](#standard-python-installation-pip-or-uv)
  - [Guided Standalone Installer (No Python Setup Required)](#guided-standalone-installer-no-python-setup-required)
  - [Docker (CLI & Web Studio, Zero Local Dependencies)](#docker-cli--web-studio-zero-local-dependencies)
  - [Developer Installation (From Source)](#developer-installation-from-source)
- [Quick Start](#quick-start)
  - [1. Command-Line Interface (CLI)](#1-command-line-interface-cli)
  - [2. Python API](#2-python-api)
- [Key Features](#key-features)
- [Configuration File Structure](#configuration-file-structure)
- [User-Defined Custom Shapes](#user-defined-custom-shapes)
  - [1. Defining a Custom Shape](#1-defining-a-custom-shape)
  - [2. Specifying in `config.yaml` or CLI](#2-specifying-in-configyaml-or-cli)
- [Interactive Web Studio (`kanam-ui`)](#interactive-web-studio-kanam-ui)
  - [UI Screenshots](#ui-screenshots)
- [3D Spherical RVE Example](#3d-spherical-rve-example)
- [Architecture](#architecture)
- [Profiling & Performance Diagnostics](#profiling--performance-diagnostics)
- [Testing](#testing)
- [License](#license)

---

Sample generated **2D** cells with $65\%$ area fraction occupied by elliptical and circular inclusions:

| Initial Random Cell | Optimized Non-Overlapping Cell |
| :-----------------: | :----------------------------: |
| <img src="docs/_static/sample_cells/initial_0.png" width="220" alt="Example initial output 0" /> | <img src="docs/_static/sample_cells/final_0.png" width="220" alt="Example final output 0" /> |
| <img src="docs/_static/sample_cells/initial_1.png" width="220" alt="Example initial output 1" /> | <img src="docs/_static/sample_cells/final_1.png" width="220" alt="Example final output 1" /> |

Sample generated **3D** periodic spherical RVE with $30\%$ volume fraction (clipped cleanly to the domain box):

| Initial Random 3D Cell | Optimized Non-Overlapping 3D Cell | Planar Cutaway Slice ($Z = 0.55$) |
| :--------------------: | :-------------------------------: | :-------------------------------: |
| ![Initial 3D spherical RVE](docs/_static/sample_cells/initial_3d.png) | ![Optimized 3D spherical RVE](docs/_static/sample_cells/final_3d.png) | ![Cutaway slice of 3D spherical RVE](docs/_static/sample_cells/final_3d_sliced.png) |

---

## Installation

### Standard Python Installation (`pip` or `uv`)

Requires Python 3.14 or newer:

```bash
pip install kanam

# Optional interactive web studio & 3D PyVista visualization:
pip install "kanam[ui]"      # Trame studio + PyVista
pip install "kanam[viz3d]"   # PyVista 3D rendering/mesh export only
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv pip install "kanam[ui]"
```

### Guided Standalone Installer (No Python Setup Required)

Run a single script that provisions Python 3.14 + a self-contained environment (via `uv`) inside any chosen folder and creates direct browser UI & CLI launchers:

<details>
<summary><strong>Linux / macOS</strong></summary>

```bash
# Install (prompts for directory if --dir is omitted; defaults to ~/kanam-studio)
bash scripts/install.sh --dir ~/kanam-studio

# Launch the browser studio (double-click Launch-Kanam-UI.command on macOS)
~/kanam-studio/launch-kanam-ui.sh

# Upgrade an existing installation in place
bash scripts/install.sh --dir ~/kanam-studio --upgrade

# Uninstall cleanly (verifies the .kanam-install marker before removing)
bash scripts/install.sh --dir ~/kanam-studio --uninstall
```

</details>

<details>
<summary><strong>Windows (PowerShell)</strong></summary>

```powershell
# Install
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -InstallDir "$HOME\kanam-studio"
# Launch: double-click Launch-Kanam-UI.bat inside that folder

# Upgrade
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -InstallDir "$HOME\kanam-studio" -Upgrade

# Uninstall cleanly (verifies the .kanam-install marker before removing)
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -InstallDir "$HOME\kanam-studio" -Uninstall
```

> Because everything lives inside the chosen directory, deleting that folder manually also removes the installation completely without affecting any system Python.

</details>

### Docker (CLI & Web Studio, Zero Local Dependencies)

Run Kanam without installing Python 3.14, `uv`, VTK, or OpenGL locally using the full image (`ghcr.io/338rajesh/kanam:latest`) or the lightweight CLI-only image (`ghcr.io/338rajesh/kanam-core:latest`):

```bash
# Launch the web studio (open http://localhost:8080)
docker run --rm -p 8080:8080 -v "$PWD:/workspace" ghcr.io/338rajesh/kanam:latest

# Lightweight 2D/3D CLI generation (data & 2D exports)
docker run --rm -v "$PWD:/workspace" ghcr.io/338rajesh/kanam-core:latest generate config.yaml
```

See the [Docker Guide](https://kanam.readthedocs.io/en/latest/docker.html) for local builds, 3D mesh exports, custom ports, and troubleshooting.

### Developer Installation (From Source)

Clone the repository and install with [uv](https://docs.astral.sh/uv/) (or `pip` in editable mode):

```bash
git clone https://github.com/338rajesh/kanam.git
cd kanam
uv sync --all-extras
```

Or using `pip`:

```bash
git clone https://github.com/338rajesh/kanam.git
cd kanam
pip install -e ".[ui]"
```

---

## Quick Start

### 1. Command-Line Interface (CLI)

Run cell generation directly from a YAML configuration file:

```bash
# Generate RVE with default configuration
kanam demo/config.yaml

# Run with verbose info/debug logging
kanam demo/config.yaml --log debug

# Profile execution to find bottlenecks
kanam demo/config.yaml --profile --profile-sort cumulative --profile-lines 25
```

### 2. Python API

```python
from pathlib import Path
from kanam.main import generate_cell_2d
from kanam.cell import Cell

# Generate cells using a configuration file or mapping
cells = generate_cell_2d("demo/config.yaml")

# Each cell pair contains (initial_cell, final_optimized_cell)
initial_cell, final_cell = cells[0]

# Inspect properties
print(f"Number of inclusions: {len(final_cell.shapes)}")
print(f"Domain area: {final_cell.domain.area:.2f}")
print(f"Inclusions area: {final_cell.shapes.area:.2f}")
print(
    f"Actual volume fraction: {final_cell.shapes.area / final_cell.domain.area:.4f}"
)

# Save or plot programmatically
final_cell.save("output/cell_0.json", overwrite=True)
final_cell.plot(
    "output/cell_0.png", size=(512, 512), background=0, foreground=255, dpi=100
)
```

---

## Key Features

* **2D & 3D Geometric Inclusions**:
  * 2D: Built-in `Circle` and `Ellipse` (via `gbox`), plus arbitrary user-defined `gbox.Shape2D` subclasses.
  * 3D: Built-in `Sphere` and extensible `kanam.Shape3D` subclasses inside `cuboid` domains.
  * Constant or statistical parameter distributions via `scipy.stats` (including `scale=0.0` for monodisperse cases).
* **High-Performance Overlap Optimization**:
  * Vectorized broad-phase queries with `scipy.spatial.cKDTree` and exact analytical gradients (`5dof` default for spheres and axisymmetric inclusions along local $Z$, or `6dof` full Euler XYZ kinematics for arbitrary non-axisymmetric shapes).
  * Non-Monotone Spectral Projected Gradient (`nmspg`) optimization engine for fast, robust overlap resolution in 2D (8-neighbor PBC) and 3D (26-neighbor PBC).
* **Advanced Spatial Initialization**:
  * Spatial point initialization with `uniform` random sampling, **Latin Hypercube Sampling (`lhs`)**, or **Sobol low-discrepancy sequences (`sobol`)** via `scipy.stats.qmc`.
* **Exact Volume Fraction Bounds**:
  * Option to dynamically scale domain bounds (`packing.adjust_bounds_to_exact_vf`) to achieve exact target volume fractions.
* **Interactive Web Studio (`kanam-ui`) & PyVista 3D Viewing**:
  * Launch a Trame + Vuetify 3 browser studio for live YAML validation, 2D/3D presets, real-time NM-SPG progress/cancellation, interactive PyVista 3D rendering, **2D-to-3D extrusion with custom thickness**, and single/ZIP exports.
* **Config-Driven Multi-Format Export**:
  * Raster/vector images: `.png`, `.jpg`, `.pdf` with customizable dimensions, DPI, background, and facecolor (Matplotlib for 2D, PyVista off-screen for 3D).
  * 3D meshes: `.vtk`, `.vtu`, and `.stl` (from 3D cells or extruded 2D cells).
  * Cell serialization: `.json`, `.yaml`, `.pkl`, and `.npz` with lossless round-trip saving and loading (`Cell.save()` / `Cell.load()`).
  * Raw microstructure arrays: `.npy` binary arrays ready for machine learning and finite element pipelines.
  * Diagnostic convergence curves: Automatically plots objective function and gradient norm histories.
* **Built-in Profiling Suite**:
  * Profile runs anytime with `--profile` to pinpoint hotspots in execution time and memory. Compatible with [SnakeViz](https://jiffyclub.github.io/snakeviz/).

---

## Configuration File Structure

Kanam is completely driven by declarative YAML configuration files:

<details>
<summary><strong>View full 2D <code>config.yaml</code> example</strong></summary>

```yaml
# ============================================================================
# Kanam Configuration
# ============================================================================

num_cells: 1

metadata:
  title: kanam-demo
  rng_seed: 42
  log_level: info        # debug | info | warning | error

domain:
  shape: rectangle
  bounds:
    x_min: 0.0
    y_min: 0.0
    x_max: 50.0
    y_max: 50.0

shapes:
  - name: Circle
    volume_fraction: 0.25
    params:
      radius: 1.0         # constant or distribution, e.g. uniform(1.0, 0.2)
  - name: Ellipse
    volume_fraction: 0.20
    params:
      semi_major_length: 2.0
      semi_minor_length: 1.0
      major_axis_angle: uniform(0.0, 1.0)

packing:
  periodicity: false
  min_gap_ratio: 0.05
  proj_buffer_ratio: 2.0
  adjust_bounds_to_exact_vf: false

solver:
  init_method: uniform   # uniform | lhs | sobol
  optimiser:
    name: nmspg
    max_iter: 1000
    epsilon: 1.0e-6

export:
  output_dir: ./scratch/outputs/test_1
  as_array: false        # save raw uint8 array as .npy
  formats:               # png, jpg, pdf, json, pkl, yml, npz
    - png
    - json
  background: 0
  facecolor: 255
  image_dimensions: [512, 512]
  dpi: 100
```

</details>

---

## User-Defined Custom Shapes

Kanam supports user-defined shapes beyond the built-in `Circle` and `Ellipse` from `gbox`. Users can implement custom 2D particles by subclassing `gbox.Shape2D` in a standalone Python file.

### 1. Defining a Custom Shape

A custom shape needs:

* `from_params(position_params, size_params)`: Factory method for spatial sampling.
* `union_of_circles() -> gb.CirclesArray`: Multi-circle decomposition used by the SPG overlap optimizer.
* `bounding_box`: Rectangular bounds for broadphase culling & periodic boundary copying.
* `area` and `clone()`: Area calculation and deep copy.
* **Plotting**: Either `to_patch()` returning a Matplotlib `Patch` (e.g. `Rectangle`, `PathPatch`) or `boundary_points()` returning an $(N, 2)$ array of boundary coordinates (rendered cleanly as a closed `Polygon`).

```python
import numpy as np
import gbox as gb
from kanam import register_shape

@register_shape("stadium")
class Stadium(gb.Shape2D):
    def __init__(self, length: float, radius: float, centre=(0.0, 0.0), orientation=None):
        self._length = float(length)
        self._radius = float(radius)
        self._position = gb.shapes_2d.Shape2DPose(centre[0], centre[1], orientation or gb.Angle.rad(0.0))

    @property
    def area(self) -> float:
        return 2.0 * self._length * self._radius + np.pi * self._radius**2

    def union_of_circles(self) -> gb.CirclesArray:
        xs = np.linspace(-self._length / 2.0, self._length / 2.0, max(3, int(np.ceil(self._length / self._radius))))
        return gb.CirclesArray(np.column_stack([xs, np.zeros_like(xs)]), np.full_like(xs, self._radius))

    def boundary_points(self) -> np.ndarray:
        # Return (N, 2) world-space boundary coordinates for crisp vector rendering
        ...

    @classmethod
    def from_params(cls, position_params, size_params):
        return cls(size_params["length"], size_params["radius"],
                   centre=(position_params["xc"], position_params["yc"]),
                   orientation=position_params.get("major_axis_angle"))
```

### 2. Specifying in `config.yaml` or CLI

<details>
<summary><strong>View custom shape <code>config.yaml</code> &amp; CLI snippet</strong></summary>

Include the script in your configuration file:

```yaml
custom_shapes:
  - "shapes/my_custom_shapes.py"

shapes:
  - name: stadium
    volume_fraction: 0.15
    params:
      length: 3.0
      radius: 0.8
```

Or pass via the CLI flag:

```bash
kanam config.yaml --custom-shapes shapes/my_custom_shapes.py
```

</details>

---

## Interactive Web Studio (`kanam-ui`)

Launch the Trame + Vuetify 3 browser studio for interactive 2D/3D RVE generation, live YAML editing and validation, PyVista 3D inspection (with matrix opacity, bounding-box clipping, planar slicing, and fullscreen mode), 2D-to-3D extrusion, and multi-format export:

```bash
kanam-ui
```

### UI Screenshots

**Home — Feature Overview & Quick-Start Presets:**

![Kanam Studio Home](docs/_static/ui/KanamUIHome.png)

**Generate Studio — Live YAML Editor & 2D Viewport:**

![Kanam Generate Studio](docs/_static/ui/KanamUI2DView.png)

**Generate Studio — Live YAML Editor & Interactive 3D PyVista Viewport:**

![Kanam Generate Studio](docs/_static/ui/KanamUI3DView.png)

**Cell Inspector — Saved RVE Metrics, Planar Slicing & Mesh Export:**

![Kanam Cell Inspector](docs/_static/ui/KanamUICellInspector.png)

---

## 3D Spherical RVE Example

<details>
<summary><strong>View 3D cuboid <code>config.yaml</code> example</strong></summary>

```yaml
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
```

</details>

---

## Architecture

A **Cell** consists of:

* **Domain**: Spatial boundary (`CellDomain2D` with `Bounds2DRectangular` or `CellDomain3D` with `Bounds3DCuboid`).
* **Inclusions**: Collection of shapes (`Inclusions2D` containing `gb.Shape2D` objects or `Inclusions3D` containing `Shape3D` objects).
  * **Positional parameters**: Centroid $(x, y)$ and orientation $\theta$ in 2D; $(x, y, z)$ with `5dof` $(\theta, \phi)$ (default) or `6dof` Euler XYZ $(r_x, r_y, r_z)$ in 3D.
  * **Size parameters**: Radius, semi-major/minor lengths, etc. Defined either as fixed numbers or `scipy.stats` distributions (`norm`, `uniform`, `lognorm`, including `scale=0.0` for constant sampling).

---

## Profiling & Performance Diagnostics

Kanam includes an integrated profiler. You can profile any generation run to analyze runtime hotspots:

```bash
# Profile and display the top 20 cumulative time hotspots
kanam demo/config.yaml --profile --profile-sort cumulative --profile-lines 20

# Visualize binary profile with SnakeViz
snakeviz scratch/outputs/test_1/kanam.prof
```

---

## Testing

Run the test suite with `pytest`:

```bash
pytest -v
```

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.
