.. _cli_reference:

=============
CLI Reference
=============

The Kanam Command-Line Interface (CLI) provides a direct terminal tool for generating microstructures, managing custom shape imports, and diagnosing optimization performance.

Synopsis
========

.. code-block:: bash

   kanam generate [-h] [-o OUTPUT_DIR] [--workers WORKERS] [--progress]
                  [--log {DEBUG,INFO,WARNING,ERROR,CRITICAL}]
                  [--profile] [--profile-output PROFILE_OUTPUT]
                  [--profile-lines PROFILE_LINES]
                  [--profile-sort {cumulative,time,calls}]
                  [--custom-shapes [CUSTOM_SHAPES ...]] [--stats]
                  config_file

   kanam export [-h] [-o OUTPUT_DIR] [-f {png,jpg,jpeg,webp,npy,npz}]
                [--prefix PREFIX] [--key KEY]
                [--size WIDTH HEIGHT] [--color-mode {rgb,grayscale,binary}]
                [--background BACKGROUND] [--facecolor FACECOLOR] [--dpi DPI]
                [--custom-shapes [CUSTOM_SHAPES ...]]
                [--range RANGE | --indices INDICES]
                [--workers WORKERS] [--progress]
                [--compress-level COMPRESS_LEVEL]
                [--quality QUALITY] [--overwrite]
                input_file

   kanam stats [-h] [-o OUTPUT_DIR]
               [--metrics {all,voronoi,nnd,orientation,ripley,rdf} ...]
               [--periodic | --no-periodic] [--r-max R_MAX] [--n-bins N_BINS]
               [--reference-radius REFERENCE_RADIUS] [--per-cell]
               [--plot-format {png,pdf,none}] [--dpi DPI]
               [--range RANGE | --indices INDICES]
               [--custom-shapes [CUSTOM_SHAPES ...]]
               [--workers WORKERS] [--progress] [--json]
               inputs [inputs ...]

Command: ``generate``
=====================

Generates 2D or 3D unit cells from a YAML/JSON configuration file (supports sequential or parallel execution and bundled outputs).

Positional Arguments
--------------------

``config_file``
    Path to the YAML or JSON configuration file specifying domain bounds, inclusion phases, solver parameters, and export settings.

    Example:

    .. code-block:: bash

       kanam generate path/to/config.yaml

Options and Flags
-----------------

``-o OUTPUT_DIR, --output-dir OUTPUT_DIR``
    Override ``export.output_dir`` from the configuration file. The effective
    configuration used for the run is also saved to ``<output_dir>/config.yaml``
    for reproducibility.

``--workers WORKERS``
    Override ``num_workers`` from the configuration file (``1`` = sequential, ``0`` or ``-1`` = all available CPUs).

``--progress``
    Display a single-line progress bar (completed count, ok/fail tally, throughput, elapsed time, and ETA) and suppress per-iteration and per-cell log noise.

``--log {DEBUG, INFO, WARNING, ERROR, CRITICAL}``
    Override the logging verbosity level for the run. If omitted, Kanam uses the ``metadata.log_level`` defined in the configuration file. Case-insensitive.

    Example:

    .. code-block:: bash

       kanam generate config.yaml --log debug

``--custom-shapes [CUSTOM_SHAPES ...]``
    Optional list of paths to Python files defining custom subclasses of ``gbox.Shape2D`` or ``kanam.Shape3D``. Dynamically imports and registers the shape classes prior to configuration parsing.

    Example:

    .. code-block:: bash

       kanam generate config.yaml --custom-shapes my_shapes.py extra_shapes.py

``--stats``
    Compute statistical validation metrics after generation and save ``stats.json``,
    CSV summaries, and ``stats_summary.png`` into ``<output_dir>/stats/``.

``--profile``
    Enable execution profiling using Python's deterministic ``cProfile`` engine. Captures function call frequencies, per-call execution times, and cumulative durations. On completion, prints a formatted bottleneck report table to stdout.

    Example:

    .. code-block:: bash

       kanam generate config.yaml --profile

``--profile-output PROFILE_OUTPUT``
    Filesystem destination path for the binary profile data file. Defaults to ``<export.output_dir>/kanam.prof`` if not explicitly provided.

    Example:

    .. code-block:: bash

       kanam generate config.yaml --profile --profile-output ./perf.prof

``--profile-lines PROFILE_LINES``
    Number of top bottleneck functions to display in the console summary table (default: ``25``).

    Example:

    .. code-block:: bash

       kanam generate config.yaml --profile --profile-lines 15

``--profile-sort {cumulative, time, calls}``
    Sorting metric for the terminal profiling report (default: ``cumulative``):

    * ``cumulative``: Total time spent in the function and all subfunctions.
    * ``time``: Internal time spent solely within the function body (self-time).
    * ``calls``: Total number of times the function was invoked.

    Example:

    .. code-block:: bash

       kanam generate config.yaml --profile --profile-sort time

``-h, --help``
    Display standard command help message and exit.

Command: ``export``
===================

Supports two input modes:

* **From ``.npz`` / ``.npy``:** streams and exports raster image files (``png``, ``jpg``, ``jpeg``, ``webp``) in O(1) memory per worker.
* **From ``.jsonl``:** faithfully re-renders exact vector geometry into a new ``.npz`` / ``.npy`` 4D ``uint8`` batch archive or individual raster image files at any resolution and ``color_mode`` (without re-running the optimizer).

Examples:

.. code-block:: bash

   kanam export path/to/batch.npz -o ./imgs --format png --range 0:100 --workers 4
   kanam export path/to/batch.jsonl -o ./batch_512.npz -f npz --size 512 512 --color-mode binary --workers 4 --progress

Command: ``stats`` (alias: ``metrics``)
========================================

Evaluates statistical spatial validation metrics (Voronoi area/volume CV, nearest-neighbour distance PDFs, nearest-neighbour orientation CDF vs. CSR, Ripley's $K(r)/L(r)$, and radial distribution function $G(r)$) for a single RVE or an ensemble of RVEs.

Examples:

.. code-block:: bash

   # Analyze a single saved cell and print JSON metrics
   kanam stats output/final_0.json --json

   # Analyze a bundled batch.jsonl in parallel and export plots + CSV summaries
   kanam stats output/batch.jsonl -o output/stats --workers 4 --progress --per-cell

   # Analyze a subset of cells from an output directory
   kanam stats output/ --range 0:20 -o output/stats --plot-format pdf

Output Directory Structure
==========================

Upon execution, Kanam generates outputs inside the directory specified by ``export.output_dir``:

.. code-block:: text

   output_dir/
   ├── initial_0.png            # Unrelaxed initial state rendering (cell 0)
   ├── initial_0.json           # Serialized initial cell geometry (cell 0)
   ├── final_0.png              # Optimized, overlap-free microstructure (cell 0)
   ├── final_0.json             # Serialized final cell geometry (cell 0)
   ├── fg_variation_0.png       # Objective function f and gradient norm plot
   ├── initial_1.png            # (Cell 1 if num_cells >= 2)
   ├── final_1.png
   ├── ...
   └── kanam.prof          # Binary profiling trace (when --profile is passed)

Visualizing Performance Profiles
================================

When ``--profile`` is used, the generated ``.prof`` file can be analyzed using external profiling tools:

SnakeViz (Browser GUI)
----------------------

.. code-block:: bash

   pip install snakeviz
   snakeviz output_dir/kanam.prof

Tuna (Icicle Diagram Viewer)
----------------------------

.. code-block:: bash

   pip install tuna
   tuna output_dir/kanam.prof

VS Code Extension
-----------------

Install the **Python Profile Viewer** extension in VS Code and click on the ``kanam.prof`` file in the explorer panel.

Exit Codes
==========

* ``0``: Successful completion.
* ``1``: Runtime error, configuration validation failure, or unhandled exception.
* ``2``: Invalid command-line arguments or missing required parameters.

Interactive Web UI (``kanam-ui``)
======================================

When installed with the optional UI extra (``pip install "kanam[ui]"``),
Kanam also provides the ``kanam-ui`` command to launch the Trame + Vuetify 3 + PyVista
browser studio for 2D/3D RVE generation, 2D-to-3D extrusion, Cell Inspection, and multi-format export:

.. code-block:: bash

   kanam-ui [--server] [--host HOST] [-p PORT] [--help]

Common Options
--------------

``--server``
    Start the web server without automatically opening a browser window.

``-p PORT, --port PORT``
    TCP port for the web server (default: ``8080``; automatically falls back to the next open port if busy).

``--host HOST``
    Network interface to bind to (default: ``0.0.0.0``).

``-h, --help``
    Display all Trame server and WebSocket configuration options.

Standalone Installer Scripts
----------------------------

* **Linux / macOS** (``scripts/install.sh``):

  .. code-block:: bash

     bash scripts/install.sh [--dir PATH] [--from-repo [PATH] | --pypi | --source SPEC] \
                             [--upgrade] [--uninstall] [--launch] [-y | --yes]

* **Windows PowerShell** (``scripts/install.ps1``):

  .. code-block:: powershell

     powershell -ExecutionPolicy Bypass -File scripts\install.ps1 `
       [-InstallDir PATH] [-Source SPEC] [-PyPI] [-Upgrade] [-Uninstall] [-Launch] [-Yes]

* ``--dir`` / ``-InstallDir``: Destination folder (defaults to ``$HOME/kanam-studio``; prompts if omitted interactively). Contains ``.venv``, ``launch-kanam-ui.sh`` / ``Launch-Kanam-UI.bat``, ``kanam`` CLI wrapper, and a ``.kanam-install`` marker file.
* ``--upgrade`` / ``-Upgrade``: Upgrades Kanam and UI packages inside the existing virtual environment.
* ``--uninstall`` / ``-Uninstall``: Safely deletes the installation directory only after verifying the ``.kanam-install`` marker (prompts for confirmation unless ``--yes`` / ``-Yes`` is passed).

