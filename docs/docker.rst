.. _docker_guide:

============
Docker Guide
============

Kanam provides multi-architecture container images (``linux/amd64`` and ``linux/arm64``) on GitHub Container Registry so you can run the CLI and the interactive Web Studio without installing Python 3.14, ``uv``, VTK, or OpenGL libraries locally.

Available Images
================

.. list-table::
   :header-rows: 1
   :widths: 32 16 52

   * - Image / Target
     - Approx. Size
     - Included Capabilities
   * - ``ghcr.io/338rajesh/kanam:latest``
       (``--target ui``, default)
     - ~1.43 GB
     - Full ``kanam`` CLI, ``kanam-ui`` Trame + PyVista web studio, headless 3D off-screen rendering (``.png``, ``.pdf``), and 3D mesh export (``.vtk``, ``.vtu``, ``.stl``).
   * - ``ghcr.io/338rajesh/kanam-core:latest``
       (``--target core``)
     - ~482 MB
     - Lightweight CLI-only image for **2D and 3D** cell generation, ``stats``, and ``export`` (supports ``.json``, ``.jsonl``, ``.yaml``, ``.pkl``, and 2D ``.png``/``.pdf``/``.npy``/``.npz``; omits VTK/PyVista/Trame/Mesa).

Launching the Interactive Web Studio (``kanam-ui``)
===================================================

Run the full image with port ``8080`` published and your working directory mounted to ``/workspace``:

.. code-block:: bash

   docker run --rm -p 8080:8080 -v "$PWD:/workspace" ghcr.io/338rajesh/kanam:latest

Then open **http://localhost:8080** (or **http://127.0.0.1:8080**) in your browser.

.. note::

   Inside the container, ``kanam-ui`` binds to ``0.0.0.0:8080`` so Docker's port mapping (``-p <HOST_PORT>:8080``) can forward traffic. If you mapped another host port (such as ``-p 9090:8080``), open ``http://localhost:9090`` (or ``http://127.0.0.1:9090``) in your browser.

If port ``8080`` is already occupied on your host machine (or you want to restrict binding to a specific host IP such as ``127.0.0.1``), configure it in Docker's ``-p`` flag and optionally pass ``KANAM_PUBLIC_HOST`` / ``KANAM_PUBLIC_PORT`` so the printed URL matches:

.. code-block:: bash

   docker run --rm -p 127.0.0.1:9090:8080 \
     -e KANAM_PUBLIC_HOST=127.0.0.1 -e KANAM_PUBLIC_PORT=9090 \
     -v "$PWD:/workspace" ghcr.io/338rajesh/kanam:latest

Then open **http://127.0.0.1:9090**.

.. note::

   In Docker bridge mode (``-p ...:8080``), keep the container listening on ``0.0.0.0`` (default) and choose the host IP/port in ``-p <HOST_IP>:<HOST_PORT>:8080``. Passing ``--host 127.0.0.1`` inside the container only works with ``--network host`` on Linux.

Running the ``kanam`` CLI
=========================

Mount your project directory to ``/workspace`` and pass ``kanam`` (or any subcommand such as ``generate``, ``export``, or ``stats``):

Using ``kanam-core`` (Lightweight 2D & 3D Data/2D Exports)
-----------------------------------------------------------

.. code-block:: bash

   # Generate 2D/3D cells from a config in the current directory
   docker run --rm -v "$PWD:/workspace" ghcr.io/338rajesh/kanam-core:latest generate config.yaml

   # Run statistical validation metrics
   docker run --rm -v "$PWD:/workspace" ghcr.io/338rajesh/kanam-core:latest stats output/

   # Re-render or extract a batch archive
   docker run --rm -v "$PWD:/workspace" ghcr.io/338rajesh/kanam-core:latest export output/batch.jsonl -f png

Using ``kanam`` (3D PyVista Rendering & Mesh Export)
----------------------------------------------------

Use the full image when your configuration exports 3D images (``.png``, ``.jpg``, ``.pdf``) or 3D meshes (``.vtk``, ``.vtu``, ``.stl``):

.. code-block:: bash

   docker run --rm -v "$PWD:/workspace" ghcr.io/338rajesh/kanam:latest kanam generate config_3d.yaml

Preserving Host File Ownership on Linux
---------------------------------------

On Linux hosts, pass ``--user "$(id -u):$(id -g)"`` so files written into ``/workspace`` are owned by your host user instead of the container UID:

.. code-block:: bash

   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/workspace" \
     ghcr.io/338rajesh/kanam-core:latest generate config.yaml

Building Locally from Source
============================

Clone the repository and build either target from the root ``Dockerfile``:

.. code-block:: bash

   # Full UI + 3D PyVista image
   docker build -t kanam .

   # Lightweight CLI-only image
   docker build --target core -t kanam-core .

Helper Runner Script
--------------------

The repository also includes ``scripts/kanam-docker.sh``, which builds the local image automatically if it does not exist yet:

.. code-block:: bash

   # Launch the web studio (auto-builds kanam:latest if missing)
   bash scripts/kanam-docker.sh

   # Run lightweight CLI generation (auto-builds kanam-core:latest if missing)
   bash scripts/kanam-docker.sh --core generate demo/config.yaml

Environment & Troubleshooting
=============================

The ``ui`` image configures headless rendering defaults automatically:

* ``PYVISTA_OFF_SCREEN=true`` and ``VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow`` for off-screen 3D rendering without an X11 display (falls back to Mesa ``llvmpipe`` when ``/dev/dri`` is absent).
* ``TRAME_SERVER=1`` and ``TRAME_DEFAULT_HOST=0.0.0.0`` so ``kanam-ui`` listens on all interfaces without trying to open a browser inside the container.
* ``MPLCONFIGDIR=/tmp/mpl`` and ``XDG_CACHE_HOME=/tmp/.cache`` so non-root and ``--user`` runs can write Matplotlib and Mesa shader caches cleanly.

Common Issues
-------------

* **Cannot reach the UI in your browser:** Verify you passed ``-p 8080:8080`` to ``docker run`` and are visiting ``http://localhost:8080`` (not ``http://0.0.0.0:8080``).
* **Port already allocated:** Map another host port such as ``-p 9090:8080`` while keeping container port ``8080``.
* **Permission denied writing outputs on Linux:** Ensure your host folder is writable by your user and add ``--user "$(id -u):$(id -g)"`` to ``docker run``.
