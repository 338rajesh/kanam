"""
Interactive Web UI Subpackage for ShapeForge.
=============================================

Provides a browser-based Trame + Vuetify 3 studio launched via the
``shapeforge-ui`` console script. Designed around three coordinated views:

1. **Home**: Feature guide, built-in 2D/3D quick-start presets, and documentation links.
2. **Generate Studio**: YAML configuration editor (upload/download/live validation),
   optional custom Python shape editor, asynchronous 2D/3D NM-SPG execution with
   progress and cancellation, multi-cell switching, interactive 3D PyVista
   rendering (including 2D-to-3D extrusion with configurable thickness),
   convergence plots, and single/batch ZIP exports (including VTK/VTU/STL meshes).
3. **Cell Inspector**: Standalone viewer and re-exporter for previously saved
   cell files (``.json``, ``.yaml``, ``.pkl``, ``.npz``) with 2D-to-3D extrusion
   and mesh export.

Notes
-----
Install the optional UI dependencies before launching:

.. code-block:: bash

   pip install "shapeforge[ui]"
"""

from __future__ import annotations

from typing import Any


def main(**kwargs: Any) -> None:
    """
    Launch the ShapeForge Trame web interface.

    Parameters
    ----------
    **kwargs : Any
        Optional keyword arguments forwarded directly to
        ``trame_server.core.Server.start`` (for example, ``port=8080`` or
        ``open_browser=False``).

    Raises
    ------
    ImportError
        If optional UI dependencies (``trame``, ``trame-vuetify``) are not installed.

    Examples
    --------
    Launch from the command line:

    .. code-block:: bash

       shapeforge-ui --port 8080
    """
    try:
        from .app import main as _run_app
    except ModuleNotFoundError as exc:
        raise ImportError(
            "ShapeForge UI dependencies are not installed. "
            'Install them with: pip install "shapeforge[ui]"'
        ) from exc
    _run_app(**kwargs)


__all__ = ["main"]
