"""
Microstructure cell plotting and Matplotlib rendering engine.
=============================================================

Extends ``gbox.ShapesPlotter`` to support both native geometric shapes
(:class:`gbox.Circle`, :class:`gbox.Ellipse`, :class:`gbox.CirclesArray`) and
user-defined custom subclasses of :class:`gbox.Shape2D`.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import Any

import gbox as gb
import numpy as np
from matplotlib.patches import Patch
from matplotlib.patches import Polygon as MplPolygon


def _to_rgb(color: Any) -> tuple[int, int, int]:
    """
    Convert a flexible color specification into an integer (R, G, B) tuple.

    Supports named colors (e.g. ``'white'``, ``'red'``), hex codes (e.g. ``'#ffffff'``),
    integer grayscale values in [0, 255], or 3-element float/int tuples.

    Parameters
    ----------
    color : Any
        Color specification in string, integer, or tuple format.

    Returns
    -------
    tuple of int
        3-tuple ``(R, G, B)`` with values in $[0, 255]$.
    """
    try:
        from gbox.plots.render import _to_rgb as gbox_to_rgb

        return gbox_to_rgb(color)
    except (ImportError, ValueError, AttributeError):
        import matplotlib.colors as mcolors

        r, g, b = mcolors.to_rgb(color)
        return (round(r * 255), round(g * 255), round(b * 255))


class CellPlotter(gb.ShapesPlotter):
    """
    Plotter supporting both native gbox shapes and user-defined custom shapes.

    Renders collections of 2D geometric inclusions into Matplotlib figures
    or directly into rasterized NumPy image arrays.

    For custom shapes (subclasses of :class:`gbox.Shape2D`), rendering priority is:

    1. If the shape defines :meth:`to_patch` or :meth:`as_patch`, it uses the returned
       Matplotlib :class:`matplotlib.patches.Patch` (or sequence of patches) directly.
    2. If the shape defines :meth:`boundary_points` or :meth:`get_boundary_points`,
       it renders the boundary coordinates as a closed :class:`matplotlib.patches.Polygon`.
    3. If the shape defines :meth:`body_boundary_points` or :meth:`local_boundary_points`,
       it transforms the body-frame coordinates using the shape's pose into world
       coordinates and renders as a closed polygon.
    4. If none of these are defined, a descriptive :exc:`TypeError` is raised.

    Parameters
    ----------
    **kwargs : Any
        Keyword arguments forwarded to ``gbox.ShapesPlotter`` (e.g. ``size``,
        ``background``, ``foreground``, ``dpi``).

    Examples
    --------
    >>> import gbox as gb
    >>> from kanam.plotter import CellPlotter
    >>> plotter = CellPlotter(background='black', foreground='white', size=(256, 256))
    >>> circles = [gb.Circle(1.0, centre=[2, 2]), gb.Circle(1.0, centre=[5, 5])]
    >>> arr = plotter.plot(circles, bounds=gb.Bounds2DRectangular(0, 0, 10, 10))
    >>> arr.shape
    (256, 256, 3)
    """

    def _normalize(
        self, shapes: Any
    ) -> list[tuple[Any, tuple[int, int, int]]]:
        """
        Normalize input shapes into a sequence of ``(shape, rgb_color)`` tuples.

        Parameters
        ----------
        shapes : Any
            Single shape, list of shapes, or list of ``(shape, color)`` tuples.

        Returns
        -------
        list of tuple
            List of ``(shape_instance, (r, g, b))`` pairs.
        """
        if not isinstance(shapes, Sequence) or isinstance(
            shapes, (str, bytes, np.ndarray)
        ):
            shapes = [shapes]

        items: list[tuple[Any, tuple[int, int, int]]] = []
        for item in shapes:
            if isinstance(item, tuple) and len(item) == 2:
                items.append((item[0], _to_rgb(item[1])))
            else:
                items.append((item, self._foreground))
        return items

    def _to_patches(self, shape: Any) -> list[Patch]:
        """
        Convert a shape instance into a list of Matplotlib Patch objects.

        Parameters
        ----------
        shape : gb.Shape2D
            Shape instance to convert.

        Returns
        -------
        list of Patch
            One or more Matplotlib patch objects representing the shape geometry.

        Raises
        ------
        TypeError
            If the shape cannot be converted to patches via built-in handlers,
            ``to_patch()``, or ``boundary_points()``.
        """
        # Built-in native gbox shapes
        if isinstance(shape, (gb.Circle, gb.Ellipse, gb.CirclesArray)):
            return super()._to_patches(shape)

        # 1. Custom shape defines to_patch() or as_patch()
        for method_name in ("to_patch", "as_patch"):
            if hasattr(shape, method_name) and callable(
                getattr(shape, method_name)
            ):
                res = getattr(shape, method_name)()
                if isinstance(res, Patch):
                    return [res]
                elif isinstance(res, (list, tuple)):
                    return list(res)

        # 2. Custom shape defines boundary_points() or get_boundary_points()
        for method_name in ("boundary_points", "get_boundary_points"):
            if hasattr(shape, method_name):
                attr = getattr(shape, method_name)
                pts = attr() if callable(attr) else attr
                if pts is not None:
                    arr = np.asarray(pts, dtype=float)
                    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
                        return [MplPolygon(arr, closed=True)]

        # 3. Custom shape defines body_boundary_points() or local_boundary_points()
        for method_name in ("body_boundary_points", "local_boundary_points"):
            if hasattr(shape, method_name):
                attr = getattr(shape, method_name)
                pts = attr() if callable(attr) else attr
                if pts is not None:
                    arr = np.asarray(pts, dtype=float)
                    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
                        x = float(shape.position.x)
                        y = float(shape.position.y)
                        th = float(shape.position.orientation.radians)
                        c, s = np.cos(th), np.sin(th)
                        xs = x + c * arr[:, 0] - s * arr[:, 1]
                        ys = y + s * arr[:, 0] + c * arr[:, 1]
                        world_pts = np.column_stack([xs, ys])
                        return [MplPolygon(world_pts, closed=True)]

        raise TypeError(
            f"Custom shape '{type(shape).__name__}' cannot be plotted: "
            "it must implement either 'to_patch()' returning a matplotlib Patch, "
            "or 'boundary_points()' returning an (N, 2) array of boundary coordinates."
        )


def _require_pyvista() -> Any:
    """Lazily import ``pyvista`` with an informative optional-dependency error."""
    try:
        import pyvista as pv
    except ModuleNotFoundError as exc:
        raise ImportError(
            "3D visualization requires PyVista. "
            'Install it with: pip install "kanam[viz3d]"'
        ) from exc
    return pv


def _to_unit_rgb(color: Any) -> tuple[float, float, float]:
    """Convert grayscale int/string/tuple into normalized RGB floats in [0, 1]."""
    if isinstance(color, (int, float)) and not isinstance(color, bool):
        val = max(0.0, min(1.0, float(color) / 255.0))
        return (val, val, val)
    r, g, b = _to_rgb(color)
    return (r / 255.0, g / 255.0, b / 255.0)


def normalize_rgb_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize a rendered grayscale, RGB, or RGBA image into ``(H, W, 3)`` ``uint8``.
    """
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8, copy=False)
    if arr.ndim == 2:
        return np.repeat(arr[..., np.newaxis], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return np.ascontiguousarray(arr[..., :3])
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(arr)
    raise ValueError(
        f"Expected rendered image with shape (H, W), (H, W, 1), (H, W, 3), or (H, W, 4), got {arr.shape}."
    )


def convert_image_mode(
    image: np.ndarray,
    color_mode: str = "rgb",
    *,
    background: int = 0,
    foreground: int = 255,
) -> np.ndarray:
    """
    Convert a rendered image into a contiguous 3D ``(C, H, W)`` ``uint8`` array.

    - ``'rgb'``: shape ``(3, H, W)``, values ``0..255``.
    - ``'grayscale'``: shape ``(1, H, W)``, values ``0..255``.
    - ``'binary'``: shape ``(1, H, W)``, values ``{0, 1}`` (thresholded at the
      midpoint between ``background`` and ``foreground``, with foreground = 1).
    """
    mode = color_mode.strip().lower()
    if mode == "rgb":
        rgb_hwc = normalize_rgb_image(image)
        return np.ascontiguousarray(np.transpose(rgb_hwc, (2, 0, 1)))

    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8, copy=False)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[..., 0]
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[..., :3].astype(np.float32)
        gray = np.rint(
            0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        ).astype(np.uint8)
    else:
        raise ValueError(
            f"Expected rendered image with shape (H, W), (H, W, 1), (H, W, 3), or (H, W, 4), got {arr.shape}."
        )

    if mode == "grayscale":
        return np.ascontiguousarray(gray[np.newaxis, ...])
    if mode == "binary":
        threshold = (float(background) + float(foreground)) * 0.5
        if foreground >= background:
            mask = (gray >= threshold).astype(np.uint8)
        else:
            mask = (gray <= threshold).astype(np.uint8)
        return np.ascontiguousarray(mask[np.newaxis, ...])
    raise ValueError(
        f"Unsupported color_mode '{color_mode}'. Expected 'rgb', 'grayscale', or 'binary'."
    )


def save_rendered_image(
    image: np.ndarray,
    path: str | Path,
    *,
    dpi: int = 100,
    color_mode: str = "rgb",
    background: int = 0,
    foreground: int = 255,
) -> Path:
    """
    Save an already-rendered image array to ``png``, ``jpg``, ``jpeg``, ``pdf``,
    ``webp``, ``npy``, or ``npz`` without re-rendering the scene.

    For ``.npy`` and ``.npz``, images are saved as 4D ``(1, C, H, W)`` ``uint8``
    (``C=3`` for ``'rgb'``, ``C=1`` for ``'grayscale'`` and ``'binary'`` with
    values in ``{0, 1}``). For raster image files, ``'binary'`` masks are scaled
    to ``{0, 255}`` so saved images remain viewable.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    mode = color_mode.strip().lower()
    converted = convert_image_mode(
        image, mode, background=background, foreground=foreground
    )

    if ext == ".npy":
        np.save(out_path, converted[np.newaxis, ...])
        return out_path
    if ext == ".npz":
        np.savez_compressed(out_path, images=converted[np.newaxis, ...])
        return out_path

    from PIL import Image

    if converted.shape[0] == 1:
        frame = converted[0]
        if mode == "binary":
            frame = (frame * 255).astype(np.uint8)
        img = Image.fromarray(frame)
    else:
        img = Image.fromarray(np.transpose(converted, (1, 2, 0)))
    if ext == ".pdf":
        img.save(out_path, resolution=float(dpi))
    else:
        img.save(out_path)
    return out_path


class CellPlotter3D:
    """
    PyVista-based 3D visualization and mesh exporter for 3D and extruded 2D unit cells.

    Supports native spherical inclusions (:class:`~kanam.shapes_3d.Sphere`),
    future non-spherical :class:`~kanam.shapes_3d.Shape3D` subclasses
    implementing either ``to_mesh()`` or ``union_of_spheres()``, and 2D
    :class:`gbox.Shape2D` inclusions extruded along $+Z$ by a prescribed
    thickness.

    Parameters
    ----------
    size : tuple of (int, int), optional
        Viewport pixel resolution ``(width, height)`` (default: ``(512, 512)``).
    background : Any, optional
        Background color as grayscale integer in [0, 255] or named color (default: 0).
    foreground : Any, optional
        Default inclusion mesh color (default: 255).
    dpi : int, optional
        DPI metadata when saving raster figures (default: 100).
    resolution : int, optional
        Tessellation resolution for spherical surfaces and extruded curves (default: 24).
    show_matrix : bool, optional
        Whether to render the translucent base matrix / domain volume inside the
        bounding box (default: True).
    matrix_opacity : float, optional
        Opacity of the rendered base matrix volume in ``(0, 1]`` (default: 1.0).
    matrix_color : Any or None, optional
        Optional color for the base matrix block. Defaults to a neutral slate tint.
    clip_to_bounds : bool, optional
        Whether to trim inclusions protruding outside the domain bounding box with
        watertight planar caps (default: True).
    slice_axis : {'x', 'y', 'z'} or None, optional
        Optional axis normal for planar slicing through the cell (default: None).
    slice_position : float, optional
        Normalized slice plane position in ``[0, 1]`` along ``slice_axis``
        (default: 0.5).
    slice_mode : {'cutaway', 'section'}, optional
        Slicing mode when ``slice_axis`` is set: ``'cutaway'`` clips half the
        volume with solid capped faces; ``'section'`` displays only the flat
        planar cross-section (default: ``'cutaway'``).
    """

    def __init__(
        self,
        size: Sequence[int] = (512, 512),
        background: Any = 0,
        foreground: Any = 255,
        dpi: int = 100,
        resolution: int = 24,
        *,
        show_matrix: bool = True,
        matrix_opacity: float = 1.0,
        matrix_color: Any = None,
        clip_to_bounds: bool = True,
        slice_axis: str | None = None,
        slice_position: float = 0.5,
        slice_mode: str = "cutaway",
    ) -> None:
        self._size: tuple[int, int] = (int(size[0]), int(size[1]))
        self._background = background
        self._foreground = foreground
        self._dpi: int = int(dpi)
        self._resolution: int = int(resolution)
        self._show_matrix: bool = bool(show_matrix)
        self._matrix_opacity: float = float(matrix_opacity)
        self._matrix_color = matrix_color
        self._clip_to_bounds: bool = bool(clip_to_bounds)
        self._slice_axis: str | None = slice_axis
        self._slice_position: float = float(slice_position)
        self._slice_mode: str = slice_mode

    @staticmethod
    def _resolve_bounds_dict(
        bounds: Any, *, extrude_thickness: float | None = None
    ) -> dict[str, float] | None:
        """Normalize 2D or 3D domain bounds into a 6-key float dictionary."""
        if bounds is None:
            return None
        b_dict = (
            dict(bounds.bounds)
            if hasattr(bounds, "bounds")
            else (
                {
                    "x_min": float(bounds.x_min),
                    "x_max": float(bounds.x_max),
                    "y_min": float(bounds.y_min),
                    "y_max": float(bounds.y_max),
                }
                if hasattr(bounds, "x_min")
                else None
            )
        )
        if b_dict is None:
            return None
        if "z_min" not in b_dict or "z_max" not in b_dict:
            b_dict["z_min"] = 0.0
            b_dict["z_max"] = float(extrude_thickness if extrude_thickness is not None else 1.0)
        return {k: float(v) for k, v in b_dict.items()}

    @staticmethod
    def _clip_polydata_to_box(
        mesh: Any,
        bounds_6: tuple[float, float, float, float, float, float],
    ) -> Any:
        """Clip a surface mesh cleanly to an axis-aligned box with capped faces."""
        pv = _require_pyvista()
        if mesh is None or mesh.n_cells == 0:
            return pv.PolyData()

        xmin, xmax, ymin, ymax, zmin, zmax = bounds_6
        mb = mesh.bounds
        tol = 1e-7

        # Fast rejection if entirely outside any face
        if (
            mb[1] <= xmin + tol
            or mb[0] >= xmax - tol
            or mb[3] <= ymin + tol
            or mb[2] >= ymax - tol
            or mb[5] <= zmin + tol
            or mb[4] >= zmax - tol
        ):
            return pv.PolyData()

        # Fast accept if completely inside all faces
        if (
            mb[0] >= xmin - tol
            and mb[1] <= xmax + tol
            and mb[2] >= ymin - tol
            and mb[3] <= ymax + tol
            and mb[4] >= zmin - tol
            and mb[5] <= zmax + tol
        ):
            return mesh

        planes = (
            (0, True, (xmin, 0.0, 0.0), (1.0, 0.0, 0.0)),
            (0, False, (xmax, 0.0, 0.0), (-1.0, 0.0, 0.0)),
            (1, True, (0.0, ymin, 0.0), (0.0, 1.0, 0.0)),
            (1, False, (0.0, ymax, 0.0), (0.0, -1.0, 0.0)),
            (2, True, (0.0, 0.0, zmin), (0.0, 0.0, 1.0)),
            (2, False, (0.0, 0.0, zmax), (0.0, 0.0, -1.0)),
        )
        cur = mesh.clean()
        for axis, is_min, orig, norm in planes:
            if cur.n_cells == 0:
                return pv.PolyData()
            cb = cur.bounds
            if is_min:
                if cb[2 * axis] >= orig[axis] - tol:
                    continue
                if cb[2 * axis + 1] <= orig[axis] + tol:
                    return pv.PolyData()
            else:
                if cb[2 * axis + 1] <= orig[axis] + tol:
                    continue
                if cb[2 * axis] >= orig[axis] - tol:
                    return pv.PolyData()
            cur = cur.clip_closed_surface(normal=norm, origin=orig)
        return cur

    @staticmethod
    def _slice_polydata_plane(
        mesh: Any,
        axis_idx: int,
        cut_coord: float,
        *,
        mode: str = "cutaway",
    ) -> Any:
        """Cut a closed surface mesh along a coordinate plane or extract its planar cap."""
        pv = _require_pyvista()
        if mesh is None or mesh.n_cells == 0:
            return pv.PolyData()

        tol = 1e-6
        mb = mesh.bounds
        b_min = mb[2 * axis_idx]
        b_max = mb[2 * axis_idx + 1]

        if b_min >= cut_coord - tol:
            return pv.PolyData()
        if b_max <= cut_coord + tol:
            return mesh if mode == "cutaway" else pv.PolyData()

        norm = tuple(-1.0 if i == axis_idx else 0.0 for i in range(3))
        orig = tuple(cut_coord if i == axis_idx else 0.0 for i in range(3))
        cut = mesh.clean().clip_closed_surface(normal=norm, origin=orig)
        if cut.n_cells == 0 or mode == "cutaway":
            return cut

        center = cut.cell_centers().points[:, axis_idx]
        mask = np.abs(center - cut_coord) < 1e-4
        if not mask.any():
            return pv.PolyData()
        return cut.extract_cells(mask).extract_surface(algorithm=None)

    @staticmethod
    def _plane_quad_corners(
        bounds_6: tuple[float, float, float, float, float, float],
        axis_idx: int,
        coord: float,
    ) -> tuple[tuple[float, float, float], ...]:
        """Return 4 ordered rectangle corners for an axis-aligned plane inside ``bounds_6``."""
        xmin, xmax, ymin, ymax, zmin, zmax = bounds_6
        if axis_idx == 0:
            return (
                (coord, ymin, zmin),
                (coord, ymax, zmin),
                (coord, ymax, zmax),
                (coord, ymin, zmax),
            )
        if axis_idx == 1:
            return (
                (xmin, coord, zmin),
                (xmax, coord, zmin),
                (xmax, coord, zmax),
                (xmin, coord, zmax),
            )
        return (
            (xmin, ymin, coord),
            (xmax, ymin, coord),
            (xmax, ymax, coord),
            (xmin, ymax, coord),
        )

    def _shape_2d_boundary_loops(
        self, shape: Any, *, resolution: int | None = None
    ) -> list[np.ndarray]:
        """Extract closed 2D polygon boundary loops ``(N, 2)`` for a 2D shape."""
        n_pts = max(32, int(resolution or self._resolution) * 2)
        theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)

        if isinstance(shape, gb.Circle):
            cx = float(shape.position.x)
            cy = float(shape.position.y)
            r = float(shape.radius)
            return [np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta)])]

        if isinstance(shape, gb.Ellipse):
            cx = float(shape.position.x)
            cy = float(shape.position.y)
            a = float(shape.semi_major_length)
            b = float(shape.semi_minor_length)
            ang = float(shape.position.orientation.radians)
            ca, sa = np.cos(ang), np.sin(ang)
            lx = a * np.cos(theta)
            ly = b * np.sin(theta)
            wx = cx + ca * lx - sa * ly
            wy = cy + sa * lx + ca * ly
            return [np.column_stack([wx, wy])]

        plotter2d = CellPlotter()
        loops: list[np.ndarray] = []
        for patch in plotter2d._to_patches(shape):
            path = patch.get_path().interpolated(4).transformed(patch.get_patch_transform())
            for poly in path.to_polygons():
                pts = np.asarray(poly, dtype=float)
                if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
                    pts = pts[:-1]
                if len(pts) >= 3:
                    loops.append(pts)
        return loops

    def _shape_2d_extruded_polydata(
        self,
        shape: Any,
        *,
        thickness: float,
        z_min: float = 0.0,
        resolution: int | None = None,
    ) -> Any:
        """Extrude a 2D inclusion along ``+Z`` into a capped 3D PyVista ``PolyData``."""
        pv = _require_pyvista()
        t_val = float(thickness)
        if t_val <= 0.0:
            raise ValueError(f"Extrusion thickness must be > 0, got {thickness!r}.")

        loops = self._shape_2d_boundary_loops(shape, resolution=resolution)
        if not loops:
            return pv.PolyData()

        meshes: list[Any] = []
        for pts2d in loops:
            pts3d = np.column_stack([pts2d, np.full(len(pts2d), float(z_min))])
            n = len(pts3d)
            poly = pv.PolyData(pts3d, faces=np.hstack([[n], np.arange(n)]))
            tri = poly.triangulate()
            ext = tri.extrude((0.0, 0.0, t_val), capping=True)
            meshes.append(ext)

        return pv.merge(meshes) if len(meshes) > 1 else meshes[0]

    def _shape_to_polydata(
        self,
        shape: Any,
        *,
        resolution: int | None = None,
        extrude_thickness: float | None = None,
    ) -> Any:
        """Convert a 3D shape (or extruded 2D shape) into a PyVista ``PolyData`` mesh."""
        if extrude_thickness is not None and not hasattr(shape, "union_of_spheres"):
            return self._shape_2d_extruded_polydata(
                shape, thickness=float(extrude_thickness), resolution=resolution
            )

        pv = _require_pyvista()
        res = resolution or self._resolution

        for method_name in ("to_mesh", "as_mesh"):
            if hasattr(shape, method_name) and callable(getattr(shape, method_name)):
                return getattr(shape, method_name)()

        spheres = shape.union_of_spheres()
        if len(spheres) == 1:
            cx, cy, cz, r = spheres[0]
            return pv.Sphere(
                radius=float(r),
                center=(float(cx), float(cy), float(cz)),
                theta_resolution=res,
                phi_resolution=res,
            )

        merged = pv.PolyData()
        for cx, cy, cz, r in spheres:
            s_mesh = pv.Sphere(
                radius=float(r),
                center=(float(cx), float(cy), float(cz)),
                theta_resolution=res,
                phi_resolution=res,
            )
            merged = merged.merge(s_mesh) if merged.n_points > 0 else s_mesh
        return merged

    def build_multiblock(
        self,
        shapes: Sequence[Any],
        *,
        resolution: int | None = None,
        extrude_thickness: float | None = None,
    ) -> Any:
        """
        Convert a sequence of 3D (or extruded 2D) inclusions into a ``pyvista.MultiBlock`` dataset.

        Parameters
        ----------
        shapes : Sequence of Shape3D or Shape2D
            3D inclusion shapes (or 2D inclusions when ``extrude_thickness`` is given).
        resolution : int, optional
            Surface tessellation resolution override.
        extrude_thickness : float or None, optional
            If provided, extrude 2D inclusions along ``+Z`` by this thickness.

        Returns
        -------
        pyvista.MultiBlock
            Multi-block container holding one PolyData mesh per inclusion.
        """
        pv = _require_pyvista()
        blocks = pv.MultiBlock()
        for idx, shape in enumerate(shapes):
            blocks[f"inclusion_{idx}_{type(shape).__name__}"] = self._shape_to_polydata(
                shape,
                resolution=resolution,
                extrude_thickness=extrude_thickness,
            )
        return blocks

    def populate_plotter(
        self,
        plotter: Any,
        shapes: Sequence[Any],
        *,
        bounds: Any = None,
        show_domain_box: bool = True,
        show_matrix: bool | None = None,
        matrix_opacity: float | None = None,
        clip_to_bounds: bool | None = None,
        slice_axis: str | None = None,
        slice_position: float | None = None,
        slice_mode: str | None = None,
        opacity: float = 1.0,
        periodic_tile: bool = False,
        show_axes: bool = True,
        extrude_thickness: float | None = None,
    ) -> Any:
        """
        Populate an existing ``pyvista.Plotter`` with inclusion meshes, matrix block, and bounds.

        Used identically by off-screen screenshot rendering and Trame's
        interactive ``plotter_ui`` viewport. Supports both native 3D cells and
        2D cells extruded along ``+Z`` via ``extrude_thickness``, plus optional
        planar slicing (``'cutaway'`` or ``'section'``) along ``'x'``, ``'y'``, or ``'z'``.
        """
        pv = _require_pyvista()
        plotter.clear()
        plotter.set_background(_to_unit_rgb(self._background))
        fg_rgb = _to_unit_rgb(self._foreground)
        ghost_rgb = (0.35, 0.78, 0.95)
        use_matrix = self._show_matrix if show_matrix is None else bool(show_matrix)
        mat_alpha = (
            self._matrix_opacity if matrix_opacity is None else float(matrix_opacity)
        )
        do_clip = (
            self._clip_to_bounds if clip_to_bounds is None else bool(clip_to_bounds)
        )

        raw_axis = self._slice_axis if slice_axis is None else slice_axis
        slice_ax = str(raw_axis).strip().lower() if raw_axis is not None else None
        if slice_ax in ("", "off", "none"):
            slice_ax = None
        if slice_ax is not None and slice_ax not in ("x", "y", "z"):
            raise ValueError(
                f"slice_axis must be 'x', 'y', 'z', or None; got {raw_axis!r}."
            )
        s_pos = (
            self._slice_position if slice_position is None else float(slice_position)
        )
        s_frac = min(max(s_pos, 1e-3), 1.0 - 1e-3)
        s_mode = str(self._slice_mode if slice_mode is None else slice_mode).lower()
        if s_mode not in ("cutaway", "section"):
            raise ValueError(
                f"slice_mode must be 'cutaway' or 'section'; got {s_mode!r}."
            )

        b_dict = self._resolve_bounds_dict(bounds, extrude_thickness=extrude_thickness)

        shifts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        active_bounds: tuple[float, float, float, float, float, float] | None = None
        if b_dict is not None:
            lx = b_dict["x_max"] - b_dict["x_min"]
            ly = b_dict["y_max"] - b_dict["y_min"]
            lz = b_dict["z_max"] - b_dict["z_min"]
            if periodic_tile:
                if extrude_thickness is not None:
                    # 2D periodic cells tile in X and Y only when extruded along Z
                    shifts = list(product((0.0, lx), (0.0, ly), (0.0,)))
                    active_bounds = (
                        b_dict["x_min"],
                        b_dict["x_min"] + 2.0 * lx,
                        b_dict["y_min"],
                        b_dict["y_min"] + 2.0 * ly,
                        b_dict["z_min"],
                        b_dict["z_max"],
                    )
                else:
                    shifts = list(product((0.0, lx), (0.0, ly), (0.0, lz)))
                    active_bounds = (
                        b_dict["x_min"],
                        b_dict["x_min"] + 2.0 * lx,
                        b_dict["y_min"],
                        b_dict["y_min"] + 2.0 * ly,
                        b_dict["z_min"],
                        b_dict["z_min"] + 2.0 * lz,
                    )
            else:
                active_bounds = (
                    b_dict["x_min"],
                    b_dict["x_max"],
                    b_dict["y_min"],
                    b_dict["y_max"],
                    b_dict["z_min"],
                    b_dict["z_max"],
                )

        slice_axis_idx: int | None = None
        slice_coord: float | None = None
        z_eps = 1e-3
        if active_bounds is not None:
            min_span = min(
                active_bounds[1] - active_bounds[0],
                active_bounds[3] - active_bounds[2],
                active_bounds[5] - active_bounds[4],
            )
            z_eps = max(1e-5, 0.001 * min_span)
        if slice_ax is not None and active_bounds is not None:
            slice_axis_idx = {"x": 0, "y": 1, "z": 2}[slice_ax]
            ax_min = active_bounds[2 * slice_axis_idx]
            ax_max = active_bounds[2 * slice_axis_idx + 1]
            slice_coord = ax_min + s_frac * (ax_max - ax_min)

        primary_meshes: list[Any] = []
        ghost_meshes: list[Any] = []
        for shape in shapes:
            is_copy = bool(getattr(shape, "is_periodic_copy", False))
            base_mesh = self._shape_to_polydata(
                shape, extrude_thickness=extrude_thickness
            )
            for sx, sy, sz in shifts:
                if is_copy and (sx != 0.0 or sy != 0.0 or sz != 0.0):
                    continue
                m = base_mesh if (sx == 0.0 and sy == 0.0 and sz == 0.0) else base_mesh.translate(
                    (sx, sy, sz), inplace=False
                )
                if do_clip and active_bounds is not None:
                    m = self._clip_polydata_to_box(m, active_bounds)
                if slice_axis_idx is not None and slice_coord is not None and m.n_cells > 0:
                    m = self._slice_polydata_plane(
                        m, slice_axis_idx, slice_coord, mode=s_mode
                    )
                    if s_mode == "section" and m.n_cells > 0:
                        # Offset thin front/back caps slightly off the matrix slice plane
                        # to prevent WebGL depth-buffer Z-fighting from any viewing angle.
                        plus_shift = tuple(z_eps if i == slice_axis_idx else 0.0 for i in range(3))
                        minus_shift = tuple(-z_eps if i == slice_axis_idx else 0.0 for i in range(3))
                        front_cap = m.translate(plus_shift, inplace=False)
                        back_cap = m.translate(minus_shift, inplace=False).flip_faces(inplace=False)
                        m = pv.merge([front_cap, back_cap])
                if m.n_cells == 0:
                    continue
                if is_copy or (sx != 0.0 or sy != 0.0 or sz != 0.0):
                    ghost_meshes.append(m)
                else:
                    primary_meshes.append(m)

        smooth = extrude_thickness is None and not (slice_ax is not None and s_mode == "section")
        need_split_normals = smooth and (do_clip or slice_axis_idx is not None)
        if primary_meshes:
            combined_primary = (
                pv.merge(primary_meshes) if len(primary_meshes) > 1 else primary_meshes[0]
            )
            if need_split_normals:
                combined_primary = combined_primary.compute_normals(
                    cell_normals=False,
                    point_normals=True,
                    split_vertices=True,
                    feature_angle=35.0,
                    inplace=False,
                )
            plotter.add_mesh(
                combined_primary,
                color=fg_rgb,
                smooth_shading=smooth,
                opacity=float(opacity),
            )

        if ghost_meshes:
            combined_ghost = (
                pv.merge(ghost_meshes) if len(ghost_meshes) > 1 else ghost_meshes[0]
            )
            if need_split_normals:
                combined_ghost = combined_ghost.compute_normals(
                    cell_normals=False,
                    point_normals=True,
                    split_vertices=True,
                    feature_angle=35.0,
                    inplace=False,
                )
            plotter.add_mesh(
                combined_ghost,
                color=ghost_rgb if b_dict is not None else fg_rgb,
                smooth_shading=smooth,
                opacity=min(1.0, float(opacity) * 0.75),
            )

        if use_matrix and active_bounds is not None:
            mat_rgb = (
                _to_unit_rgb(self._matrix_color)
                if self._matrix_color is not None
                else (0.48, 0.58, 0.72)
            )
            if slice_axis_idx is not None and slice_coord is not None and s_mode == "section":
                c0, c1, c2, _ = self._plane_quad_corners(
                    active_bounds, slice_axis_idx, slice_coord
                )
                mat_mesh = pv.Rectangle([c0, c1, c2])
                plotter.add_mesh(
                    mat_mesh,
                    color=mat_rgb,
                    opacity=max(0.35, min(1.0, mat_alpha)),
                    smooth_shading=False,
                    show_edges=False,
                )
            else:
                # Inset matrix box slightly inside RVE walls and cut plane so clipped
                # inclusion caps stay strictly in front of matrix faces (no Z-fighting).
                b_list = list(active_bounds)
                for ax_i in range(3):
                    span_i = b_list[2 * ax_i + 1] - b_list[2 * ax_i]
                    inset = min(z_eps, 0.05 * span_i)
                    b_list[2 * ax_i] += inset
                    b_list[2 * ax_i + 1] -= inset
                if slice_axis_idx is not None and slice_coord is not None:
                    span_s = active_bounds[2 * slice_axis_idx + 1] - active_bounds[2 * slice_axis_idx]
                    cut_inset = min(z_eps, 0.05 * span_s)
                    b_list[2 * slice_axis_idx + 1] = max(
                        b_list[2 * slice_axis_idx] + cut_inset,
                        slice_coord - cut_inset,
                    )
                matrix_box = pv.Box(bounds=tuple(b_list))
                plotter.add_mesh(
                    matrix_box,
                    color=mat_rgb,
                    opacity=max(0.02, min(1.0, mat_alpha)),
                    smooth_shading=False,
                    show_edges=False,
                )

        if slice_axis_idx is not None and slice_coord is not None and active_bounds is not None:
            c0, c1, c2, c3 = self._plane_quad_corners(
                active_bounds, slice_axis_idx, slice_coord
            )
            slice_frame = pv.PolyData(
                np.array([c0, c1, c2, c3], dtype=float),
                lines=np.array([5, 0, 1, 2, 3, 0]),
            )
            plotter.add_mesh(slice_frame, color=(0.25, 0.90, 0.65), line_width=2.0)

        if show_domain_box and b_dict is not None:
            unit_box = pv.Box(
                bounds=(
                    b_dict["x_min"],
                    b_dict["x_max"],
                    b_dict["y_min"],
                    b_dict["y_max"],
                    b_dict["z_min"],
                    b_dict["z_max"],
                )
            )
            plotter.add_mesh(unit_box.outline(), color=(0.95, 0.65, 0.15), line_width=2.0)
            if periodic_tile and active_bounds is not None:
                tiled_box = pv.Box(bounds=active_bounds)
                plotter.add_mesh(
                    tiled_box.outline(),
                    color=(0.75, 0.75, 0.80),
                    line_width=1.2,
                )

        if show_axes:
            plotter.show_axes()

        plotter.reset_camera()
        return plotter

    def plot(
        self,
        shapes: Sequence[Any],
        *,
        bounds: Any = None,
        path: str | Path | None = None,
        extrude_thickness: float | None = None,
        show_matrix: bool | None = None,
        matrix_opacity: float | None = None,
        clip_to_bounds: bool | None = None,
        slice_axis: str | None = None,
        slice_position: float | None = None,
        slice_mode: str | None = None,
    ) -> np.ndarray:
        """
        Render 3D (or extruded 2D) inclusions off-screen via PyVista and return an RGB array.

        Parameters
        ----------
        shapes : Sequence of Shape3D or Shape2D
            Inclusion shapes to render.
        bounds : Bounds3DCuboid or Bounds2DRectangular or None, optional
            Domain bounding box rendered as matrix volume and wireframe outline.
        path : str or Path or None, optional
            Optional output path (``.png``, ``.jpg``, ``.jpeg``, or ``.pdf``).
        extrude_thickness : float or None, optional
            Optional extrusion thickness along ``+Z`` for 2D inclusions.
        show_matrix : bool or None, optional
            Override whether the translucent base matrix block is rendered.
        matrix_opacity : float or None, optional
            Override matrix opacity in ``(0, 1]``.
        clip_to_bounds : bool or None, optional
            Override whether inclusions protruding outside the domain box are trimmed.
        slice_axis : {'x', 'y', 'z'} or None, optional
            Optional axis normal for planar slicing.
        slice_position : float or None, optional
            Normalized slice position in ``[0, 1]``.
        slice_mode : {'cutaway', 'section'} or None, optional
            Planar slicing mode.

        Returns
        -------
        np.ndarray
            RGB ``uint8`` image array of shape ``(height, width, 3)``.
        """
        pv = _require_pyvista()
        pl = pv.Plotter(off_screen=True, window_size=self._size)
        try:
            self.populate_plotter(
                pl,
                shapes,
                bounds=bounds,
                extrude_thickness=extrude_thickness,
                show_matrix=show_matrix,
                matrix_opacity=matrix_opacity,
                clip_to_bounds=clip_to_bounds,
                slice_axis=slice_axis,
                slice_position=slice_position,
                slice_mode=slice_mode,
            )
            img = np.asarray(pl.screenshot(return_img=True), dtype=np.uint8)
            if img.ndim == 3 and img.shape[2] == 4:
                img = img[..., :3].copy()
        finally:
            pl.close()

        if path is not None:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.suffix.lower() == ".pdf":
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure

                fig = Figure(
                    figsize=(self._size[0] / self._dpi, self._size[1] / self._dpi),
                    dpi=self._dpi,
                )
                FigureCanvasAgg(fig)
                ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
                ax.imshow(img)
                ax.axis("off")
                fig.savefig(out_path, format="pdf", dpi=self._dpi)
            else:
                import matplotlib.image as mpimg

                mpimg.imsave(out_path, img)
        return img

    def save_mesh(
        self,
        cell: Any,
        f_path: str | Path,
        *,
        extrude_thickness: float | None = None,
        clip_to_bounds: bool | None = None,
    ) -> Path:
        """
        Export a 3D or extruded 2D cell's inclusions as a mesh file (``.vtk``, ``.vtu``, ``.stl``).
        """
        pv = _require_pyvista()
        if cell.dimension == 2 and extrude_thickness is None:
            raise ValueError(
                "Mesh export for a 2D cell requires a positive extrude_thickness."
            )
        do_clip = (
            self._clip_to_bounds if clip_to_bounds is None else bool(clip_to_bounds)
        )
        b_dict = self._resolve_bounds_dict(
            cell.domain.domain, extrude_thickness=extrude_thickness
        )
        bounds_6 = (
            (
                b_dict["x_min"],
                b_dict["x_max"],
                b_dict["y_min"],
                b_dict["y_max"],
                b_dict["z_min"],
                b_dict["z_max"],
            )
            if b_dict is not None
            else None
        )

        out = Path(f_path)
        ext = out.suffix.lower()
        meshes: list[Any] = []
        for s in cell.shapes:
            m = self._shape_to_polydata(s, extrude_thickness=extrude_thickness)
            if do_clip and bounds_6 is not None:
                m = self._clip_polydata_to_box(m, bounds_6)
            if m.n_cells > 0:
                meshes.append(m)
        merged = pv.merge(meshes) if meshes else pv.PolyData()
        if ext in (".stl", ".vtk"):
            merged.save(str(out))
        else:
            # .vtu (UnstructuredGrid XML)
            ug = merged.cast_to_unstructured_grid()
            ug.save(str(out))
        return out
