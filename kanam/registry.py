"""
Dynamic shape registry and custom shape loader.
===============================================

Provides the central registry :class:`ShapeRegistry` and convenience decorator
:func:`register_shape` allowing users to define, register, and import custom 2D
geometric inclusion types extending :class:`gbox.Shape2D`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gbox as gb

from .shapes_3d import SHAPES_3D_MAPPING, Shape3D


class ShapeRegistry:
    """
    Central registry for 2D and 3D inclusion shape types supported by Kanam.

    Starts pre-populated with built-in 2D ``gbox`` shapes (``'circle'``,
    ``'ellipse'``) and built-in 3D shapes (``'sphere'``). Users can register
    custom subclasses of :class:`gbox.Shape2D` or :class:`~kanam.shapes_3d.Shape3D`
    via code, decorator, or external Python files.

    Attributes
    ----------
    _shapes_2d : dict[str, type[gb.Shape2D]]
        Internal mapping of normalized 2D shape names to class objects.
    _shapes_3d : dict[str, type[Shape3D]]
        Internal mapping of normalized 3D shape names to class objects.
    _initialized : bool
        Flag indicating whether defaults have been loaded.
    """

    _shapes_2d: dict[str, type[gb.Shape2D]] = {}
    _shapes_3d: dict[str, type[Shape3D]] = {}
    _initialized: bool = False

    @classmethod
    def _ensure_initialized(cls) -> None:
        """Ensure built-in shape classes are populated in the registry."""
        if not cls._initialized:
            cls.reset()

    @classmethod
    def reset(cls) -> None:
        """
        Reset the registry back to default built-in 2D and 3D shapes.

        Clears any dynamically added custom shapes and restores standard
        built-in mappings (``'circle'``, ``'ellipse'``, ``'sphere'``).
        """
        cls._shapes_2d = dict(gb.shapes.SHAPES_2D_MAPPING)
        cls._shapes_3d = dict(SHAPES_3D_MAPPING)
        cls._initialized = True

    @classmethod
    def register(
        cls,
        name: str | type[gb.Shape2D] | type[Shape3D] | None = None,
        shape_cls: type[gb.Shape2D] | type[Shape3D] | None = None,
    ) -> Callable[[Any], Any] | type[gb.Shape2D] | type[Shape3D]:
        """
        Register a :class:`gbox.Shape2D` or :class:`~kanam.shapes_3d.Shape3D` subclass.

        Can be called as a direct function:
        ``ShapeRegistry.register('my_shape', MyShape)``
        or as a decorator:
        ``@ShapeRegistry.register('my_shape')`` or ``@ShapeRegistry.register``.

        Parameters
        ----------
        name : str or type or None, optional
            Identifier string for the shape (case-insensitive). If omitted when
            used as a decorator, defaults to the lowercase class name.
        shape_cls : type, optional
            The ``Shape2D`` or ``Shape3D`` subclass to register.

        Returns
        -------
        Callable or type
            The registered class or a decorator function returning the class.

        Raises
        ------
        TypeError
            If ``shape_cls`` is neither a subclass of :class:`gbox.Shape2D` nor
            :class:`~kanam.shapes_3d.Shape3D`.
        ValueError
            If the shape class does not implement a callable ``from_params`` method
            or if the name is an empty string.
        """
        cls._ensure_initialized()

        def _do_register(name_str: str, s_cls: Any) -> Any:
            is_2d = isinstance(s_cls, type) and issubclass(s_cls, gb.Shape2D)
            is_3d = isinstance(s_cls, type) and issubclass(s_cls, Shape3D)
            if not (is_2d or is_3d):
                raise TypeError(
                    f"Class '{s_cls}' must be a subclass of gbox.Shape2D or Shape3D"
                )
            base_fp = gb.Shape2D.from_params if is_2d else Shape3D.from_params
            if (
                not hasattr(s_cls, "from_params")
                or s_cls.from_params is base_fp
                or not callable(s_cls.from_params)
            ):
                raise ValueError(
                    f"Shape class '{s_cls.__name__}' must implement a callable 'from_params' method"
                )
            key = name_str.strip().lower()
            if not key:
                raise ValueError("Shape name cannot be empty")
            if is_2d:
                cls._shapes_2d[key] = s_cls
            else:
                cls._shapes_3d[key] = s_cls
            return s_cls

        if shape_cls is not None:
            actual_name = str(name) if name is not None else shape_cls.__name__.lower()
            return _do_register(actual_name, shape_cls)

        def decorator(s_cls: Any) -> Any:
            actual_name = str(name) if name is not None else s_cls.__name__.lower()
            return _do_register(actual_name, s_cls)

        if isinstance(name, type) and issubclass(name, (gb.Shape2D, Shape3D)):
            s_cls = name
            return _do_register(s_cls.__name__.lower(), s_cls)

        return decorator

    @classmethod
    def get(cls, name: str, *, dim: int | None = None) -> type[Any]:
        """
        Retrieve a registered shape class by name (case-insensitive).

        Parameters
        ----------
        name : str
            Shape identifier.
        dim : {2, 3} or None, optional
            Optional spatial dimension filter. If None, checks 2D then 3D.

        Returns
        -------
        type
            Registered shape class.

        Raises
        ------
        KeyError
            If ``name`` is not registered (for the requested dimension).
        """
        cls._ensure_initialized()
        key = name.strip().lower()
        if dim == 2:
            if key in cls._shapes_2d:
                return cls._shapes_2d[key]
            raise KeyError(
                f"Unknown 2D shape '{name}'. Available 2D shapes: {cls.available_shapes(dim=2)}"
            )
        if dim == 3:
            if key in cls._shapes_3d:
                return cls._shapes_3d[key]
            raise KeyError(
                f"Unknown 3D shape '{name}'. Available 3D shapes: {cls.available_shapes(dim=3)}"
            )
        if key in cls._shapes_2d:
            return cls._shapes_2d[key]
        if key in cls._shapes_3d:
            return cls._shapes_3d[key]
        raise KeyError(
            f"Unknown shape '{name}'. Available shapes: {cls.available_shapes()}"
        )

    @classmethod
    def has(cls, name: str, *, dim: int | None = None) -> bool:
        """
        Check whether a shape name is registered (case-insensitive).

        Parameters
        ----------
        name : str
            Shape identifier to check.
        dim : {2, 3} or None, optional
            Optional spatial dimension filter.

        Returns
        -------
        bool
            True if registered, False otherwise.
        """
        cls._ensure_initialized()
        key = name.strip().lower()
        if dim == 2:
            return key in cls._shapes_2d
        if dim == 3:
            return key in cls._shapes_3d
        return key in cls._shapes_2d or key in cls._shapes_3d

    @classmethod
    def available_shapes(cls, *, dim: int | None = None) -> list[str]:
        """
        Return a sorted list of all currently available shape names.

        Parameters
        ----------
        dim : {2, 3} or None, optional
            Optional dimension filter (default: None returns both 2D and 3D shapes).

        Returns
        -------
        list of str
            Sorted list of registered shape identifiers.
        """
        cls._ensure_initialized()
        if dim == 2:
            return sorted(cls._shapes_2d.keys())
        if dim == 3:
            return sorted(cls._shapes_3d.keys())
        return sorted(set(cls._shapes_2d.keys()) | set(cls._shapes_3d.keys()))

    @classmethod
    def load_file(cls, path: str | Path) -> list[str]:
        """
        Dynamically import and register custom shape classes from a Python file.

        Executes the file in an isolated namespace and auto-registers any
        :class:`gbox.Shape2D` subclasses defined within it.

        Parameters
        ----------
        path : str or Path
            Path to the Python file containing custom shape definitions.

        Returns
        -------
        list of str
            List of registered shape identifiers loaded from the file.

        Raises
        ------
        FileNotFoundError
            If the file does not exist on disk.
        ImportError
            If module specification cannot be created or loaded.
        """
        cls._ensure_initialized()
        file_path = Path(path).resolve()
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Custom shape file not found: {file_path}"
            )

        path_digest = hashlib.sha256(str(file_path).encode("utf-8")).hexdigest()[:16]
        module_name = f"kanam_custom_{file_path.stem}_{path_digest}"
        existing_mod = sys.modules.get(module_name)
        if existing_mod is not None:
            mod = existing_mod
        else:
            spec = importlib.util.spec_from_file_location(
                module_name, str(file_path)
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load module spec from '{file_path}'")

            mod = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = mod
            spec.loader.exec_module(mod)

        # Inspect classes defined in this module
        registered_names: list[str] = []
        for attr_name in dir(mod):
            obj = getattr(mod, attr_name)
            if (
                isinstance(obj, type)
                and issubclass(obj, (gb.Shape2D, Shape3D))
                and obj not in (gb.Shape2D, Shape3D)
                and getattr(obj, "__module__", None) == module_name
            ):
                shape_name = obj.__name__.lower()
                target_map = (
                    cls._shapes_2d if issubclass(obj, gb.Shape2D) else cls._shapes_3d
                )
                if not any(v is obj for v in target_map.values()):
                    cls.register(shape_name, obj)
                for k, v in target_map.items():
                    if v is obj and k not in registered_names:
                        registered_names.append(k)

        return registered_names


def register_shape(
    name: str | type[gb.Shape2D] | None = None,
    shape_cls: type[gb.Shape2D] | None = None,
) -> Callable[[type[gb.Shape2D]], type[gb.Shape2D]] | type[gb.Shape2D]:
    """
    Decorator or helper function to register a custom shape in :class:`ShapeRegistry`.

    Parameters
    ----------
    name : str or type[gb.Shape2D] or None, optional
        Shape name/identifier. If omitted, uses lowercase class name.
    shape_cls : type[gb.Shape2D], optional
        The shape class being registered.

    Returns
    -------
    Callable or type[gb.Shape2D]
        The registered class or decorator.

    Examples
    --------
    >>> from kanam import register_shape
    >>> import gbox as gb
    >>> @register_shape("star")
    ... class Star(gb.Shape2D):
    ...     @classmethod
    ...     def from_params(cls, **params):
    ...         return cls()
    """
    return ShapeRegistry.register(name, shape_cls)
