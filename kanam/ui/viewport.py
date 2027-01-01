"""
Reusable Viewport Panel Components for the Kanam Trame UI.
===============================================================

Provides both the 2D Matplotlib/rasterized viewport panel and the interactive
3D PyVista (``trame-pyvista``) viewport panel shared across Generate Studio and
Cell Inspector.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from trame.widgets import html
from trame.widgets import vuetify3 as v3


def build_2d_viewport(
    *,
    image_state_key: str,
    mode_state_key: str | None = None,
    has_initial_key: str | None = None,
    tile_state_key: str = "view_periodic_tile",
    circles_state_key: str = "view_contact_circles",
    show_extrude_btn: bool = True,
    fullscreen_state_key: str = "view_fullscreen_2d",
    empty_message: str = "Load a configuration and click 'Preview Initial' or 'Run Optimise' to render a unit cell.",
    on_render_refresh: Callable[[], None] | None = None,
) -> None:
    """
    Build the 2D unit-cell visualization viewport inside the current Vuetify context.

    Parameters
    ----------
    image_state_key : str
        Trame state key holding the base64 PNG ``data:image/png;base64,...`` URL.
    mode_state_key : str or None, optional
        Optional Trame state key controlling view mode
        (``'final'``, ``'initial'``, or ``'side_by_side'``).
    has_initial_key : str or None, optional
        Optional state key indicating whether an initial cell snapshot exists.
    tile_state_key : str, optional
        State key toggling 2x2 periodic seam tiling (default: ``'view_periodic_tile'``).
    circles_state_key : str, optional
        State key toggling contact-circle overlay rendering
        (default: ``'view_contact_circles'``).
    show_extrude_btn : bool, optional
        Whether to show a quick ``3D Extrude`` shortcut button (default: True).
    empty_message : str, optional
        Placeholder message displayed before any cell has been rendered.
    on_render_refresh : callable, optional
        Optional refresh button callback.
    """
    with v3.VCard(
        variant="outlined",
        classes=(
            f"['mb-3', 'sf-viewport-card', {fullscreen_state_key} ? 'sf-viewport-maximized' : '']",
        ),
    ):
        # Image canvas / placeholder at top
        with v3.VCardText(
            classes="d-flex align-center justify-center pa-4 sf-viewport-canvas",
            style=(
                f"{fullscreen_state_key} "
                "? 'flex: 1 1 auto; height: calc(100vh - 68px); min-height: 0; background-color: #f8fafc;' "
                ": 'min-height: 460px; background-color: #f8fafc;'",
            ),
        ):
            html.Img(
                v_if=image_state_key,
                src=(image_state_key,),
                classes="sf-viewport-img",
                style=(
                    f"{fullscreen_state_key} "
                    "? 'max-width: 100%; max-height: calc(100vh - 96px); object-fit: contain; border-radius: 6px; box-shadow: 0 2px 10px rgba(0,0,0,0.08);' "
                    ": 'max-width: 100%; max-height: 540px; object-fit: contain; border-radius: 6px; box-shadow: 0 2px 10px rgba(0,0,0,0.08);'",
                ),
            )
            with v3.VSheet(
                v_else=True,
                color="transparent",
                classes="text-center pa-8 text-medium-emphasis",
            ):
                v3.VIcon("mdi-cube-outline", size="48", classes="mb-3")
                html.Div(empty_message, classes="text-body-2")

        v3.VDivider()

        # All 2D viewport controls at the bottom
        with v3.VCardText(classes="py-2 px-3"):
            with v3.VRow(align="center", dense=True):
                if mode_state_key is not None:
                    with v3.VCol(cols="auto"):
                        with v3.VBtnToggle(
                            v_model=(mode_state_key, "final"),
                            mandatory=True,
                            density="compact",
                            color="primary",
                            variant="outlined",
                        ):
                            v3.VBtn("Final", value="final", size="small")
                            v3.VBtn(
                                "Initial",
                                value="initial",
                                size="small",
                                disabled=(
                                    f"!{has_initial_key}" if has_initial_key else False,
                                ),
                            )
                            v3.VBtn(
                                "Side-by-Side",
                                value="side_by_side",
                                size="small",
                                disabled=(
                                    f"!{has_initial_key}" if has_initial_key else False,
                                ),
                            )

                with v3.VCol(cols="auto", classes="d-flex flex-wrap align-center ga-4 ml-2"):
                    v3.VSwitch(
                        v_model=(tile_state_key, False),
                        label="2x2 Periodic Tile",
                        density="compact",
                        color="primary",
                        hide_details=True,
                    )
                    v3.VSwitch(
                        v_model=(circles_state_key, False),
                        label="Contact Circles",
                        density="compact",
                        color="secondary",
                        hide_details=True,
                    )

                v3.VSpacer()
                if show_extrude_btn:
                    with v3.VCol(cols="auto"):
                        v3.VBtn(
                            "Extrude 3D",
                            size="small",
                            variant="tonal",
                            color="primary",
                            prepend_icon="mdi-cube-scan",
                            disabled=(f"!{image_state_key}",),
                            click="dimension_mode = '3D'",
                            title="Extrude this 2D cell along Z in 3D PyVista view",
                        )
                if on_render_refresh is not None:
                    with v3.VCol(cols="auto"):
                        v3.VBtn(
                            icon="mdi-refresh",
                            size="small",
                            variant="text",
                            click=on_render_refresh,
                            title="Re-render viewport",
                        )
                with v3.VCol(cols="auto"):
                    v3.VBtn(
                        icon=(
                            f"{fullscreen_state_key} ? 'mdi-fullscreen-exit' : 'mdi-fullscreen'",
                        ),
                        size="small",
                        variant="text",
                        click=f"{fullscreen_state_key} = !{fullscreen_state_key}",
                        title="Toggle Fullscreen",
                    )


def build_3d_viewport(
    *,
    plotter: Any | None,
    mode_state_key: str | None = None,
    has_initial_key: str | None = None,
    tile_state_key: str = "view_periodic_tile_3d",
    box_state_key: str = "view_domain_box_3d",
    matrix_state_key: str = "view_matrix_3d",
    matrix_opacity_state_key: str = "view_matrix_opacity_3d",
    clip_state_key: str = "view_clip_3d",
    slice_axis_state_key: str = "view_slice_axis_3d",
    slice_pos_state_key: str = "view_slice_pos_3d",
    slice_mode_state_key: str = "view_slice_mode_3d",
    bg_state_key: str = "view_bg_3d",
    opacity_state_key: str = "view_opacity_3d",
    has_scene_key: str = "has_3d_scene",
    extrude_thickness_key: str | None = None,
    is_extruded_key: str | None = None,
    fullscreen_state_key: str = "view_fullscreen_3d",
    on_render_refresh: Callable[[], None] | None = None,
) -> dict[str, Callable[..., Any]] | None:
    """
    Build the interactive 3D PyVista viewport inside the current Vuetify context.

    Falls back cleanly to an informational placeholder if ``pyvista`` or
    ``trame-pyvista`` is not installed.

    Parameters
    ----------
    plotter : pyvista.Plotter or None
        Off-screen PyVista plotter instance bound to the Trame scene.
    mode_state_key : str or None, optional
        Optional state key switching between ``'final'`` and ``'initial'`` 3D cells.
    has_initial_key : str or None, optional
        Optional state key indicating whether an initial 3D cell exists.
    tile_state_key : str, optional
        State key toggling 2x2x2 (3D) or 2x2 (extruded 2D) periodic tiling.
    box_state_key : str, optional
        State key toggling the bounding cuboid wireframe.
    matrix_state_key : str, optional
        State key toggling the translucent base matrix region inside the bounding box.
    matrix_opacity_state_key : str, optional
        State key controlling matrix opacity in ``[0.05, 1.0]`` (default: 1.0).
    clip_state_key : str, optional
        State key toggling trimming of inclusions protruding outside the bounding box.
    slice_axis_state_key : str, optional
        State key selecting planar slice axis (``'off'``, ``'x'``, ``'y'``, ``'z'``).
    slice_pos_state_key : str, optional
        State key controlling normalized slice plane position in ``[0, 1]``.
    slice_mode_state_key : str, optional
        State key toggling ``'cutaway'`` vs. ``'section'`` slice mode.
    bg_state_key : str, optional
        State key selecting the 3D viewport background color.
    opacity_state_key : str, optional
        State key controlling inclusion opacity.
    has_scene_key : str, optional
        State key indicating whether a 3D scene has been populated.
    extrude_thickness_key : str or None, optional
        Optional state key specifying extrusion thickness along ``+Z`` when
        viewing a 2D cell in 3D mode.
    is_extruded_key : str or None, optional
        Optional boolean state key indicating the active 3D scene is an
        extruded 2D cell.
    on_render_refresh : callable, optional
        Optional refresh callback.

    Returns
    -------
    dict or None
        Dictionary containing ``'update'`` and ``'reset_camera'`` callbacks
        if ``trame_pyvista`` is available, otherwise None.
    """
    try:
        from trame_pyvista.ui import plotter_ui
    except ModuleNotFoundError:
        build_3d_viewport_placeholder()
        return None

    if plotter is None:
        build_3d_viewport_placeholder()
        return None

    with v3.VCard(
        variant="outlined",
        classes=(
            f"['mb-3', 'sf-viewport-card', {fullscreen_state_key} ? 'sf-viewport-maximized' : '']",
        ),
    ):
        # Interactive 3D PyVista canvas at top
        with v3.VCardText(
            classes="pa-0 sf-viewport-canvas",
            style=(
                f"{fullscreen_state_key} "
                "? 'flex: 1 1 auto; height: calc(100vh - 155px); position: relative;' "
                ": 'height: 500px; position: relative;'",
            ),
        ):
            view = plotter_ui(
                plotter,
                mode="trame",
                default_server_rendering=False,
                add_menu=True,
                collapse_menu=True,
            )
            def _sync_widgets_and_update(*args: Any, **kwargs: Any) -> Any:
                active_widgets = [
                    ren.axes_widget
                    for ren in plotter.renderers
                    if getattr(ren, "axes_widget", None) is not None
                ]
                view._widgets = active_widgets
                kwargs.setdefault("widgets", active_widgets)
                return view.update(*args, **kwargs)

            view_hooks: dict[str, Any] = {
                "update": _sync_widgets_and_update,
                "reset_camera": view.reset_camera,
                "get_widgets": view.get_widgets,
            }

        v3.VDivider()

        # All 3D controls docked cleanly at the bottom
        with v3.VCardText(classes="py-2 px-3"):
            # Row 1: Mode, Geometry Toggles & Quick Actions
            with v3.VRow(align="center", dense=True):
                if mode_state_key is not None:
                    with v3.VCol(cols="auto"):
                        with v3.VBtnToggle(
                            v_model=(mode_state_key, "final"),
                            mandatory=True,
                            density="compact",
                            color="primary",
                            variant="outlined",
                        ):
                            v3.VBtn("Final", value="final", size="small")
                            v3.VBtn(
                                "Initial",
                                value="initial",
                                size="small",
                                disabled=(
                                    f"!{has_initial_key}" if has_initial_key else False,
                                ),
                            )

                with v3.VCol(cols="auto", classes="d-flex flex-wrap align-center ga-3 ml-2"):
                    v3.VSwitch(
                        v_model=(tile_state_key, False),
                        label="Periodic Tile",
                        density="compact",
                        color="primary",
                        hide_details=True,
                    )
                    v3.VSwitch(
                        v_model=(box_state_key, True),
                        label="Domain Box",
                        density="compact",
                        color="secondary",
                        hide_details=True,
                    )
                    v3.VSwitch(
                        v_model=(matrix_state_key, True),
                        label="Matrix",
                        density="compact",
                        color="info",
                        hide_details=True,
                    )
                    v3.VSwitch(
                        v_model=(clip_state_key, True),
                        label="Trim to Box",
                        density="compact",
                        color="primary",
                        hide_details=True,
                    )

                v3.VSpacer()
                with v3.VCol(cols="auto", classes="d-flex align-center ga-1"):
                    v3.VBtn(
                        "Reset Camera",
                        v_if=has_scene_key,
                        size="small",
                        variant="text",
                        prepend_icon="mdi-camera-retake-outline",
                        click=view.reset_camera,
                    )
                    if is_extruded_key is not None:
                        v3.VBtn(
                            "2D View",
                            v_if=is_extruded_key,
                            size="small",
                            variant="tonal",
                            prepend_icon="mdi-vector-square",
                            click="dimension_mode = '2D'",
                        )
                    if on_render_refresh is not None:
                        v3.VBtn(
                            icon="mdi-refresh",
                            size="small",
                            variant="text",
                            click=on_render_refresh,
                            title="Re-render 3D scene",
                        )
                    v3.VBtn(
                        icon=(
                            f"{fullscreen_state_key} ? 'mdi-fullscreen-exit' : 'mdi-fullscreen'",
                        ),
                        size="small",
                        variant="text",
                        click=f"{fullscreen_state_key} = !{fullscreen_state_key}",
                        title="Toggle Fullscreen",
                    )

            # Row 2: Opacity, Background & Optional 2D Extrusion Thickness
            with v3.VRow(align="center", dense=True, classes="mt-2 pt-2 border-t"):
                with v3.VCol(cols="12", sm="4"):
                    v3.VSlider(
                        v_model=(opacity_state_key, 1.0),
                        min=0.15,
                        max=1.0,
                        step=0.05,
                        label="Inclusions Opacity",
                        density="compact",
                        hide_details=True,
                    )
                with v3.VCol(cols="12", sm="4"):
                    v3.VSlider(
                        v_model=(matrix_opacity_state_key, 1.0),
                        min=0.05,
                        max=1.0,
                        step=0.05,
                        label="Matrix Opacity",
                        disabled=(f"!{matrix_state_key}",),
                        density="compact",
                        hide_details=True,
                    )
                with v3.VCol(cols="auto", classes="ml-1"):
                    v3.VSelect(
                        v_model=(bg_state_key, "#ffffff"),
                        items=(
                            [
                                {"title": "Charcoal", "value": "#141820"},
                                {"title": "Black", "value": "#000000"},
                                {"title": "Slate", "value": "#334155"},
                                {"title": "Light Gray", "value": "#e2e8f0"},
                                {"title": "White", "value": "#ffffff"},
                            ],
                        ),
                        item_title="title",
                        item_value="value",
                        label="Background",
                        variant="outlined",
                        density="compact",
                        hide_details=True,
                        style="width: 140px;",
                    )
                if extrude_thickness_key is not None and is_extruded_key is not None:
                    with v3.VCol(
                        v_if=is_extruded_key,
                        cols="auto",
                        classes="ml-1",
                    ):
                        v3.VTextField(
                            v_model=(extrude_thickness_key, 1.0),
                            label="Thickness (Z)",
                            type="number",
                            min=0.05,
                            step=0.25,
                            variant="outlined",
                            density="compact",
                            hide_details=True,
                            style="width: 135px;",
                        )

            # Row 3: Planar Slicing Controls
            with v3.VRow(align="center", dense=True, classes="mt-2 pt-2 border-t"):
                with v3.VCol(cols="auto", classes="d-flex align-center ga-2"):
                    html.Span(
                        "Slice Plane:",
                        classes="text-caption font-weight-bold text-medium-emphasis",
                    )
                    with v3.VBtnToggle(
                        v_model=(slice_axis_state_key, "off"),
                        mandatory=True,
                        density="compact",
                        color="primary",
                        variant="outlined",
                    ):
                        v3.VBtn("Off", value="off", size="x-small")
                        v3.VBtn("X", value="x", size="x-small")
                        v3.VBtn("Y", value="y", size="x-small")
                        v3.VBtn("Z", value="z", size="x-small")

                with v3.VCol(
                    v_if=f"{slice_axis_state_key} !== 'off'",
                    cols="auto",
                    classes="ml-2",
                ):
                    with v3.VBtnToggle(
                        v_model=(slice_mode_state_key, "cutaway"),
                        mandatory=True,
                        density="compact",
                        color="secondary",
                        variant="outlined",
                    ):
                        v3.VBtn("Cutaway", value="cutaway", size="x-small")
                        v3.VBtn("Section", value="section", size="x-small")

                with v3.VCol(
                    v_if=f"{slice_axis_state_key} !== 'off'",
                    cols="12",
                    sm="5",
                    classes="ml-2",
                ):
                    v3.VSlider(
                        v_model=(slice_pos_state_key, 0.5),
                        min=0.05,
                        max=0.95,
                        step=0.02,
                        label="Plane Position",
                        thumb_label=True,
                        density="compact",
                        hide_details=True,
                    )

    return view_hooks


def build_3d_viewport_placeholder() -> None:
    """
    Placeholder card shown when 3D PyVista dependencies are not installed.
    """
    with v3.VAlert(
        type="info",
        variant="tonal",
        title="3D PyVista Workbench",
        classes="my-2",
    ):
        html.Div(
            "Install optional PyVista dependencies (`pip install \"kanam[viz3d]\" "
            "trame-pyvista`) to enable interactive 3D RVE rendering.",
            classes="text-body-2",
        )
