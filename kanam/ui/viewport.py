"""
Reusable Viewport Panel Components for the Kanam Trame UI.
===============================================================

Provides minimalist 2D Matplotlib/rasterized and interactive 3D PyVista
(``trame-pyvista``) viewport panels with compact top-docked dropdown
controls and dynamically expanding canvas areas.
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
    empty_message: str = "Load a configuration and click 'Preview Initial' or 'Generate' to render a unit cell.",
    on_render_refresh: Callable[[], None] | None = None,
) -> None:
    """
    Build the 2D unit-cell visualization viewport inside the current Vuetify context.
    """
    with v3.VCard(
        variant="outlined",
        classes=(
            f"['mb-0', 'kanam-surface', 'sf-viewport-card', {fullscreen_state_key} ? 'sf-viewport-maximized' : '']",
        ),
        style="display: flex; flex-direction: column; flex: 1 1 auto; min-height: 0;",
    ):
        # Single clean top control bar
        with v3.VCardText(classes="py-2 px-3", style="flex: 0 0 auto;"):
            with v3.VRow(align="center", dense=True):
                if mode_state_key is not None:
                    with v3.VCol(
                        v_if=has_initial_key if has_initial_key else True,
                        cols="auto",
                    ):
                        with v3.VBtnToggle(
                            v_model=(mode_state_key, "final"),
                            mandatory=True,
                            density="compact",
                            color="primary",
                            variant="outlined",
                        ):
                            v3.VBtn("Final", value="final", size="x-small")
                            v3.VBtn(
                                "Initial",
                                value="initial",
                                size="x-small",
                                disabled=(
                                    f"!{has_initial_key}" if has_initial_key else False,
                                ),
                            )
                            v3.VBtn(
                                "Side-by-Side",
                                value="side_by_side",
                                size="x-small",
                                disabled=(
                                    f"!{has_initial_key}" if has_initial_key else False,
                                ),
                            )

                with v3.VCol(cols="auto", classes="ml-1"):
                    with v3.VMenu(
                        location="bottom start",
                        close_on_content_click=False,
                    ):
                        with v3.Template(v_slot_activator="{ props }"):
                            v3.VBtn(
                                "Display",
                                size="small",
                                variant="text",
                                prepend_icon="mdi-tune-variant",
                                append_icon="mdi-chevron-down",
                                v_bind="props",
                            )
                        with v3.VCard(min_width="220", classes="pa-3"):
                            v3.VSwitch(
                                v_model=(tile_state_key, False),
                                label="2x2 Periodic Tile",
                                density="compact",
                                color="primary",
                                hide_details=True,
                                classes="mb-1",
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
                            variant="text",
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

        v3.VDivider()

        # Image canvas / placeholder expanding dynamically to bottom
        with v3.VCardText(
            classes="d-flex align-center justify-center pa-4 sf-viewport-canvas",
            style=(
                f"{fullscreen_state_key} "
                "? 'flex: 1 1 auto; min-height: 0;' "
                ": 'flex: 1 1 auto; min-height: 460px;'",
            ),
        ):
            html.Img(
                v_if=image_state_key,
                src=(image_state_key,),
                classes="sf-viewport-img",
                style=(
                    f"{fullscreen_state_key} "
                    "? 'max-width: 100%; max-height: calc(100vh - 96px); object-fit: contain; border-radius: 6px;' "
                    ": 'max-width: 100%; max-height: calc(100vh - 220px); object-fit: contain; border-radius: 6px;'",
                ),
            )
            with v3.VSheet(
                v_else=True,
                color="transparent",
                classes="text-center pa-8 text-medium-emphasis",
            ):
                v3.VIcon("mdi-cube-outline", size="36", color="grey-lighten-1", classes="mb-2")
                html.Div(
                    empty_message,
                    classes="text-body-2",
                    style="max-width: 340px; margin: 0 auto;",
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
            f"['mb-0', 'kanam-surface', 'sf-viewport-card', {fullscreen_state_key} ? 'sf-viewport-maximized' : '']",
        ),
        style="display: flex; flex-direction: column; flex: 1 1 auto; min-height: 0;",
    ):
        # Single clean top control bar with Display & Slice dropdown menus
        with v3.VCardText(classes="py-2 px-3", style="flex: 0 0 auto;"):
            with v3.VRow(align="center", dense=True):
                if mode_state_key is not None:
                    with v3.VCol(
                        v_if=has_initial_key if has_initial_key else True,
                        cols="auto",
                    ):
                        with v3.VBtnToggle(
                            v_model=(mode_state_key, "final"),
                            mandatory=True,
                            density="compact",
                            color="primary",
                            variant="outlined",
                        ):
                            v3.VBtn("Final", value="final", size="x-small")
                            v3.VBtn(
                                "Initial",
                                value="initial",
                                size="x-small",
                                disabled=(
                                    f"!{has_initial_key}" if has_initial_key else False,
                                ),
                            )

                # Display dropdown (toggles, opacities, background, 2D extrusion thickness)
                with v3.VCol(cols="auto", classes="ml-1"):
                    with v3.VMenu(
                        location="bottom start",
                        close_on_content_click=False,
                    ):
                        with v3.Template(v_slot_activator="{ props }"):
                            v3.VBtn(
                                "Display",
                                size="small",
                                variant="text",
                                prepend_icon="mdi-tune-variant",
                                append_icon="mdi-chevron-down",
                                v_bind="props",
                            )
                        with v3.VCard(min_width="290", classes="pa-3"):
                            v3.VSwitch(
                                v_model=(tile_state_key, False),
                                label="Periodic Tile",
                                density="compact",
                                color="primary",
                                hide_details=True,
                                classes="mb-1",
                            )
                            v3.VSwitch(
                                v_model=(box_state_key, True),
                                label="Domain Box",
                                density="compact",
                                color="secondary",
                                hide_details=True,
                                classes="mb-1",
                            )
                            v3.VSwitch(
                                v_model=(matrix_state_key, True),
                                label="Matrix",
                                density="compact",
                                color="info",
                                hide_details=True,
                                classes="mb-1",
                            )
                            v3.VSwitch(
                                v_model=(clip_state_key, True),
                                label="Trim to Box",
                                density="compact",
                                color="primary",
                                hide_details=True,
                                classes="mb-2",
                            )
                            v3.VDivider(classes="mb-2")
                            v3.VSlider(
                                v_model=(opacity_state_key, 1.0),
                                min=0.15,
                                max=1.0,
                                step=0.05,
                                label="Inclusions Opacity",
                                density="compact",
                                hide_details=True,
                                classes="mb-2",
                            )
                            v3.VSlider(
                                v_model=(matrix_opacity_state_key, 1.0),
                                min=0.05,
                                max=1.0,
                                step=0.05,
                                label="Matrix Opacity",
                                disabled=(f"!{matrix_state_key}",),
                                density="compact",
                                hide_details=True,
                                classes="mb-3",
                            )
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
                            )
                            if extrude_thickness_key is not None and is_extruded_key is not None:
                                v3.VTextField(
                                    v_if=is_extruded_key,
                                    v_model=(extrude_thickness_key, 1.0),
                                    label="Thickness (Z)",
                                    type="number",
                                    min=0.05,
                                    step=0.25,
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                    classes="mt-2",
                                )

                # Slice dropdown
                with v3.VCol(cols="auto"):
                    with v3.VMenu(
                        location="bottom start",
                        close_on_content_click=False,
                    ):
                        with v3.Template(v_slot_activator="{ props }"):
                            v3.VBtn(
                                "Slice",
                                size="small",
                                variant="text",
                                color=(
                                    f"{slice_axis_state_key} !== 'off' ? 'primary' : 'default'",
                                ),
                                prepend_icon="mdi-content-cut",
                                append_icon="mdi-chevron-down",
                                v_bind="props",
                            )
                        with v3.VCard(min_width="270", classes="pa-3"):
                            html.Div(
                                "Slice Plane:",
                                classes="text-caption font-weight-bold text-medium-emphasis mb-2",
                            )
                            with v3.VBtnToggle(
                                v_model=(slice_axis_state_key, "off"),
                                mandatory=True,
                                density="compact",
                                color="primary",
                                variant="outlined",
                                classes="mb-2",
                            ):
                                v3.VBtn("Off", value="off", size="x-small")
                                v3.VBtn("X", value="x", size="x-small")
                                v3.VBtn("Y", value="y", size="x-small")
                                v3.VBtn("Z", value="z", size="x-small")

                            with html.Div(v_if=f"{slice_axis_state_key} !== 'off'"):
                                with v3.VBtnToggle(
                                    v_model=(slice_mode_state_key, "cutaway"),
                                    mandatory=True,
                                    density="compact",
                                    color="secondary",
                                    variant="outlined",
                                    classes="mb-2",
                                ):
                                    v3.VBtn("Cutaway", value="cutaway", size="x-small")
                                    v3.VBtn("Section", value="section", size="x-small")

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

                v3.VSpacer()
                actions_col = v3.VCol(
                    cols="auto", classes="d-flex align-center ga-1"
                )

        v3.VDivider()

        # Interactive 3D PyVista canvas expanding dynamically to bottom
        with v3.VCardText(
            classes="pa-0 sf-viewport-canvas",
            style=(
                f"{fullscreen_state_key} "
                "? 'flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; position: relative;' "
                ": 'flex: 1 1 auto; min-height: 480px; display: flex; flex-direction: column; position: relative;'",
            ),
        ):
            with html.Div(
                style="flex: 1 1 auto; position: relative; width: 100%; min-height: 480px;"
            ):
                with html.Div(style="position: absolute; inset: 0;"):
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

        with actions_col:
            v3.VBtn(
                icon="mdi-camera-retake-outline",
                v_if=has_scene_key,
                size="small",
                variant="text",
                click=view.reset_camera,
                title="Reset Camera",
            )
            if is_extruded_key is not None:
                v3.VBtn(
                    "2D",
                    v_if=is_extruded_key,
                    size="small",
                    variant="text",
                    prepend_icon="mdi-vector-square",
                    click="dimension_mode = '2D'",
                    title="Switch to 2D View",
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
