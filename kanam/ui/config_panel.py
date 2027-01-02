"""
Minimalist Widget-Based Configuration Builder Panel for Generator.
=========================================================================

Clean, low-noise Vuetify 3 interface using dropdown selectors, compact
inline slider+input rows, progressive-disclosure menus, and 4 focused tabs
(``Setup``, ``Shapes``, ``Solver``, ``Export``) alongside an instant
``YAML`` / ``Widgets`` toggle.
"""

from __future__ import annotations

from typing import Any

from trame.widgets import html
from trame.widgets import vuetify3 as v3


def _inline_slider_row(
    *,
    label: str,
    model_expr: str,
    slider_min: Any,
    slider_max: Any,
    slider_step: Any,
    on_slider: Any,
    on_input: Any,
    input_min: Any = None,
    input_max: Any = None,
    tooltip: str | None = None,
) -> None:
    """Render label + slider + compact numeric input cleanly on a single row."""
    with v3.VRow(dense=True, align="center", classes="mb-1"):
        with v3.VCol(cols="4"):
            html.Span(
                label,
                classes="text-caption text-medium-emphasis",
                title=tooltip or label,
            )
        with v3.VCol(cols="5"):
            v3.VSlider(
                model_value=(model_expr,),
                update_modelValue=on_slider,
                min=slider_min,
                max=slider_max,
                step=slider_step,
                density="compact",
                color="primary",
                hide_details=True,
            )
        with v3.VCol(cols="3"):
            tf_kwargs: dict[str, Any] = {
                "model_value": (model_expr,),
                "change": on_input,
                "type": "number",
                "variant": "outlined",
                "density": "compact",
                "hide_details": True,
                "raw_attrs": ["step='any'"],
            }
            if input_min is not None:
                tf_kwargs["min"] = input_min
            if input_max is not None:
                tf_kwargs["max"] = input_max
            v3.VTextField(**tf_kwargs)


def build_studio_config_panel(app: Any) -> None:
    """
    Build the Generator left-hand configuration panel inside the current Vuetify context.

    Parameters
    ----------
    app : KanamApp
        Application instance exposing ``cfg_form`` mutation callbacks.
    """
    with v3.VCard(variant="outlined", classes="mb-3 kanam-surface"):
        # Minimalist header: Title + Preset + quiet icon actions + YAML/Widgets toggle
        with v3.VCardTitle(
            classes="d-flex align-center justify-space-between ga-2 py-2 px-4"
        ):
            html.Span(
                "Configuration",
                classes="text-subtitle-2 font-weight-bold",
            )
            with html.Div(classes="d-flex align-center ga-1"):
                v3.VBtn(
                    "{{ studio_config_mode === 'form' ? 'YAML' : 'Widgets' }}",
                    size="x-small",
                    variant="text",
                    color="primary",
                    prepend_icon=(
                        "studio_config_mode === 'form' ? 'mdi-code-braces' : 'mdi-tune-variant'",
                    ),
                    title=(
                        "studio_config_mode === 'form' ? 'Switch to raw YAML editor' : 'Switch to widget builder'",
                    ),
                    click="studio_config_mode = (studio_config_mode === 'form' ? 'yaml' : 'form')",
                )
                v3.VBtn(
                    icon="mdi-code-braces-box",
                    size="x-small",
                    variant="text",
                    color=("custom_shape_filename ? 'primary' : 'default'",),
                    title="Custom Shapes (.py)",
                    click="studio_show_custom_shapes = !studio_show_custom_shapes",
                )
                v3.VBtn(
                    icon="mdi-upload-outline",
                    size="x-small",
                    variant="text",
                    title="Upload YAML/JSON",
                    click="studio_show_upload = !studio_show_upload",
                )
                v3.VBtn(
                    icon="mdi-download-outline",
                    size="x-small",
                    variant="text",
                    title="Download config.yaml",
                    click="utils.download(yaml_download_name || 'config.yaml', yaml_text, 'text/yaml')",
                )

        v3.VDivider()

        with v3.VCardText(classes="pa-4"):
            # Primary action buttons docked at top of config card
            with v3.VRow(dense=True, classes="mb-2"):
                with v3.VCol(cols="6"):
                    v3.VBtn(
                        "Preview Initial",
                        block=True,
                        variant="outlined",
                        color="secondary",
                        prepend_icon="mdi-eye-outline",
                        disabled=("!config_valid || is_running",),
                        click=app.preview_initial,
                    )
                with v3.VCol(cols="6"):
                    v3.VBtn(
                        "Generate",
                        v_if="!is_running",
                        block=True,
                        variant="flat",
                        color="primary",
                        prepend_icon="mdi-play",
                        disabled=("!config_valid",),
                        click=app.run_optimisation,
                    )
                    v3.VBtn(
                        "Cancel",
                        v_else=True,
                        block=True,
                        variant="flat",
                        color="error",
                        prepend_icon="mdi-stop",
                        click=app.cancel_optimisation,
                    )

            # Progress readout (only visible while active or after progress)
            with html.Div(
                v_if="is_running || progress_pct > 0",
                classes="mb-2",
            ):
                v3.VProgressLinear(
                    model_value=("progress_pct", 0),
                    indeterminate=("is_running && progress_pct === 0",),
                    color="primary",
                    height=5,
                    rounded=True,
                    classes="mb-1",
                )
                html.Div(
                    "{{ progress_text }}",
                    classes="text-caption text-medium-emphasis",
                )

            # Quiet status line (error alert only shown when invalid / errored)
            with html.Div(
                v_if="config_valid",
                classes="d-flex align-center ga-1 mb-3 text-caption text-medium-emphasis",
            ):
                v3.VIcon("mdi-check-circle-outline", size="x-small", color="success")
                html.Span("{{ config_status_msg }}")

            v3.VAlert(
                v_if="!config_valid",
                type="error",
                variant="tonal",
                density="compact",
                text=("config_status_msg",),
                classes="mb-2",
            )
            v3.VAlert(
                v_if="run_error",
                type="error",
                variant="outlined",
                density="compact",
                text=("run_error",),
                classes="mb-2",
            )

            # Preset selector (clean single dropdown)
            v3.VSelect(
                model_value=("selected_preset",),
                update_modelValue=(app.load_preset, "[$event]"),
                items=("preset_options",),
                item_title="title",
                item_value="value",
                label="Preset",
                placeholder="Custom / Select preset...",
                variant="outlined",
                density="compact",
                hide_details=True,
                classes="mb-2",
            )

            # Optional YAML/JSON upload bar (toggled from header icon)
            with html.Div(v_show="studio_show_upload", classes="mb-3"):
                v3.VFileInput(
                    v_model=("yaml_upload", None),
                    label="Upload YAML/JSON",
                    accept=".yaml,.yml,.json",
                    variant="outlined",
                    density="compact",
                    prepend_icon="",
                    prepend_inner_icon="mdi-upload-outline",
                    hide_details=True,
                )

            # Optional Custom Shapes (.py) drawer (toggled from header icon)
            with html.Div(
                v_show="studio_show_custom_shapes",
                classes="mb-3 pa-3 rounded-lg border kanam-phase-box",
            ):
                with v3.VRow(dense=True, classes="mb-2"):
                    with v3.VCol(cols="6"):
                        v3.VTextField(
                            v_model=("custom_shape_filename", ""),
                            label="Filename (e.g. cshape.py)",
                            variant="outlined",
                            density="compact",
                            hide_details=True,
                        )
                    with v3.VCol(cols="6"):
                        v3.VFileInput(
                            v_model=("custom_shape_upload", None),
                            label="Upload .py",
                            accept=".py",
                            variant="outlined",
                            density="compact",
                            prepend_icon="",
                            prepend_inner_icon="mdi-upload-outline",
                            hide_details=True,
                        )
                v3.VTextarea(
                    v_model=("custom_shape_code", ""),
                    label="Python custom shape implementation",
                    variant="outlined",
                    rows=6,
                    style="font-family: monospace; font-size: 12px;",
                    hide_details=True,
                )

            # ---------------- TABBED WIDGET BUILDER MODE ----------------
            with html.Div(v_show="studio_config_mode === 'form'"):
                with v3.VTabs(
                    v_model=("studio_config_tab", "shapes"),
                    density="compact",
                    color="primary",
                    grow=True,
                    classes="border-b",
                ):
                    v3.VTab("Setup", value="setup")
                    v3.VTab("Shapes", value="shapes")
                    v3.VTab("Solver", value="solver")
                    v3.VTab("Export", value="export")

                # 1. Setup Tab (Domain + Metadata)
                with html.Div(v_show="studio_config_tab === 'setup'", classes="pt-4"):
                    with v3.VRow(dense=True, classes="mb-2"):
                        with v3.VCol(cols="6"):
                            v3.VSelect(
                                model_value=("cfg_form.domain.shape",),
                                update_modelValue=(
                                    app.update_config_field,
                                    "['domain.shape', $event]",
                                ),
                                items=("cfg_domain_shapes",),
                                item_title="title",
                                item_value="value",
                                label="Domain",
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="6"):
                            v3.VSelect(
                                model_value=("cfg_form.metadata.log_level",),
                                update_modelValue=(
                                    app.update_config_field,
                                    "['metadata.log_level', $event]",
                                ),
                                items=("cfg_log_levels",),
                                label="Log Level",
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )

                    with v3.VRow(dense=True, classes="mb-2"):
                        with v3.VCol(cols="6"):
                            v3.VTextField(
                                model_value=("cfg_form.domain.bounds.x_min",),
                                change=(
                                    app.update_config_field,
                                    "['domain.bounds.x_min', $event.target.value]",
                                ),
                                label="x_min",
                                type="number",
                                raw_attrs=["step='any'"],
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="6"):
                            v3.VTextField(
                                model_value=("cfg_form.domain.bounds.x_max",),
                                change=(
                                    app.update_config_field,
                                    "['domain.bounds.x_max', $event.target.value]",
                                ),
                                label="x_max",
                                type="number",
                                raw_attrs=["step='any'"],
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                    with v3.VRow(dense=True, classes="mb-2"):
                        with v3.VCol(cols="6"):
                            v3.VTextField(
                                model_value=("cfg_form.domain.bounds.y_min",),
                                change=(
                                    app.update_config_field,
                                    "['domain.bounds.y_min', $event.target.value]",
                                ),
                                label="y_min",
                                type="number",
                                raw_attrs=["step='any'"],
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="6"):
                            v3.VTextField(
                                model_value=("cfg_form.domain.bounds.y_max",),
                                change=(
                                    app.update_config_field,
                                    "['domain.bounds.y_max', $event.target.value]",
                                ),
                                label="y_max",
                                type="number",
                                raw_attrs=["step='any'"],
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                    with v3.VRow(v_if="cfg_is_3d", dense=True, classes="mb-2"):
                        with v3.VCol(cols="6"):
                            v3.VTextField(
                                model_value=("cfg_form.domain.bounds.z_min",),
                                change=(
                                    app.update_config_field,
                                    "['domain.bounds.z_min', $event.target.value]",
                                ),
                                label="z_min",
                                type="number",
                                raw_attrs=["step='any'"],
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="6"):
                            v3.VTextField(
                                model_value=("cfg_form.domain.bounds.z_max",),
                                change=(
                                    app.update_config_field,
                                    "['domain.bounds.z_max', $event.target.value]",
                                ),
                                label="z_max",
                                type="number",
                                raw_attrs=["step='any'"],
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )

                    with html.Div(classes="pt-3 mt-2 kanam-section-sep"):
                        with v3.VRow(dense=True, classes="mb-2"):
                            with v3.VCol(cols="12"):
                                v3.VTextField(
                                    model_value=("cfg_form.metadata.title",),
                                    change=(
                                        app.update_config_field,
                                        "['metadata.title', $event.target.value]",
                                    ),
                                    label="Run Title",
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                )
                        _inline_slider_row(
                            label="Cells",
                            tooltip="Number of independent unit cells to generate",
                            model_expr="cfg_form.num_cells",
                            slider_min=1,
                            slider_max=("Math.max(20, Number(cfg_form.num_cells || 1))",),
                            slider_step=1,
                            input_min=1,
                            on_slider=(
                                app.update_config_field,
                                "['num_cells', $event]",
                            ),
                            on_input=(
                                app.update_config_field,
                                "['num_cells', $event.target.value]",
                            ),
                        )
                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols="6"):
                                v3.VTextField(
                                    model_value=("cfg_form.metadata.rng_seed",),
                                    change=(
                                        app.update_config_field,
                                        "['metadata.rng_seed', $event.target.value]",
                                    ),
                                    label="RNG Seed",
                                    type="number",
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                )
                            with v3.VCol(cols="6"):
                                v3.VTextField(
                                    model_value=("cfg_form.num_workers",),
                                    change=(
                                        app.update_config_field,
                                        "['num_workers', $event.target.value]",
                                    ),
                                    label="Workers (1=seq, 0=all)",
                                    title="Parallel worker count: 1 = sequential, 0 or -1 = all CPUs",
                                    type="number",
                                    min=-1,
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                )

                # 2. Shapes Tab
                with html.Div(v_show="studio_config_tab === 'shapes'", classes="pt-3"):
                    with html.Div(
                        classes="d-flex align-center justify-space-between mb-3"
                    ):
                        html.Span(
                            "Total VF: {{ (cfg_total_vf * 100).toFixed(1) }}%",
                            classes=(
                                "cfg_total_vf > 1.0 ? 'text-caption font-weight-bold text-error' : 'text-caption text-medium-emphasis'",
                            ),
                        )
                        v3.VBtn(
                            "Add Phase",
                            size="x-small",
                            variant="text",
                            color="primary",
                            prepend_icon="mdi-plus",
                            click=app.add_shape_phase,
                        )

                    with v3.VSheet(
                        v_for="(shape, s_idx) in cfg_form.shapes",
                        key=("s_idx",),
                        classes="mb-3 pa-3 rounded-lg border kanam-phase-box",
                    ):
                        with v3.VRow(dense=True, align="center", classes="mb-2"):
                            with v3.VCol(cols="10"):
                                v3.VSelect(
                                    model_value=("shape.name",),
                                    update_modelValue=(
                                        app.change_shape_type,
                                        "[s_idx, $event]",
                                    ),
                                    items=("cfg_shape_options",),
                                    item_title="title",
                                    item_value="value",
                                    label=("'Phase ' + (s_idx + 1)",),
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                )
                            with v3.VCol(cols="2", classes="d-flex justify-end"):
                                with v3.VMenu(
                                    location="bottom end",
                                    close_on_content_click=False,
                                ):
                                    with v3.Template(v_slot_activator="{ props }"):
                                        v3.VBtn(
                                            icon="mdi-dots-vertical",
                                            size="x-small",
                                            variant="text",
                                            title="Phase options",
                                            v_bind="props",
                                        )
                                    with v3.VCard(min_width="240", classes="pa-3"):
                                        html.Div(
                                            "Add Parameter",
                                            classes="text-caption font-weight-medium text-medium-emphasis mb-1",
                                        )
                                        with v3.VRow(dense=True, align="center"):
                                            with v3.VCol(cols="9"):
                                                v3.VTextField(
                                                    v_model=("cfg_new_param_keys[s_idx]", ""),
                                                    placeholder="e.g. major_axis_angle",
                                                    variant="outlined",
                                                    density="compact",
                                                    hide_details=True,
                                                )
                                            with v3.VCol(cols="3"):
                                                v3.VBtn(
                                                    icon="mdi-plus",
                                                    size="small",
                                                    variant="tonal",
                                                    color="primary",
                                                    click=(
                                                        app.add_shape_param,
                                                        "[s_idx, cfg_new_param_keys[s_idx]]",
                                                    ),
                                                )
                                        v3.VDivider(classes="my-2")
                                        v3.VBtn(
                                            "Remove Phase",
                                            block=True,
                                            size="small",
                                            variant="text",
                                            color="error",
                                            prepend_icon="mdi-delete-outline",
                                            disabled=("cfg_form.shapes.length <= 1",),
                                            click=(app.remove_shape_phase, "[s_idx]"),
                                        )

                        _inline_slider_row(
                            label="Volume Fraction",
                            tooltip="Target area (2D) or volume (3D) fraction in (0, 1)",
                            model_expr="shape.volume_fraction",
                            slider_min=0.01,
                            slider_max=0.99,
                            slider_step=0.01,
                            input_min=0.001,
                            input_max=0.999,
                            on_slider=(
                                app.update_shape_vf,
                                "[s_idx, $event]",
                            ),
                            on_input=(
                                app.update_shape_vf,
                                "[s_idx, $event.target.value]",
                            ),
                        )

                        # Compact hairline parameter rows
                        with html.Div(
                            v_for="(param, p_idx) in shape.params",
                            key=("s_idx + '-' + p_idx + '-' + param.key",),
                            classes="pt-2 mt-2 kanam-section-sep",
                        ):
                            with v3.VRow(dense=True, align="center", classes="mb-1"):
                                with v3.VCol(cols="6"):
                                    html.Span(
                                        "{{ param.label || param.key }}",
                                        classes="text-caption font-weight-medium",
                                    )
                                with v3.VCol(cols="5"):
                                    v3.VAutocomplete(
                                        model_value=(
                                            "param.mode === 'constant' ? 'Constant' : param.dist",
                                        ),
                                        update_modelValue=(
                                            app.update_shape_param_type,
                                            "[s_idx, p_idx, $event]",
                                        ),
                                        items=("cfg_param_type_options",),
                                        item_title="title",
                                        item_value="value",
                                        placeholder="Search...",
                                        auto_select_first=True,
                                        density="compact",
                                        variant="outlined",
                                        hide_details=True,
                                    )
                                with v3.VCol(cols="1", classes="d-flex justify-end"):
                                    v3.VBtn(
                                        v_if="shape.params.length > 1",
                                        icon="mdi-close",
                                        size="x-small",
                                        variant="text",
                                        title="Remove parameter",
                                        click=(
                                            app.remove_shape_param,
                                            "[s_idx, p_idx]",
                                        ),
                                    )

                            # Constant mode: clean 1-line slider + input
                            with html.Div(v_if="param.mode === 'constant'"):
                                _inline_slider_row(
                                    label="Value",
                                    model_expr="param.value",
                                    slider_min=("param.min",),
                                    slider_max=("param.max",),
                                    slider_step=("param.step",),
                                    on_slider=(
                                        app.update_shape_param_field,
                                        "[s_idx, p_idx, 'value', $event]",
                                    ),
                                    on_input=(
                                        app.update_shape_param_field,
                                        "[s_idx, p_idx, 'value', $event.target.value]",
                                    ),
                                )

                            # Distribution mode: compact 2-column loc & scale row
                            with v3.VRow(v_else=True, dense=True, classes="mt-1"):
                                with v3.VCol(cols="6"):
                                    v3.VTextField(
                                        model_value=("param.loc",),
                                        change=(
                                            app.update_shape_param_field,
                                            "[s_idx, p_idx, 'loc', $event.target.value]",
                                        ),
                                        label="loc",
                                        title="Distribution location parameter",
                                        type="number",
                                        raw_attrs=["step='any'"],
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )
                                with v3.VCol(cols="6"):
                                    v3.VTextField(
                                        model_value=("param.scale",),
                                        change=(
                                            app.update_shape_param_field,
                                            "[s_idx, p_idx, 'scale', $event.target.value]",
                                        ),
                                        label="scale (>= 0)",
                                        title="Distribution scale parameter (>= 0)",
                                        type="number",
                                        min=0.0,
                                        raw_attrs=["step='any'"],
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )

                # 3. Solver Tab (Packing + Solver)
                with html.Div(v_show="studio_config_tab === 'solver'", classes="pt-4"):
                    with v3.VRow(dense=True, classes="mb-2"):
                        with v3.VCol(cols="6"):
                            v3.VSwitch(
                                model_value=("cfg_form.packing.periodicity",),
                                update_modelValue=(
                                    app.update_config_field,
                                    "['packing.periodicity', $event]",
                                ),
                                label="Periodicity",
                                title="Enforce periodic boundary conditions across opposite edges",
                                color="primary",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="6"):
                            v3.VSwitch(
                                model_value=(
                                    "cfg_form.packing.adjust_bounds_to_exact_vf",
                                ),
                                update_modelValue=(
                                    app.update_config_field,
                                    "['packing.adjust_bounds_to_exact_vf', $event]",
                                ),
                                label="Exact VF Bounds",
                                title="Rescale domain bounds after sampling to hit the exact prescribed VF",
                                color="primary",
                                density="compact",
                                hide_details=True,
                            )
                    _inline_slider_row(
                        label="Min Gap Ratio",
                        tooltip="Minimum surface-to-surface gap as a fraction of equivalent radius (> 0)",
                        model_expr="cfg_form.packing.min_gap_ratio",
                        slider_min=0.01,
                        slider_max=(
                            "Math.max(2.0, Number(cfg_form.packing.min_gap_ratio || 0.1) * 2)",
                        ),
                        slider_step=0.01,
                        input_min=0.0001,
                        on_slider=(
                            app.update_config_field,
                            "['packing.min_gap_ratio', $event]",
                        ),
                        on_input=(
                            app.update_config_field,
                            "['packing.min_gap_ratio', $event.target.value]",
                        ),
                    )
                    _inline_slider_row(
                        label="Buffer Ratio",
                        tooltip="Boundary projection damping ratio for non-periodic domains (> 0)",
                        model_expr="cfg_form.packing.proj_buffer_ratio",
                        slider_min=0.05,
                        slider_max=(
                            "Math.max(5.0, Number(cfg_form.packing.proj_buffer_ratio || 1.0) * 2)",
                        ),
                        slider_step=0.05,
                        input_min=0.0001,
                        on_slider=(
                            app.update_config_field,
                            "['packing.proj_buffer_ratio', $event]",
                        ),
                        on_input=(
                            app.update_config_field,
                            "['packing.proj_buffer_ratio', $event.target.value]",
                        ),
                    )

                    with html.Div(classes="pt-3 mt-2 kanam-section-sep"):
                        with v3.VRow(dense=True, classes="mb-2"):
                            with v3.VCol(cols="6"):
                                v3.VSelect(
                                    model_value=("cfg_form.solver.init_method",),
                                    update_modelValue=(
                                        app.update_config_field,
                                        "['solver.init_method', $event]",
                                    ),
                                    items=("cfg_init_methods",),
                                    item_title="title",
                                    item_value="value",
                                    label="Init Method",
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                )
                            with v3.VCol(cols="6"):
                                v3.VSelect(
                                    model_value=("cfg_form.solver.optimiser.name",),
                                    update_modelValue=(
                                        app.update_config_field,
                                        "['solver.optimiser.name', $event]",
                                    ),
                                    items=("['nmspg']",),
                                    label="Optimiser",
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                )
                        with v3.VRow(v_if="cfg_is_3d", dense=True, classes="mb-2"):
                            with v3.VCol(cols="12"):
                                v3.VSelect(
                                    model_value=(
                                        "cfg_form.solver.optimiser.dof_mode",
                                    ),
                                    update_modelValue=(
                                        app.update_config_field,
                                        "['solver.optimiser.dof_mode', $event]",
                                    ),
                                    items=("cfg_dof_modes",),
                                    item_title="title",
                                    item_value="value",
                                    label="3D DOF Mode",
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                )

                        _inline_slider_row(
                            label="Max Iter",
                            tooltip="Maximum NM-SPG solver iterations",
                            model_expr="cfg_form.solver.optimiser.iter_max",
                            slider_min=50,
                            slider_max=(
                                "Math.max(5000, Number(cfg_form.solver.optimiser.iter_max || 1000))",
                            ),
                            slider_step=50,
                            input_min=1,
                            on_slider=(
                                app.update_config_field,
                                "['solver.optimiser.iter_max', $event]",
                            ),
                            on_input=(
                                app.update_config_field,
                                "['solver.optimiser.iter_max', $event.target.value]",
                            ),
                        )
                        _inline_slider_row(
                            label="Memory (M)",
                            tooltip="Non-monotone line-search history window length",
                            model_expr="cfg_form.solver.optimiser.iter_memory",
                            slider_min=1,
                            slider_max=(
                                "Math.max(50, Number(cfg_form.solver.optimiser.iter_memory || 10))",
                            ),
                            slider_step=1,
                            input_min=1,
                            on_slider=(
                                app.update_config_field,
                                "['solver.optimiser.iter_memory', $event]",
                            ),
                            on_input=(
                                app.update_config_field,
                                "['solver.optimiser.iter_memory', $event.target.value]",
                            ),
                        )
                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols="6"):
                                v3.VTextField(
                                    model_value=("cfg_form.solver.optimiser.epsilon",),
                                    change=(
                                        app.update_config_field,
                                        "['solver.optimiser.epsilon', $event.target.value]",
                                    ),
                                    label="epsilon",
                                    title="Projected gradient infinity-norm stopping tolerance",
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                )
                            with v3.VCol(cols="6"):
                                v3.VTextField(
                                    model_value=("cfg_form.solver.optimiser.f_tol",),
                                    change=(
                                        app.update_config_field,
                                        "['solver.optimiser.f_tol', $event.target.value]",
                                    ),
                                    label="f_tol",
                                    title="Target overlap potential objective tolerance",
                                    variant="outlined",
                                    density="compact",
                                    hide_details=True,
                                )

                # 4. Export Tab
                with html.Div(v_show="studio_config_tab === 'export'", classes="pt-4"):
                    v3.VTextField(
                        model_value=("cfg_form.export.output_dir",),
                        change=(
                            app.update_config_field,
                            "['export.output_dir', $event.target.value]",
                        ),
                        label="Output Directory",
                        variant="outlined",
                        density="compact",
                        hide_details=True,
                        classes="mb-2",
                    )
                    with v3.VRow(dense=True, classes="mb-2"):
                        with v3.VCol(cols="7"):
                            v3.VSelect(
                                model_value=("cfg_form.export.formats",),
                                update_modelValue=(
                                    app.update_config_field,
                                    "['export.formats', $event]",
                                ),
                                items=("cfg_export_formats",),
                                label="Formats",
                                multiple=True,
                                chips=True,
                                closable_chips=True,
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="5"):
                            v3.VSelect(
                                model_value=("cfg_form.export.color_mode",),
                                update_modelValue=(
                                    app.update_config_field,
                                    "['export.color_mode', $event]",
                                ),
                                items=("cfg_color_modes",),
                                label="Color Mode",
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                    with v3.VRow(dense=True, classes="mb-2"):
                        with v3.VCol(cols="4"):
                            v3.VSwitch(
                                model_value=("cfg_form.export.bundle",),
                                update_modelValue=(
                                    app.update_config_field,
                                    "['export.bundle', $event]",
                                ),
                                label="Bundle",
                                title="Aggregate cells into batch.npy / batch.npz / batch.jsonl",
                                color="primary",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="4"):
                            v3.VSwitch(
                                model_value=("cfg_form.export.save_initial",),
                                update_modelValue=(
                                    app.update_config_field,
                                    "['export.save_initial', $event]",
                                ),
                                label="Initial",
                                color="primary",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="4"):
                            v3.VSwitch(
                                model_value=(
                                    "cfg_form.export.save_convergence_plot",
                                ),
                                update_modelValue=(
                                    app.update_config_field,
                                    "['export.save_convergence_plot', $event]",
                                ),
                                label="Conv.",
                                color="primary",
                                density="compact",
                                hide_details=True,
                            )
                    _inline_slider_row(
                        label="Background",
                        model_expr="cfg_form.export.background",
                        slider_min=0,
                        slider_max=255,
                        slider_step=1,
                        input_min=0,
                        input_max=255,
                        on_slider=(
                            app.update_config_field,
                            "['export.background', $event]",
                        ),
                        on_input=(
                            app.update_config_field,
                            "['export.background', $event.target.value]",
                        ),
                    )
                    _inline_slider_row(
                        label="Facecolor",
                        model_expr="cfg_form.export.facecolor",
                        slider_min=0,
                        slider_max=255,
                        slider_step=1,
                        input_min=0,
                        input_max=255,
                        on_slider=(
                            app.update_config_field,
                            "['export.facecolor', $event]",
                        ),
                        on_input=(
                            app.update_config_field,
                            "['export.facecolor', $event.target.value]",
                        ),
                    )
                    with v3.VRow(dense=True, classes="mt-1"):
                        with v3.VCol(cols="4"):
                            v3.VTextField(
                                model_value=("cfg_form.export.width",),
                                change=(
                                    app.update_config_field,
                                    "['export.width', $event.target.value]",
                                ),
                                label="Width",
                                type="number",
                                min=1,
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="4"):
                            v3.VTextField(
                                model_value=("cfg_form.export.height",),
                                change=(
                                    app.update_config_field,
                                    "['export.height', $event.target.value]",
                                ),
                                label="Height",
                                type="number",
                                min=1,
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )
                        with v3.VCol(cols="4"):
                            v3.VTextField(
                                model_value=("cfg_form.export.dpi",),
                                change=(
                                    app.update_config_field,
                                    "['export.dpi', $event.target.value]",
                                ),
                                label="DPI",
                                type="number",
                                min=1,
                                variant="outlined",
                                density="compact",
                                hide_details=True,
                            )

            # ---------------- RAW YAML MODE ----------------
            with html.Div(v_show="studio_config_mode === 'yaml'", classes="mt-2"):
                v3.VTextarea(
                    v_model=("yaml_text",),
                    label="Configuration YAML",
                    variant="outlined",
                    rows=16,
                    auto_grow=False,
                    no_resize=False,
                    classes="font-monospace",
                    style="font-family: monospace; font-size: 12.5px;",
                    hide_details=True,
                )
