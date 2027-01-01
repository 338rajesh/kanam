"""
Widget-Based Configuration Builder Panel for Generate Studio.
=========================================================================

Replaces the raw YAML textarea with structured Vuetify 3 form widgets
(sliders + numeric inputs, toggles, selectors, and distribution editors)
while offering an instant ``Widgets`` / ``YAML`` mode toggle.
"""

from __future__ import annotations

from typing import Any

from trame.widgets import html
from trame.widgets import vuetify3 as v3


def _slider_number_row(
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
    """Render a compact label + VSlider + numeric VTextField side-by-side."""
    with html.Div(classes="mb-2"):
        with html.Div(
            classes="d-flex align-center justify-space-between text-caption text-medium-emphasis mb-0"
        ):
            html.Span(label, title=tooltip or label)
        with v3.VRow(dense=True, align="center"):
            with v3.VCol(cols="7", sm="8"):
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
            with v3.VCol(cols="5", sm="4"):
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
    Build the Generate Studio left-hand configuration card inside the current Vuetify context.

    Parameters
    ----------
    app : KanamApp
        Application instance exposing ``cfg_form`` mutation callbacks.
    """
    with v3.VCard(variant="outlined", classes="mb-3"):
        with v3.VCardTitle(
            classes="d-flex flex-wrap align-center justify-space-between ga-2"
        ):
            html.Span(
                "Configuration",
                classes="text-subtitle-1 font-weight-bold",
            )
            with html.Div(classes="d-flex flex-wrap align-center ga-2"):
                with v3.VBtnToggle(
                    v_model=("studio_config_mode", "form"),
                    mandatory=True,
                    density="compact",
                    variant="outlined",
                    color="primary",
                ):
                    v3.VBtn(
                        "Widgets",
                        value="form",
                        size="small",
                        prepend_icon="mdi-tune-variant",
                    )
                    v3.VBtn(
                        "YAML",
                        value="yaml",
                        size="small",
                        prepend_icon="mdi-code-braces",
                    )
                v3.VBtn(
                    "Download YAML",
                    size="small",
                    variant="tonal",
                    prepend_icon="mdi-download",
                    click="utils.download(yaml_download_name || 'config.yaml', yaml_text, 'text/yaml')",
                )

        with v3.VCardText():
            # Preset & Upload row
            with v3.VRow(dense=True, align="center", classes="mb-2"):
                with v3.VCol(cols="12", sm="6"):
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
                    )
                with v3.VCol(cols="12", sm="6"):
                    v3.VFileInput(
                        v_model=("yaml_upload", None),
                        label="Upload YAML/JSON",
                        accept=".yaml,.yml,.json",
                        variant="outlined",
                        density="compact",
                        prepend_icon="",
                        prepend_inner_icon="mdi-upload",
                        hide_details=True,
                    )

            # ---------------- WIDGET BUILDER MODE ----------------
            with html.Div(v_show="studio_config_mode === 'form'", classes="mt-2"):
                with v3.VExpansionPanels(
                    v_model=("studio_config_panels", [1, 2]),
                    multiple=True,
                    variant="accordion",
                ):
                    # 1. Metadata & Execution
                    with v3.VExpansionPanel(value=0):
                        with v3.VExpansionPanelTitle(
                            classes="text-body-2 font-weight-bold"
                        ):
                            html.Span("Metadata & Execution")
                            v3.VSpacer()
                            v3.VChip(
                                "{{ cfg_form.num_cells }} cell(s) · seed {{ cfg_form.metadata.rng_seed }}",
                                size="x-small",
                                variant="tonal",
                                color="primary",
                                classes="mr-2",
                            )
                        with v3.VExpansionPanelText():
                            with v3.VRow(dense=True, classes="mb-2"):
                                with v3.VCol(cols="12", sm="7"):
                                    v3.VTextField(
                                        model_value=("cfg_form.metadata.title",),
                                        change=(
                                            app.update_config_field,
                                            "['metadata.title', $event.target.value]",
                                        ),
                                        label="Title",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )
                                with v3.VCol(cols="12", sm="5"):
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

                            _slider_number_row(
                                label="Number of Cells",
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

                            with v3.VRow(dense=True):
                                with v3.VCol(cols="6"):
                                    v3.VTextField(
                                        model_value=("cfg_form.num_workers",),
                                        change=(
                                            app.update_config_field,
                                            "['num_workers', $event.target.value]",
                                        ),
                                        label="Workers (1=seq, 0/-1=all)",
                                        type="number",
                                        min=-1,
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )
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

                    # 2. Spatial Domain
                    with v3.VExpansionPanel(value=1):
                        with v3.VExpansionPanelTitle(
                            classes="text-body-2 font-weight-bold"
                        ):
                            html.Span("Spatial Domain")
                            v3.VSpacer()
                            v3.VChip(
                                "{{ cfg_is_3d ? '3D Cuboid' : '2D Rectangle' }}",
                                size="x-small",
                                variant="tonal",
                                color=("cfg_is_3d ? 'secondary' : 'primary'",),
                                classes="mr-2",
                            )
                        with v3.VExpansionPanelText():
                            with html.Div(classes="d-flex align-center ga-2 mb-3"):
                                html.Span(
                                    "Shape:",
                                    classes="text-caption font-weight-medium text-medium-emphasis",
                                )
                                with v3.VBtnToggle(
                                    model_value=("cfg_form.domain.shape",),
                                    update_modelValue=(
                                        app.update_config_field,
                                        "['domain.shape', $event]",
                                    ),
                                    mandatory=True,
                                    density="compact",
                                    variant="outlined",
                                    color="primary",
                                ):
                                    v3.VBtn("Rectangle (2D)", value="rectangle", size="small")
                                    v3.VBtn("Cuboid (3D)", value="cuboid", size="small")

                            with v3.VRow(dense=True, classes="mb-1"):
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
                            with v3.VRow(dense=True, classes="mb-1"):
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
                            with v3.VRow(v_if="cfg_is_3d", dense=True):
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

                    # 3. Inclusion Phase Geometry
                    with v3.VExpansionPanel(value=2):
                        with v3.VExpansionPanelTitle(
                            classes="text-body-2 font-weight-bold"
                        ):
                            html.Span("Inclusion Shapes")
                            v3.VSpacer()
                            v3.VChip(
                                "{{ cfg_form.shapes.length }} phase(s) · VF {{ cfg_total_vf.toFixed(2) }}",
                                size="x-small",
                                variant="tonal",
                                color=("cfg_total_vf > 1.0 ? 'error' : 'primary'",),
                                classes="mr-2",
                            )
                        with v3.VExpansionPanelText():
                            with html.Div(
                                classes="d-flex align-center justify-space-between mb-2"
                            ):
                                v3.VChip(
                                    "Total VF: {{ (cfg_total_vf * 100).toFixed(1) }}%",
                                    size="small",
                                    variant="tonal",
                                    color=("cfg_total_vf > 1.0 ? 'error' : 'success'",),
                                )
                                v3.VBtn(
                                    "Add Phase",
                                    size="small",
                                    variant="tonal",
                                    color="primary",
                                    prepend_icon="mdi-plus",
                                    click=app.add_shape_phase,
                                )

                            with v3.VCard(
                                v_for="(shape, s_idx) in cfg_form.shapes",
                                key=("s_idx",),
                                variant="outlined",
                                classes="mb-2 pa-2",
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
                                            label=("'Phase ' + (s_idx + 1) + ' Shape'",),
                                            variant="outlined",
                                            density="compact",
                                            hide_details=True,
                                        )
                                    with v3.VCol(cols="2", classes="d-flex justify-end"):
                                        v3.VBtn(
                                            icon="mdi-delete-outline",
                                            size="small",
                                            variant="text",
                                            color="error",
                                            disabled=("cfg_form.shapes.length <= 1",),
                                            title="Remove phase",
                                            click=(app.remove_shape_phase, "[s_idx]"),
                                        )

                                _slider_number_row(
                                    label="Volume Fraction",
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

                                v3.VDivider(classes="my-2")

                                # Shape geometry parameters
                                with html.Div(
                                    v_for="(param, p_idx) in shape.params",
                                    key=("s_idx + '-' + p_idx + '-' + param.key",),
                                    classes="pa-2 mb-2 rounded border",
                                ):
                                    with html.Div(
                                        classes="d-flex align-center justify-space-between ga-1 mb-1"
                                    ):
                                        html.Span(
                                            "{{ param.label || param.key }}",
                                            classes="text-caption font-weight-bold",
                                        )
                                        with html.Div(classes="d-flex align-center ga-1"):
                                            with v3.VBtnToggle(
                                                model_value=("param.mode",),
                                                update_modelValue=(
                                                    app.update_shape_param_mode,
                                                    "[s_idx, p_idx, $event]",
                                                ),
                                                mandatory=True,
                                                density="compact",
                                                variant="outlined",
                                                color="primary",
                                            ):
                                                v3.VBtn(
                                                    "Const",
                                                    value="constant",
                                                    size="x-small",
                                                )
                                                v3.VBtn(
                                                    "Distr",
                                                    value="distribution",
                                                    size="x-small",
                                                )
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

                                    # Constant mode: Slider + Value Editor
                                    with html.Div(v_if="param.mode === 'constant'"):
                                        _slider_number_row(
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

                                    # Distribution mode: dist combobox + loc slider/value + scale slider/value
                                    with html.Div(v_else=True):
                                        v3.VCombobox(
                                            model_value=("param.dist",),
                                            update_modelValue=(
                                                app.update_shape_param_field,
                                                "[s_idx, p_idx, 'dist', $event]",
                                            ),
                                            items=("cfg_dist_options",),
                                            label="Distribution (scipy.stats)",
                                            variant="outlined",
                                            density="compact",
                                            hide_details=True,
                                            classes="mb-2 mt-1",
                                        )
                                        _slider_number_row(
                                            label="loc",
                                            model_expr="param.loc",
                                            slider_min=("param.loc_min",),
                                            slider_max=("param.loc_max",),
                                            slider_step=("param.step",),
                                            on_slider=(
                                                app.update_shape_param_field,
                                                "[s_idx, p_idx, 'loc', $event]",
                                            ),
                                            on_input=(
                                                app.update_shape_param_field,
                                                "[s_idx, p_idx, 'loc', $event.target.value]",
                                            ),
                                        )
                                        _slider_number_row(
                                            label="scale (>= 0)",
                                            model_expr="param.scale",
                                            slider_min=0.0,
                                            slider_max=("param.scale_max",),
                                            slider_step=("param.step",),
                                            input_min=0.0,
                                            on_slider=(
                                                app.update_shape_param_field,
                                                "[s_idx, p_idx, 'scale', $event]",
                                            ),
                                            on_input=(
                                                app.update_shape_param_field,
                                                "[s_idx, p_idx, 'scale', $event.target.value]",
                                            ),
                                        )

                                # Quick add custom parameter row
                                with v3.VRow(dense=True, align="center", classes="mt-1"):
                                    with v3.VCol(cols="8"):
                                        v3.VTextField(
                                            v_model=("cfg_new_param_keys[s_idx]", ""),
                                            placeholder="Add param (e.g. major_axis_angle)",
                                            variant="outlined",
                                            density="compact",
                                            hide_details=True,
                                        )
                                    with v3.VCol(cols="4"):
                                        v3.VBtn(
                                            "Add Param",
                                            block=True,
                                            size="small",
                                            variant="tonal",
                                            prepend_icon="mdi-plus",
                                            click=(
                                                app.add_shape_param,
                                                "[s_idx, cfg_new_param_keys[s_idx]]",
                                            ),
                                        )

                    # 4. Packing
                    with v3.VExpansionPanel(value=3):
                        with v3.VExpansionPanelTitle(
                            classes="text-body-2 font-weight-bold"
                        ):
                            html.Span("Packing")
                            v3.VSpacer()
                            v3.VChip(
                                "{{ cfg_form.packing.periodicity ? 'Periodic' : 'Non-periodic' }} · gap {{ cfg_form.packing.min_gap_ratio }}",
                                size="x-small",
                                variant="tonal",
                                color="primary",
                                classes="mr-2",
                            )
                        with v3.VExpansionPanelText():
                            with v3.VRow(dense=True, classes="mb-2"):
                                with v3.VCol(cols="6"):
                                    v3.VSwitch(
                                        model_value=("cfg_form.packing.periodicity",),
                                        update_modelValue=(
                                            app.update_config_field,
                                            "['packing.periodicity', $event]",
                                        ),
                                        label="Periodicity",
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
                                        color="primary",
                                        density="compact",
                                        hide_details=True,
                                    )
                            _slider_number_row(
                                label="Min Gap Ratio",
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
                            _slider_number_row(
                                label="Projection Buffer Ratio",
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

                    # 5. Solver & Optimisation
                    with v3.VExpansionPanel(value=4):
                        with v3.VExpansionPanelTitle(
                            classes="text-body-2 font-weight-bold"
                        ):
                            html.Span("Solver & Optimisation")
                            v3.VSpacer()
                            v3.VChip(
                                "{{ cfg_form.solver.init_method }} · {{ cfg_form.solver.optimiser.iter_max }} iter",
                                size="x-small",
                                variant="tonal",
                                color="primary",
                                classes="mr-2",
                            )
                        with v3.VExpansionPanelText():
                            with html.Div(
                                classes="d-flex flex-wrap align-center ga-2 mb-3"
                            ):
                                html.Span(
                                    "Init Method:",
                                    classes="text-caption font-weight-medium text-medium-emphasis",
                                )
                                with v3.VBtnToggle(
                                    model_value=("cfg_form.solver.init_method",),
                                    update_modelValue=(
                                        app.update_config_field,
                                        "['solver.init_method', $event]",
                                    ),
                                    mandatory=True,
                                    density="compact",
                                    variant="outlined",
                                    color="primary",
                                ):
                                    v3.VBtn("Sobol", value="sobol", size="small")
                                    v3.VBtn("LHS", value="lhs", size="small")
                                    v3.VBtn("Uniform", value="uniform", size="small")

                            with v3.VRow(dense=True, classes="mb-2"):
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
                                with v3.VCol(v_if="cfg_is_3d", cols="6"):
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

                            _slider_number_row(
                                label="Max Iterations",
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
                            _slider_number_row(
                                label="Memory Length (M)",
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

                            with v3.VRow(dense=True):
                                with v3.VCol(cols="6"):
                                    v3.VTextField(
                                        model_value=("cfg_form.solver.optimiser.epsilon",),
                                        change=(
                                            app.update_config_field,
                                            "['solver.optimiser.epsilon', $event.target.value]",
                                        ),
                                        label="epsilon (grad tol)",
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
                                        label="f_tol (residual tol)",
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )

                    # 6. Export & Visualization
                    with v3.VExpansionPanel(value=5):
                        with v3.VExpansionPanelTitle(
                            classes="text-body-2 font-weight-bold"
                        ):
                            html.Span("Export & Rendering")
                            v3.VSpacer()
                            v3.VChip(
                                "{{ cfg_form.export.formats.join(', ') || 'none' }} · {{ cfg_form.export.width }}×{{ cfg_form.export.height }}",
                                size="x-small",
                                variant="tonal",
                                color="primary",
                                classes="mr-2",
                            )
                        with v3.VExpansionPanelText():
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
                                with v3.VCol(cols="12", sm="7"):
                                    v3.VSelect(
                                        model_value=("cfg_form.export.formats",),
                                        update_modelValue=(
                                            app.update_config_field,
                                            "['export.formats', $event]",
                                        ),
                                        items=("cfg_export_formats",),
                                        label="Export Formats",
                                        multiple=True,
                                        chips=True,
                                        closable_chips=True,
                                        variant="outlined",
                                        density="compact",
                                        hide_details=True,
                                    )
                                with v3.VCol(cols="12", sm="5"):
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
                                        label="Save Initial",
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
                                        label="Conv. Plot",
                                        color="primary",
                                        density="compact",
                                        hide_details=True,
                                    )

                            _slider_number_row(
                                label="Background Intensity (0-255)",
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
                            _slider_number_row(
                                label="Facecolor Intensity (0-255)",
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
                            with v3.VRow(dense=True):
                                with v3.VCol(cols="4"):
                                    v3.VTextField(
                                        model_value=("cfg_form.export.width",),
                                        change=(
                                            app.update_config_field,
                                            "['export.width', $event.target.value]",
                                        ),
                                        label="Width (px)",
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
                                        label="Height (px)",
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
                    rows=15,
                    auto_grow=False,
                    no_resize=False,
                    classes="font-monospace",
                    style="font-family: monospace; font-size: 12.5px;",
                    hide_details=True,
                )

            # Custom shape optional module panel
            with v3.VExpansionPanels(classes="mt-3", variant="accordion"):
                with v3.VExpansionPanel():
                    v3.VExpansionPanelTitle("Custom Shapes (.py) — Optional")
                    with v3.VExpansionPanelText():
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
                                    prepend_inner_icon="mdi-upload",
                                    hide_details=True,
                                )
                        v3.VTextarea(
                            v_model=("custom_shape_code", ""),
                            label="Python custom shape implementation",
                            variant="outlined",
                            rows=8,
                            style="font-family: monospace; font-size: 12px;",
                            hide_details=True,
                        )

            # Validation banner
            v3.VAlert(
                v_if="config_valid",
                type="success",
                variant="tonal",
                density="compact",
                text=("config_status_msg",),
                classes="mt-3",
            )
            v3.VAlert(
                v_else=True,
                type="error",
                variant="tonal",
                density="compact",
                text=("config_status_msg",),
                classes="mt-3",
            )

            v3.VAlert(
                v_if="run_error",
                type="error",
                variant="outlined",
                density="compact",
                text=("run_error",),
                classes="mt-2",
            )

            # Action buttons
            with v3.VRow(dense=True, classes="mt-3"):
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
                        "Run Optimise",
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

            # Progress readout
            with html.Div(classes="mt-3"):
                v3.VProgressLinear(
                    model_value=("progress_pct", 0),
                    indeterminate=("is_running && progress_pct === 0",),
                    color="primary",
                    height=8,
                    rounded=True,
                    classes="mb-1",
                )
                html.Div(
                    "{{ progress_text }}",
                    classes="text-caption text-medium-emphasis",
                )
