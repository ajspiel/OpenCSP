"""
Stage ``opencsp_plots`` — OpenCSP standard plots of the camera-adjust solution sets.

**Work in progress** (``lookfast_plotting_opencsp_standard`` is still under development), so this
stage has ``allow_failure = True``: a failure is recorded as *failed* (and retried next run) but
does not stop the pipeline.

Scenario aware: re-run with a new plot-settings file into a separate folder::

    run -s my.ini --only opencsp_plots --plot-settings new.ini --scenario plots_v2

Settings
    ``opencsp_plotting_settings``     plot-control INI (``--plot-settings``)
    ``opencsp_mirror_configuration``  ideal/real mirror definition (``--mirror-config``). **Optional:**
                                      if unset the unit is recorded as *skipped* with a clear reason.

Output: ``9_sofast_data_compare/<key>/mirror_RT_align/single_camera_solution_set_<n>[/<scenario>]/``
with a ``scenario_info.json``.

Driver fixes (KNOWN_BUGS.md #6, #7): the original called the plotting function with 3 of its 4
required arguments and a file *path* where a solution-set *dict* is expected; the error was
swallowed and the level marked complete anyway. Now the solution set is loaded (lists converted to
numpy arrays), all 4 arguments are passed, and errors are reported.
"""

from __future__ import annotations

from ..core.scenario import write_scenario_info
from ..core.stage import LevelSource, SkipUnit, Stage
from ._common import s

SETTINGS_KEYS = ("opencsp_plotting_settings", "opencsp_mirror_configuration")


class OpenCSPPlotsStage(Stage):
    name = "opencsp_plots"
    title = "OpenCSP standard plots (WIP)"
    description = "OpenCSP-convention plots of solution sets 1 and 2. Scenario aware."
    requires = ("camera_adjust",)
    level_source = LevelSource.ANALYSIS
    legacy_toggle_keys = ("opencsp_backend_plots", "OpenCSP_backend_plotting")
    scenario_aware = True
    scenario_settings_keys = SETTINGS_KEYS
    allow_failure = True

    def missing_inputs(self, ctx, level):
        return [
            f"solution set {n}: {ctx.layout.solution_set_file(level, n)}"
            for n in (1, 2)
            if not ctx.layout.solution_set_file(level, n).is_file()
        ]

    def run_unit(self, ctx, level):
        cfg = ctx.config
        plot_settings = cfg.path("opencsp_plotting_settings")
        mirror_cfg = cfg.path("opencsp_mirror_configuration")
        if mirror_cfg is None:
            raise SkipUnit("opencsp_mirror_configuration is not set (optional; plotting is work in progress).")
        if plot_settings is None:
            raise SkipUnit("opencsp_plotting_settings is not set.")
        for p, what in ((plot_settings, "opencsp_plotting_settings"), (mirror_cfg, "opencsp_mirror_configuration")):
            if not p.is_file():
                raise FileNotFoundError(f"{what} not found: {p}")

        import numpy as np

        import contrib.app.LookFast.lookback_tools as lbt
        import contrib.app.LookFast.lookfast_plotting_opencsp_standard as standard_plotting

        settings = {k: cfg.get(k) for k in SETTINGS_KEYS}
        errors, outputs = [], {}
        for n in (1, 2):
            out_dir = ctx.layout.opencsp_plot_folder(level, n, ctx.scenario)
            try:
                raw = lbt.read_compressed_json(s(ctx.layout.solution_set_file(level, n)))
                solution = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in raw.items()}
                standard_plotting.opencsp_standard_plotting(
                    output_directory=s(out_dir),
                    solution_set=solution,
                    plot_configuration_file=s(plot_settings),
                    ideal_and_real_mirror_configuration_file=s(mirror_cfg),
                )
                write_scenario_info(out_dir, ctx.scenario, self.name, settings, {"level": level.key, "solution_set": n})
                outputs[f"solution_set_{n}"] = s(out_dir)
            except Exception as e:  # noqa: BLE001 - collect both sets, then report
                ctx.logger.error("OpenCSP plotting, solution set %d, level %s: %s", n, level.key, e, exc_info=True)
                errors.append(f"set {n}: {type(e).__name__}: {e}")
        if errors:
            raise RuntimeError("; ".join(errors))
        return outputs
