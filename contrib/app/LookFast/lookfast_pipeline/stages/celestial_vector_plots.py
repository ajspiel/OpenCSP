"""
Stage ``celestial_vector_plots`` — 3-D vector plot per pixel (slow; optional).

Wraps ``celestial_vectors.plotting_pixel_transition_vectors_decoupled_mp``.
Output: ``8_pixel_vector_information/<key>/celestial_vector_plots/``.

Tunable (``[stage.celestial_vector_plots]``): ``batch_size`` (1000).
Reads the celestial *data* checkpoint of the same level (per-level file, falling back to the
legacy shared file for levels completed by the original driver).
"""

from __future__ import annotations

from ..core.stage import LevelSource, Stage
from ._common import need_file, s


class CelestialVectorPlotsStage(Stage):
    name = "celestial_vector_plots"
    title = "Celestial vector plots"
    description = "Per-pixel celestial vector plots. Useful but not required downstream."
    requires = ("celestial_vectors",)
    level_source = LevelSource.ANALYSIS
    legacy_toggle_keys = ("celestial_vectors_plots",)
    required_settings = ("celestial_object",)

    def missing_inputs(self, ctx, level):
        return need_file(ctx.layout.celestial_file(level), "celestial vector data")

    def run_unit(self, ctx, level):
        import contrib.app.LookFast.celestial_vectors as astro_math

        lay = ctx.layout
        astro_math.plotting_pixel_transition_vectors_decoupled_mp(
            data_location=s(lay.celestial_file(level)),
            checkpoint_folder=s(lay.checkpoint_folder),
            checkpoint_data_file=lay.module_checkpoint_for_read("celestial_vector_data_checkpoint_mp.json", level),
            checkpoint_plot_file=ctx.module_checkpoint("celestial_vector_plots_checkpoint_mp.json", level),
            celestial_object=ctx.config.get("celestial_object"),
            output_folder_img=s(lay.celestial_plots_folder(level)),
            batch_size=self.tunable(ctx, "batch_size", 1000),
        )
        return {"output": s(lay.celestial_plots_folder(level))}
