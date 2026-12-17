"""
Stage ``pixel_transition_plots`` — timing plot for every pixel (slow for large masks; optional).

Wraps ``time_history_transitions_npz_mp.create_timing_plots_json_parallel``.
Output: ``7_pixel_timing_interrogation/pixel_timing_plots/<key>/``.
Per-level module checkpoint ``pixel_timing_plots_checkpoint_mp_<key>.json`` (KNOWN_BUGS.md #13).
"""

from __future__ import annotations

from ..core.stage import LevelSource, Stage
from ._common import need_file, s


class PixelTransitionPlotsStage(Stage):
    name = "pixel_transition_plots"
    title = "Pixel transition plots"
    description = "Per-pixel timing plots. Useful but not required downstream."
    requires = ("pixel_transitions",)
    level_source = LevelSource.ANALYSIS

    def missing_inputs(self, ctx, level):
        return need_file(ctx.layout.transitions_file(level), "pixel transitions")

    def run_unit(self, ctx, level):
        import contrib.app.LookFast.time_history_transitions_npz_mp as transitions

        lay = ctx.layout
        transitions.create_timing_plots_json_parallel(
            compiled_json=s(lay.transitions_file(level)),
            output_folder=s(lay.transition_plots_folder(level)),
            source_image_folder=s(lay.folder("3_specific_cropped_frames")),
            checkpoint_folder=s(lay.checkpoint_folder),
            checkpoint_file=ctx.module_checkpoint("pixel_timing_plots_checkpoint_mp.json", level),
        )
        return {"output": s(lay.transition_plots_folder(level))}
