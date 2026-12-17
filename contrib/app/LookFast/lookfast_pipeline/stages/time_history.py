"""
Stage ``time_history`` — per-pixel binary time-history arrays per camera-intensity level.

Wraps ``time_history_array_mp_npz.create_binary_pixel_array_parallel_with_multiprocessing``
(all pending levels in one call). Output: ``6_time_history_output/<module_key>/*.npz``.

Tunables (``[stage.time_history]``): ``batch_size`` (500), ``overlap`` (1), ``num_workers`` (4).
"""

from __future__ import annotations

from ..core.stage import LevelSource, Stage
from ._common import need_nonempty_dir, s


class TimeHistoryStage(Stage):
    name = "time_history"
    title = "Time history arrays"
    description = "Binary pixel-state arrays over time for each intensity fraction (memory hungry)."
    requires = ("frame_extraction",)
    level_source = LevelSource.CAM
    batch_levels = True

    def missing_inputs(self, ctx, level):
        return need_nonempty_dir(ctx.layout.folder("3_specific_cropped_frames"), "analysis frames")

    def run_batch(self, ctx, levels):
        import contrib.app.LookFast.time_history_array_mp_npz as time_hist

        lay = ctx.layout
        time_hist.create_binary_pixel_array_parallel_with_multiprocessing(
            image_folder_path=s(lay.folder("3_specific_cropped_frames")),
            percentages=[l.fraction for l in levels],
            output_folder=s(lay.folder("6_time_history_output")),
            checkpoint_folder=s(lay.checkpoint_folder),
            batch_size=self.tunable(ctx, "batch_size", 500),
            overlap=self.tunable(ctx, "overlap", 1),
            checkpoint_file="time_history_array_checkpoint_mp.json",
            num_workers=self.tunable(ctx, "num_workers", 4),
        )
        return {"folders": {l.key: s(lay.time_history_folder(l)) for l in levels}}
