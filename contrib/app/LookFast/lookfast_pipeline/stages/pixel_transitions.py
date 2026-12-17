"""
Stage ``pixel_transitions`` — on/off transition times for every pixel inside the level's mask.

Wraps ``time_history_transitions_npz_mp.analyze_pixel_brightness_parallel_npz``.
Output: ``7_pixel_timing_interrogation/<key>/time_history_transition_parallel_<key>_final.json.gz``.

Driver fixes
    * Mask found by exact file name, error on 0 or >1 matches (KNOWN_BUGS.md #14).
    * Reads the time-history folder the module actually wrote (``module_key``; #18).
    * Per-level module checkpoint ``time_history_transition_checkpoint_mp_<key>.json`` — the shared
      file made a new level skip every batch (#13).
"""

from __future__ import annotations

from ..core.context import InputMissing
from ..core.stage import LevelSource, Stage
from ._common import need_nonempty_dir, s


class PixelTransitionsStage(Stage):
    name = "pixel_transitions"
    title = "Pixel transitions"
    description = "Transition timing for each pixel in the analysis mask."
    requires = ("coverage_maps", "time_history")
    level_source = LevelSource.ANALYSIS

    def missing_inputs(self, ctx, level):
        out = need_nonempty_dir(ctx.layout.time_history_folder(level), "time history arrays", "*.npz")
        try:
            ctx.threshold_mask(level)
        except InputMissing as e:
            out.append(str(e))
        return out

    def run_unit(self, ctx, level):
        import cv2
        import numpy as np

        import contrib.app.LookFast.time_history_transitions_npz_mp as transitions

        lay = ctx.layout
        mask_raw = cv2.imread(s(ctx.threshold_mask(level)), cv2.IMREAD_GRAYSCALE)
        bright = np.argwhere(mask_raw == np.max(mask_raw))
        pixel_locs = [(y, x) for y, x in bright]
        transitions.analyze_pixel_brightness_parallel_npz(
            npz_folder=s(lay.time_history_folder(level)),
            pixel_locations=pixel_locs,
            output_folder=s(lay.transitions_folder(level)),
            final_output_file=lay.transitions_file(level).name,
            checkpoint_folder=s(lay.checkpoint_folder),
            checkpoint_file_name=ctx.module_checkpoint("time_history_transition_checkpoint_mp.json", level),
        )
        return {"pixels": len(pixel_locs), "output": s(lay.transitions_file(level))}
