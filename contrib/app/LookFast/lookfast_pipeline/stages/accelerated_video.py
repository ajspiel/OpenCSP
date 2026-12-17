"""
Stage ``accelerated_video`` — sped-up copy of the video for presentations / quick QA.

Tunable (``[stage.accelerated_video]``): ``accel_factor`` (10).
Output: ``5_accelerated_test_video/<factor>x_accelerated_test_video.MOV``.
"""

from __future__ import annotations

from ..core.stage import LevelSource, Stage
from ._common import need_file, s


class AcceleratedVideoStage(Stage):
    name = "accelerated_video"
    title = "Accelerated video"
    description = "Optional sped-up video (ffmpeg, no audio)."
    level_source = LevelSource.NONE
    required_settings = ("og_video_path",)

    def missing_inputs(self, ctx, level):
        try:
            return need_file(ctx.layout.video_copy, "video copy")
        except ValueError as e:
            return [str(e)]

    def run_unit(self, ctx, level):
        import contrib.app.LookFast.lookback_tools as lbt

        factor = self.tunable(ctx, "accel_factor", 10)
        out = ctx.layout.folder("5_accelerated_test_video") / f"{factor}x_accelerated_test_video.MOV"
        lbt.accelerate_video_ffmpeg_no_audio(input_path=s(ctx.layout.video_copy), output_path=s(out), playback_speed=factor)
        return {"output": s(out)}
