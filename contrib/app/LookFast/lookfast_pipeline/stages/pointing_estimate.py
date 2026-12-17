"""
Stage ``pointing_estimate`` — time-based beamlet pointing estimate (work in progress upstream).

Wraps ``lookfast_pointing_estimate_V1.pointing_estimate``.
Output: ``10_pointing_estimate/<key>/``.

Settings: ``ideal_time_spot_cross_camera``, ``timezone``, ``cam_to_optic_reference_distance``,
``ideal_spot_center`` / ``_axis_ratio`` / ``_axis_orientation_angle`` / ``_traverse_direction``,
``sun_diameter_pad_multi`` (1.2). ``camera_time_shift`` fix applies here too (KNOWN_BUGS.md #2).
"""

from __future__ import annotations

from ..core.stage import LevelSource, Stage
from ._common import need_file, s


class PointingEstimateStage(Stage):
    name = "pointing_estimate"
    title = "Pointing estimate"
    description = "Time-based pointing estimate from pixel transition timing."
    requires = ("pixel_transitions",)
    level_source = LevelSource.ANALYSIS
    required_settings = ("og_video_path", "ideal_time_spot_cross_camera", "timezone", "cam_to_optic_reference_distance")

    def missing_inputs(self, ctx, level):
        return need_file(ctx.layout.transitions_file(level), "pixel transitions")

    def run_unit(self, ctx, level):
        import contrib.app.LookFast.lookfast_pointing_estimate_V1 as pointing_math

        lay, cfg = ctx.layout, ctx.config
        pointing_math.pointing_estimate(
            timing_data_path=s(lay.transitions_file(level)),
            video_path=s(lay.video_copy),
            output_dir=s(lay.pointing_folder(level)),
            camera_time_shift=cfg.camera_time_shift,
            ideal_time_local=cfg.ideal_spot_cross_time,
            ref_distance=float(cfg.get("cam_to_optic_reference_distance")),
            timezone=cfg.get("timezone"),
            ideal_spot_parameters=cfg.ideal_spot_details,
            sun_diam_pad_mul=cfg.get("sun_diameter_pad_multi", 1.2),
        )
        return {"output": s(lay.pointing_folder(level))}
