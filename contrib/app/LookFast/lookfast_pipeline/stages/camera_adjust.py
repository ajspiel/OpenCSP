"""
Stage ``camera_adjust`` — camera model, coordinate alignment, OpenCSP-convention solution sets.

Wraps ``lookfast_camera_adjust_V2_module.main``.
Output: ``9_sofast_data_compare/<key>/mirror_RT_align/mir_solution_set_{1,2}.json.gz`` (+ plots).

Driver fixes
    * Reference pixel always available: read from ``interactive_scrubber_selections.json`` or the
      ``reference_pixel`` setting (the original crashed with NameError on resumed runs; #5).
    * Per-level module checkpoint ``rotate_translate_camera_adjust_checkpoint_<key>.json`` — with the
      shared file every step was skipped for a newly added level (#13).
"""

from __future__ import annotations

from ..core.context import InputMissing
from ..core.stage import LevelSource, Stage
from ._common import need_file, s


class CameraAdjustStage(Stage):
    name = "camera_adjust"
    title = "LookFast camera adjustments"
    description = "Apply the camera model and align data with OpenCSP conventions."
    requires = ("coverage_maps", "celestial_vectors")
    level_source = LevelSource.ANALYSIS
    legacy_toggle_keys = ("lookfast_camera_adjust",)
    required_settings = ("file_camera", "cam_to_optic_reference_distance")

    def missing_inputs(self, ctx, level):
        out = need_file(ctx.layout.celestial_file(level), "celestial vector data")
        for fn in (lambda: ctx.threshold_mask(level), ctx.reference_pixel_key):
            try:
                fn()
            except InputMissing as e:
                out.append(str(e))
        return out

    def run_unit(self, ctx, level):
        import contrib.app.LookFast.lookfast_camera_adjust_V2_module as rt_cam_adjust

        lay = ctx.layout
        set1, set2 = rt_cam_adjust.main(
            camera_obj=ctx.camera(),
            light_mask_path=s(ctx.threshold_mask(level)),
            vec_data_path=s(lay.celestial_file(level)),
            reference_distance_m=float(ctx.config.get("cam_to_optic_reference_distance")),
            reference_pixel_key=ctx.reference_pixel_key(),
            output_directory=s(lay.camera_adjust_folder(level)),
            checkpoint_directory=s(lay.checkpoint_folder),
            checkpoint_file=ctx.module_checkpoint("rotate_translate_camera_adjust_checkpoint.json", level),
        )
        return {"solution_set_1": s(set1), "solution_set_2": s(set2)}
