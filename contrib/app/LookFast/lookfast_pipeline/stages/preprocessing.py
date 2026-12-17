"""
Stage ``preprocessing`` — reference-image region definition (OFF by default).

Ported from the original driver's preprocessing block, which is currently commented out there
(commit de1c688: "add this back in when the reference image processing is actually useful").
Enable with ``preprocessing = True`` in ``[stages]`` (or ``--only preprocessing``).

Behaviour (first match wins):

1. ``reference_images/region_data.json`` already exists -> nothing to do.
2. ``reference_regions_json_path`` exists -> copied to ``reference_images/reference_reginos_json_copy.json``
   (file name kept from the original for compatibility).
3. ``reference_image_path`` exists -> copied, scaled to the video frame size, then the interactive
   region detector is opened.
4. Otherwise the unit is *skipped* (not failed).

Driver fix: the original passed the not-yet-existing scaled image as the *input* to
``scale_image_to_video`` and omitted its required ``video_path`` argument (KNOWN_BUGS.md #13, #17).
"""

from __future__ import annotations

import shutil

from ..core.stage import LevelSource, SkipUnit, Stage
from ._common import s


class PreprocessingStage(Stage):
    name = "preprocessing"
    title = "Reference image preprocessing (interactive)"
    description = "Define mirror regions on a reference photo. Optional; disabled by default."
    level_source = LevelSource.NONE
    enabled_by_default = False

    def run_unit(self, ctx, level):
        ref_dir = ctx.layout.folder("reference_images")
        ref_dir.mkdir(parents=True, exist_ok=True)
        if (ref_dir / "region_data.json").is_file():
            return {"regions": s(ref_dir / "region_data.json")}

        regions = ctx.config.path("reference_regions_json_path")
        if regions is not None and regions.is_file():
            dest = ref_dir / "reference_reginos_json_copy.json"
            if not dest.exists():
                shutil.copy2(regions, dest)
            return {"regions": s(dest)}

        image = ctx.config.path("reference_image_path")
        if image is None or not image.is_file():
            raise SkipUnit("No reference image or reference regions file configured.")

        import contrib.app.LookFast.lookback_tools as lbt
        import contrib.app.LookFast.lookfast_preprocessing_references as lf_pre

        copy = ref_dir / f"reference_image_copy{image.suffix}"
        shutil.copy2(image, copy)
        scaled = ref_dir / f"{image.stem}_scaled_to_video_size{image.suffix}"
        lbt.scale_image_to_video(image_path=s(copy), video_path=s(ctx.layout.video_copy), output_path=s(scaled))
        lf_pre.interactive_region_detection(
            input_image_path=s(scaled),
            output_dir=s(ref_dir),
            RD_canny_edges_gradient=self.tunable(ctx, "canny_edges_gradient", 100),
            RD_canny_non_edges_gradient=self.tunable(ctx, "canny_non_edges_gradient", 50),
            RD_edge_coarse_width=self.tunable(ctx, "edge_coarse_width", 50),
            output_ppt_gen=self.tunable(ctx, "output_ppt_gen", True),
            debug=self.tunable(ctx, "debug", True),
        )
        return {"scaled_image": s(scaled)}
