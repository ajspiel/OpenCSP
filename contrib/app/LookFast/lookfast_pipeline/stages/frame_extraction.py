"""
Stage ``frame_extraction`` — extract video frames and choose the analysis window.

Calls ``interactive_video_select``: if ``start_frame``, ``end_frame`` and ``reference_pixel`` are
all set it runs non-interactively, otherwise the video scrubber GUI opens.

Outputs
    ``1_video_frames/`` (all frames), ``3_specific_cropped_frames/`` (analysis window),
    ``interactive_scrubber_selections.json`` (start/end frame, reference pixel) and, for
    compatibility, ``full_processing_settings.ini``.

Driver fixes
    * ``start_frame = 0`` is honoured (the original treated 0 as "unset").
    * ``scale_image_to_video`` now receives its required ``video_path`` (KNOWN_BUGS.md #17). The
      reference-image copy/scale is a side output not used downstream, so a failure there is
      logged as a warning instead of failing frame extraction.
"""

from __future__ import annotations

import json
import shutil

from ..config.ini_loader import write_ini
from ..core.stage import LevelSource, Stage
from ._common import need_file, s


class FrameExtractionStage(Stage):
    name = "frame_extraction"
    title = "Video frame extraction"
    description = "Extract frames from the video copy and select the frame window / reference pixel."
    level_source = LevelSource.NONE
    legacy_toggle_keys = ("extracted_video_frames", "extract_video_frames")
    required_settings = ("og_video_path",)

    def missing_inputs(self, ctx, level):
        try:
            return need_file(ctx.layout.video_copy, "video copy")
        except ValueError as e:
            return [str(e)]

    def run_unit(self, ctx, level):
        from contrib.app.LookFast.interactive_video_info_extract_ref_pixel import interactive_video_select

        lay, cfg = ctx.layout, ctx.config
        self._reference_image_side_output(ctx)
        details = interactive_video_select(
            video_path=s(lay.video_copy),
            dest_path=s(lay.folder("1_video_frames")),
            frame_subset_dir=s(lay.folder("3_specific_cropped_frames")),
            start_frame=cfg.optional_int("start_frame"),
            end_frame=cfg.optional_int("end_frame"),
            reference_pixel=cfg.reference_pixel,
        )
        lay.scrubber_selections.write_text(json.dumps(details, indent=4, default=str), encoding="utf-8")
        write_ini(
            {**cfg.values, **details},
            lay.full_processing_settings,
            header="Written by lookfast_pipeline frame_extraction (settings + scrubber selections).",
        )
        return {"selections": s(lay.scrubber_selections)}

    def _reference_image_side_output(self, ctx):
        image = ctx.config.path("reference_image_path")
        if image is None or not image.is_file():
            ctx.logger.info("No reference image configured; skipping reference image copy/scale.")
            return
        ref_dir = ctx.layout.folder("reference_images")
        try:
            import contrib.app.LookFast.lookback_tools as lbt

            shutil.copy2(image, ref_dir / "reference_image_backup_copy.jpg")
            lbt.scale_image_to_video(
                image_path=s(image),
                video_path=s(ctx.layout.video_copy),
                output_path=s(ref_dir / "reference_image_scaled_to_video.jpg"),
            )
        except Exception as e:  # noqa: BLE001 - side output only
            ctx.logger.warning("Reference image copy/scale failed (not used downstream): %s", e)
