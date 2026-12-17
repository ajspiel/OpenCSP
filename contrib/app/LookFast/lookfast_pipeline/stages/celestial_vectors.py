"""
Stage ``celestial_vectors`` — celestial-vector solutions from each pixel's transition times.

Wraps ``celestial_vectors.extract_pixel_timing_and_celestial_vectors_parallel``.
Output: ``8_pixel_vector_information/<key>/celestial_vector_data_mask_<key>.json.gz``.

Tunable (``[stage.celestial_vectors]``): ``batch_size`` (5000).

Driver fixes
    * ``camera_time_shift`` is (hours, minutes, seconds) — the original built a timedelta of
      (days, seconds, microseconds) (KNOWN_BUGS.md #2).
    * Observer/target DMS -> decimal uses the sign of the degrees (#20). Set
      ``dms_convention = legacy`` to reproduce the original conversion for runs already in progress.
    * Per-level module checkpoint ``celestial_vector_data_checkpoint_mp_<key>.json`` (#13).
"""

from __future__ import annotations

from ..core.stage import LevelSource, Stage
from ._common import need_file, s


class CelestialVectorsStage(Stage):
    name = "celestial_vectors"
    title = "Celestial vectors"
    description = "Sun/moon vector solutions for each pixel's timing data."
    requires = ("pixel_transitions",)
    level_source = LevelSource.ANALYSIS
    legacy_toggle_keys = ("celestial_vectors_data",)
    required_settings = (
        "og_video_path",
        "celestial_object",
        "timezone",
        "observer_lat",
        "observer_long",
        "observer_elevation",
        "target_lat",
        "target_long",
        "target_elevation",
    )

    def missing_inputs(self, ctx, level):
        return need_file(ctx.layout.transitions_file(level), "pixel transitions")

    def run_unit(self, ctx, level):
        import contrib.app.LookFast.celestial_vectors as astro_math

        lay, cfg = ctx.layout, ctx.config
        astro_math.extract_pixel_timing_and_celestial_vectors_parallel(
            celestial_object_name=cfg.get("celestial_object"),
            target_location=cfg.location("target"),
            observer_location=cfg.location("observer"),
            camera_time_shift=cfg.camera_time_shift,
            data_time_zone=cfg.get("timezone"),
            data_location=s(lay.transitions_file(level)),
            video_metadata=ctx.video_metadata(),
            output_folder=s(lay.celestial_folder(level)),
            output_json_name=lay.celestial_file(level).name,
            checkpoint_folder=s(lay.checkpoint_folder),
            checkpoint_file=ctx.module_checkpoint("celestial_vector_data_checkpoint_mp.json", level),
            batch_size=self.tunable(ctx, "batch_size", 5000),
            ephem_path=cfg.get("ephem_path"),
        )
        return {"output": s(lay.celestial_file(level))}
