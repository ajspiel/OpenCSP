"""
Stage ``coverage_maps`` — binary coverage maps per camera-intensity level.

Wraps ``coverage_map_mp.construct_binary_maps_parallel`` (all pending levels in one call, as the
module is designed for). Writes ``threshold_bmap_mask_paths.json`` for compatibility with the
original driver; downstream stages locate masks through ``ctx.threshold_mask(level)`` instead.

Tunables (``[stage.coverage_maps]``): ``batch_size`` (1000), ``max_workers`` (4).

Driver fix: the original skip condition was inverted (ran when disabled, skipped when enabled;
KNOWN_BUGS.md #4). Module note: adding a level makes the module reprocess every frame for the
union of thresholds (documented module behaviour).
"""

from __future__ import annotations

import json

from ..core.stage import LevelSource, Stage
from ._common import need_nonempty_dir, s


class CoverageMapsStage(Stage):
    name = "coverage_maps"
    title = "Coverage maps"
    description = "Pixels exceeding each intensity fraction across all analysis frames."
    requires = ("frame_extraction",)
    level_source = LevelSource.CAM
    batch_levels = True

    def missing_inputs(self, ctx, level):
        return need_nonempty_dir(ctx.layout.folder("3_specific_cropped_frames"), "analysis frames")

    def run_batch(self, ctx, levels):
        import contrib.app.LookFast.coverage_map_mp as cvg_map

        lay = ctx.layout
        cvg_map.construct_binary_maps_parallel(
            image_folder=s(lay.folder("3_specific_cropped_frames")),
            output_folder=s(lay.folder("4_coverage_map")),
            checkpoint_folder=s(lay.checkpoint_folder),
            threshold_fractions=[l.fraction for l in levels],
            batch_size=self.tunable(ctx, "batch_size", 1000),
            max_workers=self.tunable(ctx, "max_workers", 4),
            checkpoint_file="coverage_map_mp_checkpoint.json",
        )
        compiled = sorted(p for p in lay.folder("4_coverage_map").iterdir() if p.is_file() and "compiled" in p.name)
        lay.threshold_mask_index.write_text(json.dumps([s(p) for p in compiled], indent=4), encoding="utf-8")
        masks = {l.key: s(ctx.threshold_mask(l)) for l in levels}  # raises if a level produced no mask
        return {"masks": masks}
