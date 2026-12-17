# Checkpoints, resume and migration

Progress is recorded at two levels:

1. **Pipeline checkpoint.** `0_checkpoints/lookfast_pipeline_checkpoint.json`, owned by
   `core/checkpoint.py`. It records which *units* (stage × level × scenario) are complete,
   skipped or failed, plus the run history.
2. **Module checkpoints.** `0_checkpoints/*_checkpoint_mp[_<level>].json`, owned by the wrapped
   processing modules. They let a unit that was interrupted part-way resume inside the module
   (for example, already-processed batches or pixels).

## Pipeline checkpoint format (schema v2)

```json
{
  "schema_version": 2,
  "created": "2026-12-16T10:00:00",
  "updated": "2026-12-16T11:42:10",
  "legacy_migration": null,
  "stages": {
    "frame_extraction": {"status": "complete", "completed_at": "...", "seconds": 812.4, "run_id": "20261216_100000"},
    "coverage_maps":    {"levels": {"50": {"status": "complete", "completed_at": "...", "info": {"masks": {...}}},
                                    "40": {"status": "complete", ...}}},
    "opencsp_plots":    {"scenarios": {"default":  {"levels": {"50": {"status": "skipped", "at": "...",
                                                                       "message": "opencsp_mirror_configuration is not set ..."}}},
                                       "plots_v2": {"levels": {"50": {"status": "complete", ...}}}}}
  },
  "runs": [
    {"run_id": "20261216_100000", "started": "...", "finished": "...", "status": "complete",
     "argv": ["..."], "settings": "C:/.../my.ini", "scenario": "default",
     "planned": {"coverage_maps": ["50", "40"]}, "counts": {"complete": 9, "skipped": 1}}
  ]
}
```

| Status | Meaning | Re-run next time? |
|---|---|---|
| `complete` | finished successfully | no (unless `--force`) |
| `skipped` | the stage chose not to run (`SkipUnit`), for example an optional input is unset | yes |
| `failed` | an exception was raised; the message is stored | yes |

Every update is written **atomically**: a temporary file in the same folder, then a rename. A
crash or power loss can therefore never leave a half-written checkpoint. On network shares the
rename is retried briefly if the file is locked.

## Per-level module checkpoints

The original driver passed the **same** module checkpoint file to every level. Modules that record
"processed batches/pixels" then treated a newly added level as already done (KNOWN_BUGS #13). The
pipeline now passes a level-specific name:

| Module checkpoint | Name used by the pipeline |
|---|---|
| `coverage_map_mp_checkpoint.json` | unchanged (the module tracks thresholds itself) |
| `time_history_array_checkpoint_mp.json` | unchanged (keyed by level inside) |
| `time_history_transition_checkpoint_mp.json` | `..._<level>.json` |
| `pixel_timing_plots_checkpoint_mp.json` | `..._<level>.json` |
| `celestial_vector_data_checkpoint_mp.json` | `..._<level>.json` (plots read the legacy shared file for levels completed by the original driver) |
| `celestial_vector_plots_checkpoint_mp.json` | `..._<level>.json` |
| `rotate_translate_camera_adjust_checkpoint.json` | `..._<level>.json` |

## Migration from the original driver

When `lookfast_pipeline_checkpoint.json` does not exist but `lookback_main_checkpoint.json` does,
the pipeline converts it on first load:

- `lookback_main_checkpoint.json` is copied to `lookback_main_checkpoint.json.legacy.bak`. The
  original is **not modified**, so the old script can still resume its own run.
- Non-level steps (`extracted_video_frames`, `accelerated_video`, `preprocessing`) become
  `complete`.
- Level lists (`coverage_maps_levels`, …, `pointing_estimate_levels`) become per-level
  `complete` records. Floats and keys are both understood, and nested lists are flattened.
- `opencsp_backend_plots_levels` is **not** imported. The original marked those levels complete
  even though plotting always failed (KNOWN_BUGS #7). They show as pending.
- A level stage listed in `Completed_Steps` with no level list is **not** marked complete; its
  levels are checked again.
- A report is stored under `legacy_migration` and printed at the start of the run.

After migration, the two checkpoints are independent. Use one driver per primary folder from then
on.

**Consistency tip.** If that run used negative latitudes or longitudes, add
`dms_convention = legacy` to its INI before adding new levels, so the new levels use the same
(incorrect) site coordinates as the existing ones. For a clean result, re-run the
celestial-dependent stages with `--force` and `signed` coordinates instead (KNOWN_BUGS #20).

## Resetting

```bash
$LF reset -s my.ini --stage camera_adjust                 # all levels
$LF reset -s my.ini --stage camera_adjust --level 50      # one level
$LF reset -s my.ini --stage opencsp_plots --scenario v2   # one scenario
```

`reset` edits only the pipeline checkpoint. Output files and module checkpoints are kept, so the
module may resume or skip work. For a full recompute, also delete the matching module checkpoint
(and, if needed, the outputs). Alternatively, `run --only STAGE --levels L --force` redoes a unit
without forgetting its history first.

## Run history and logs

- `runs` in the checkpoint keeps one entry per `run`: argv, settings file, scenario, planned units,
  counts and final status (`complete`, `failed` or `interrupted`).
- `0_checkpoints/runs/<run_id>_effective_settings.ini` is the exact merged settings (INI plus CLI)
  used for that run. You can pass it back with `-s` to reproduce the run.
- `0_checkpoints/logs/<run_id>.log` is the DEBUG log, including full tracebacks of failures.
