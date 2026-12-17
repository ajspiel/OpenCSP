# Known bugs — original driver and wrapped modules

These bugs were found while refactoring `lookfast_main_VCLI_argparse.py`, as of commit `de1c688`.
The original files are left untouched and still contain them.

**Policy.** Bugs in the *driver* layer (orchestration, checkpoints, CLI, settings parsing, and how
modules are called) are fixed in `lookfast_pipeline`. Bugs *inside* the wrapped processing
modules are only documented here, under "Module bugs". They are left for the per-module
refactors.

Status legend:
- **fixed (pipeline)** — fixed in `lookfast_pipeline`.
- **fixed (de1c688)** — you already fixed it in the original driver.
- **open (module)** — documented only.

## Driver bugs

| # | Where (original) | Bug | Effect | Status / where fixed |
|---|---|---|---|---|
| 1 | `validate_args` | `for name in "ideal_time_spot_cross_camera"` iterated characters | `AttributeError` on every run | fixed (de1c688); pipeline: `LookFastConfig.validate_static` |
| 2 | `main`, L491 | `timedelta(h, m, s)` = `timedelta(days, seconds, µs)` | any non-zero camera time shift wrong (1 h → 1 day) | **fixed (pipeline)** `config/schema.py::hms_to_timedelta` |
| 3 | `main`, L534-606 | preprocessing / frame extraction in one `if/elif/else` | frame extraction skipped whenever preprocessing branch ran | fixed (de1c688); pipeline: separate stages |
| 4 | `main`, L641 | coverage-maps skip condition inverted | ran when disabled, skipped when enabled | **fixed (pipeline)** generic toggle + checkpoint logic |
| 5 | `main` | `thresh_maps_paths`, `reference_pixel_key` only defined on some paths | `NameError` on resumed runs | **fixed (pipeline)** `RunContext.threshold_mask()`, `reference_pixel_key()` read from disk |
| 6 | `main`, L457/L1005 | `opencsp_backend_plots_levels` missing from new checkpoint | `KeyError` on first run reaching plots | **fixed (pipeline)** checkpoint v2 |
| 7 | `main`, L1021 | plotting called with 3 of 4 args and a *path* instead of a dict; exception swallowed; level marked complete | plots never produced, yet recorded as done | **fixed (pipeline)** `stages/opencsp_plots.py` (loads dict, passes `opencsp_mirror_configuration`, records failures). Legacy `opencsp_backend_plots_levels` are not migrated. |
| 8 | `main`, L697+ | `"<stage>" in Completed_Steps or ...` checked before new levels | adding an analysis fraction never ran anything downstream | **fixed (pipeline)** per-level checkpoint units |
| 9 | `build_parser` | `dest="reference__regions_json_path"` (double underscore) | `-ref_rgns` ignored; crash when key absent from INI | **fixed (pipeline)** new CLI (`--set reference_regions_json_path=...`) |
| 10 | INI vs parser | INI `extracted_video_frames`, code reads `extract_video_frames` | INI toggle had no effect | **fixed (pipeline)** both accepted as legacy toggle keys |
| 11 | `build_parser` | no `type=` on arguments | CLI lists/tuples/numbers arrived as strings; `-ana-levels 0.4` iterated characters | **fixed (pipeline)** CLI values parsed with INI rules / level parser |
| 12 | `parse_value` | `"1"`/`"0"` → `True`/`False` | `ideal_spot_axis_ratio = 1` → `True`; `start_frame = 0` → `False` (→ interactive) | **fixed (pipeline)** `config/ini_loader.py::parse_value`, `optional_int` |
| 13 | preprocessing / module checkpoints | reference image scaled from a non-existent path; **stage modules share one checkpoint file across levels** | scaling fails; a new level is skipped as "already processed" in transitions, timing plots, celestial data/plots, camera adjust | **fixed (pipeline)** correct source path; per-level module checkpoint names (`*_<key>.json`) |
| 14 | `main`, L739 | mask matched by substring (`"10"` in `"100"`); 0 matches → `IndexError` | wrong mask or crash | **fixed (pipeline)** exact name match, clear error (`RunLayout.coverage_mask_candidates`) |
| 15 | `validate_args` | range/subset checks before required check; raw-value comparison (`0.5` ≠ `"50"`) | `TypeError`s, valid spellings rejected | **fixed (pipeline)** `Level` value object, `validate_static` |
| 16 | `main`, L400-420 | interactive dialogs unreachable (validation rejects `None` first); non-existent `og_video_path` accepted | dead code; late failure | **fixed (pipeline)** dialogs before validation; missing video reported up front |
| 17 | `main` | `lbt.scale_image_to_video(image_path, video_path, output_path)` called without `video_path` | `TypeError` whenever a reference image is set | **fixed (pipeline)** `stages/frame_extraction.py`, `stages/preprocessing.py` |
| 18 | driver vs modules | modules name outputs `int(f*100)` (0.29 → `28`); driver rounds (`29`) | driver cannot find module outputs for some fractions | **fixed (pipeline)** `Level.module_key` used for module-named paths (warning logged) |
| 19 | INI parsing | inline comments not stripped; worked only because `ast.literal_eval` ignores `#…` | values with a comma in the comment parsed as lists | **fixed (pipeline)** `inline_comment_prefixes=("#",)` |
| 20 | `lbt.lat_long_to_decimal` (called by driver) | `d + m/60 + s/3600` with negative `d` | observer/target longitude −106°30′35″ → **−105.49°** instead of −106.51° | **fixed (pipeline)** `dms_to_decimal(..., "signed")`. Set `dms_convention = legacy` to reproduce the old values for runs already in progress. |

Minor issues, also fixed in the pipeline:
- `Completed_Steps` accumulated duplicates.
- Checkpoint levels were stored with mixed types.
- "Time to complete" messages logged cumulative time (stage durations are now recorded per unit).
- The pointing stage's log message said "Celestial Vector".
- `rt_cam_adjust` was imported twice.
- The file-dialog filter had a typo (`*.png;*.gif`).
- The error message referred to `--settings_path`.
- Batch sizes, workers and `accel_factor` were hard-coded (now `[stage.*]` tunables).
- `full_processing_settings.ini` was only written after frame extraction (every run now writes `0_checkpoints/runs/<run_id>_effective_settings.ini`).

## Module bugs (open — for the per-module refactors)

| # | Module | Issue |
|---|---|---|
| M1 | `coverage_map_mp` | Adding a threshold reprocesses every frame for the union of thresholds. Level keys use `int(f*100)` (see #18). |
| M2 | `time_history_transitions_npz_mp` | `processed_batches` lives in one checkpoint file per call. The driver now passes per-level names, but the module would still mix levels if it were called directly with a shared name. `zip(npz_files, json_files)` assumes the two sorted lists align. |
| M3 | `celestial_vectors` | `extract_..._parallel` returns early if the output file exists, even when it is incomplete. `processed_pixels` lists grow large and are searched linearly. |
| M4 | `lookfast_camera_adjust_V2_module.main` | Its step checkpoint (`Lookfast_RT_Alignment`) is not level-aware (handled by per-level names in the driver). |
| M5 | `lookfast_plotting_opencsp_standard` | Work in progress. `visualize_heliostat` calls `.show()`, which blocks in batch runs. Expects `solution_set["slopes"]` with a `.T` (numpy array). |
| M6 | `lookback_tools.lat_long_to_decimal` | Wrong sign handling for negative degrees (#20). Other callers of this function are still affected. |
| M7 | `lookback_tools.custom_serializer` (de1c688) | Tuples are written as JSON lists, so the type is lost on round-trip. The pipeline accepts lists where tuples are expected. |
| M8 | `interactive_video_info_extract_ref_pixel` | The docstring says `reference_pixel` is `(col, row)`, but the code treats it as `(row, col)`. |
