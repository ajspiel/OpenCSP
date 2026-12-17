# Migrating from `lookfast_main_VCLI_argparse.py`

Nothing has to be converted. Point the new CLI at the same INI and the same primary folder.

## Command equivalents

| Original | New |
|---|---|
| `python -m contrib.app.LookFast.lookfast_main_VCLI_argparse -s my.ini` | `python -m contrib.app.LookFast.lookfast_pipeline run -s my.ini` |
| run with no `-s` (file dialog) | `... run` (same dialog) |
| `python -m contrib.app.LookFast.lookfast_main_batch_select` | `... batch` (same multi-file dialog), or `... batch a.ini b.ini` |
| edit INI toggles to run one section | `... run -s my.ini --only coverage_maps` (no INI edit) |
| add a level to `analysis_fractions` and rerun (did not work, KNOWN_BUGS #8) | `... run -s my.ini --add-analysis-fractions 0.4` |
| change `opencsp_plotting_settings` and rerun (overwrote or did nothing) | `... run -s my.ini --only opencsp_plots --plot-settings new.ini --scenario v2` |
| `--run-coverage-maps / --no-run-coverage-maps` | `--enable coverage_maps` / `--disable coverage_maps` |
| `-sat-levels ...` / `-ana-levels ...` | `--cam-fractions 0.5 0.4` / `--analysis-fractions 0.5` |
| `-c-shift ...`, `-obs-lat ...`, any other setting flag | `--set camera_time_shift="(0,0,5)"`, `--set observer_lat="(34,57,44.56)"` |
| `-ref_rgns PATH` (ignored, KNOWN_BUGS #9) | `--set reference_regions_json_path=PATH` |
| delete entries from `lookback_main_checkpoint.json` by hand | `... reset -s my.ini --stage X [--level L]` |

## INI compatibility

- Flat `[DEFAULT]` files are read as they are. Toggle names `extracted_video_frames`,
  `celestial_vectors_data`, `celestial_vectors_plots`, `lookfast_camera_adjust` and
  `opencsp_backend_plots` are all still recognised.
- **New optional keys:** `opencsp_mirror_configuration` and `dms_convention`. Per-stage tunables go
  in `[stage.<name>]` sections. Sections are allowed but not required.
- Values like `ideal_spot_axis_ratio = 1` are now the integer `1`; the original turned them into
  `True`.

## Existing output folders

- Folder names are identical, so outputs written by the original driver are found and reused.
- `lookback_main_checkpoint.json` is migrated automatically on first use (backup kept, original
  untouched). See [CHECKPOINTS.md](CHECKPOINTS.md#migration-from-the-original-driver).
- OpenCSP plot levels recorded by the old driver are shown as pending, because they were never
  actually produced (KNOWN_BUGS #7).

## Results that can differ (bug fixes)

| Change | When it matters | How to keep old behaviour |
|---|---|---|
| `camera_time_shift` is (h, m, s) | non-zero shift | not offered; the old behaviour was wrong |
| signed DMS conversion | negative latitude or longitude (every NSTTF run: longitude −106°) | `dms_convention = legacy` |
| per-level module checkpoints | adding levels to an existing run | not needed |

## Checklist for your first run

1. `... plan -s my.ini` on a **copy** of an existing primary folder (`--primary-folder` pointing at
   the copy). Check that the migration report lists the levels you expect as done.
2. Decide on `dms_convention` for that run (see above).
3. Run one inexpensive stage, for example `--only accelerated_video --force`, to confirm the
   environment (ffmpeg, imports).
4. Run `--add-analysis-fractions <new level> --to celestial_vectors` and compare against the
   original outputs for an existing level.
5. Report anything unexpected. Every run's log is in `0_checkpoints/logs/`.
