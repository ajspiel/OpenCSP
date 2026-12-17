# lookfast_pipeline

`lookfast_pipeline` is an object-oriented, checkpointed driver for LookFast processing. It
replaces `../lookfast_main_VCLI_argparse.py` and `../lookfast_main_batch_select.py`, which are left
**untouched** as reference.

What it gives you:

- **Resume.** Every unit of work (one stage × one level) is checkpointed as soon as it finishes.
  An interrupted run continues where it stopped.
- **Incremental levels.** Add an analysis fraction to an existing run, and only the new level is
  processed: `--add-analysis-fractions 0.4`.
- **Partial runs.** `--only`, `--from`/`--to`, `--skip`, `--levels`, `--force`.
- **Plot scenarios.** Re-plot with a new plot-settings file into a separate folder:
  `--only opencsp_plots --plot-settings new.ini --scenario v2`.
- **Compatible.** Your existing INI files and existing output folders work as they are. The
  original checkpoint is migrated automatically, and a backup is kept.
- **Modular.** Each processing section is a small `Stage` class. Stages never share in-memory
  variables, and processing modules are imported only when their stage actually runs.

---

## Quick start

Run everything from the **OpenCSP repository root**, so the `contrib.` imports resolve:

```bash
cd /path/to/OpenCSP

# 1. See what would run (read-only)
python -m contrib.app.LookFast.lookfast_pipeline plan -s contrib/app/LookFast/my_settings.ini

# 2. Run it (resumes automatically if interrupted)
python -m contrib.app.LookFast.lookfast_pipeline run -s contrib/app/LookFast/my_settings.ini

# 3. Check progress at any time
python -m contrib.app.LookFast.lookfast_pipeline status -s contrib/app/LookFast/my_settings.ini
```

If you leave out `-s` in a terminal, a file dialog opens, as it did with the original script.

## Everyday recipes

| I want to… | Command (after `python -m contrib.app.LookFast.lookfast_pipeline`) |
|---|---|
| Run or resume everything enabled | `run -s my.ini` |
| Preview without running | `plan -s my.ini` (or `run ... --dry-run`) |
| Add analysis fraction 0.4 to a finished run | `run -s my.ini --add-analysis-fractions 0.4` |
| Add a camera-intensity level only | `run -s my.ini --add-cam-fractions 0.3` |
| Re-plot with a new plot-settings file, keeping the old plots | `run -s my.ini --only opencsp_plots --plot-settings new_plots.ini --scenario plots_v2` |
| Run one stage (and anything it still needs) | `run -s my.ini --only camera_adjust --with-deps` |
| Run a slice of the pipeline | `run -s my.ini --from celestial_vectors --to camera_adjust` |
| Redo one stage for one level | `run -s my.ini --only pixel_transition_plots --levels 50 --force` |
| Skip slow plot stages this time | `run -s my.ini --skip pixel_transition_plots,celestial_vector_plots` |
| Override a setting for one run | `run -s my.ini --set camera_time_shift="(0,0,5)"` |
| Change a stage tunable | `run -s my.ini --stage-set coverage_maps.batch_size=2000` |
| Forget progress so a unit re-runs | `reset -s my.ini --stage camera_adjust --level 50` |
| Process many INI files | `batch a.ini b.ini c.ini` (no arguments = file dialog) |
| List stages and their dependencies | `stages` |

The full cookbook, with explanations, is in [docs/USAGE.md](docs/USAGE.md).

## The stages (in execution order)

| Stage | Levels | Requires | What it wraps |
|---|---|---|---|
| `preprocessing` *(off by default)* | – | – | `lookfast_preprocessing_references` (interactive regions) |
| `frame_extraction` | – | – | `interactive_video_select` |
| `coverage_maps` | cam | frame_extraction | `coverage_map_mp` |
| `accelerated_video` | – | – | `lookback_tools.accelerate_video_ffmpeg_no_audio` |
| `time_history` | cam | frame_extraction | `time_history_array_mp_npz` |
| `pixel_transitions` | analysis | coverage_maps, time_history | `time_history_transitions_npz_mp` |
| `pixel_transition_plots` | analysis | pixel_transitions | `time_history_transitions_npz_mp` |
| `celestial_vectors` | analysis | pixel_transitions | `celestial_vectors` |
| `celestial_vector_plots` | analysis | celestial_vectors | `celestial_vectors` |
| `camera_adjust` | analysis | coverage_maps, celestial_vectors | `lookfast_camera_adjust_V2_module` |
| `opencsp_plots` *(WIP, scenario-aware)* | analysis | camera_adjust | `lookfast_plotting_opencsp_standard` |
| `pointing_estimate` | analysis | pixel_transitions | `lookfast_pointing_estimate_V1` |

*cam* stages run once per `cam_intensity_fractions` level. *analysis* stages run once per
`analysis_fractions` level.

## Directory structure

```
lookfast_pipeline/
├── README.md               ← you are here
├── __main__.py             ← `python -m ...lookfast_pipeline`
├── cli.py                  ← commands: run / plan / status / reset / stages / batch
├── config/                 ← settings: INI parsing, levels, typed LookFastConfig   (README inside)
├── core/                   ← framework: layout, checkpoints, Stage, registry, pipeline (README inside)
├── stages/                 ← one thin wrapper per processing section               (README inside)
├── docs/
│   ├── USAGE.md            ← CLI cookbook
│   ├── CONFIG_REFERENCE.md ← every settings key
│   ├── CHECKPOINTS.md      ← checkpoint format, resume, migration, reset
│   ├── ADDING_A_STAGE.md   ← extend the pipeline
│   ├── MIGRATION.md        ← old script → new commands
│   └── KNOWN_BUGS.md       ← bugs found in the original driver/modules and their status
├── examples/settings_sectioned_example.ini
└── test/                   ← pytest suite (no mocking; data-dependent tests skip) (README inside)
```

## How it fits together

```
 settings.ini ─┐
 CLI overrides ┴─► LookFastConfig ──► RunContext ──► Pipeline.plan ──► Pipeline.run
   (config/)                          │  layout          (core/)          │
                                      │  checkpoint                       ├─► Stage.run_unit(ctx, level)
                                      │  scenario                         │      (stages/, lazy imports of
                                      │  lazy helpers                     │       the original modules)
                                      ▼                                   ▼
                          <primary_folder>/0_checkpoints/lookfast_pipeline_checkpoint.json
```

- **config** turns INI text plus CLI flags into an immutable, typed `LookFastConfig`. Validation is
  lazy: a plots-only run does not need site coordinates.
- **core** knows nothing about LookFast science. It schedules units, checks dependencies, saves
  progress after each unit, and applies the error policy.
- **stages** each declare `requires`, `level_source`, `required_settings` and `missing_inputs`,
  and implement `run_unit` (or `run_batch`). Each one makes the same call the original driver
  made; the only changes are the fixes listed in KNOWN_BUGS.md.

## Important behaviour changes vs. the original driver

Each of these is a bug fix. Details are in [docs/KNOWN_BUGS.md](docs/KNOWN_BUGS.md).

1. **`camera_time_shift` is really (hours, minutes, seconds).** The original applied
   days/seconds/microseconds. Results only change if your shift is non-zero.
2. **Negative latitude/longitude conversion is corrected.** For example
   `(-106, 30, 34.90)` → −106.5097°, where the original gave −105.4903°. For a run that is
   **already partly processed** with the original driver, set `dms_convention = legacy` in its
   INI, so new levels stay consistent with the levels already computed.
3. **Each level has its own module checkpoint files** (`*_checkpoint_mp_<level>.json`). Adding a
   level now really processes it.
4. **OpenCSP plots** need the new optional `opencsp_mirror_configuration` key. Without it, the
   stage is recorded as *skipped* with a reason. Plot failures are recorded as *failed* and
   retried on the next run, instead of being marked complete.
5. Logs go to `<primary_folder>/0_checkpoints/logs/<run_id>.log`, not `<cwd>/error_logs`.

## Running the tests

```bash
cd /path/to/OpenCSP
python -m pytest contrib/app/LookFast/lookfast_pipeline/test -rs
```

The framework tests use only the standard library and pytest. Tests that need LookFast data, or
numpy/OpenCV/OpenCSP, are **skipped with a stated reason**; they never report "passed" without
running. To enable them, see [test/README.md](test/README.md).
