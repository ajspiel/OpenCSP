# Usage cookbook

All commands are run from the **OpenCSP repository root**:

```bash
LF="python -m contrib.app.LookFast.lookfast_pipeline"
$LF <command> [options]
$LF <command> --help        # every option for that command
```

The examples below use `$LF` as shorthand. On Windows PowerShell, type the full
`python -m contrib.app.LookFast.lookfast_pipeline` instead.

---

## 1. Concepts in one minute

- **Primary INI.** One settings file describes one dataset and analysis: paths, levels, site,
  pointing parameters and stage toggles. Your existing INI files work unchanged.
- **Stage.** One processing section, such as `coverage_maps` or `camera_adjust`. Run `$LF stages`
  to list them.
- **Level.** An intensity fraction. *cam* stages run once per `cam_intensity_fractions` level;
  *analysis* stages run once per `analysis_fractions` level. You can write a level as `0.5`, `50`
  or `"50"`. Internally the key is `"50"`.
- **Unit.** One stage for one level (or once, for stages without levels). Units are what get
  checkpointed.
- **Scenario.** A named variant of a scenario-aware stage (currently `opencsp_plots`). Each
  scenario writes to its own subfolder and has its own progress record.
- **Settings precedence.** INI values first, then CLI overrides. The merged result is saved for
  every run in `0_checkpoints/runs/<run_id>_effective_settings.ini`.

## 2. First run

```bash
$LF plan -s my.ini          # read-only: shows what will run
$LF run  -s my.ini
```

`plan` prints a table. The *run* column lists the levels that will be processed, *done* lists
levels already complete, and *blocked* lists levels whose inputs are missing (with the reason).
`once` means a stage that has no levels.

```
stage                    run                done               blocked    note
frame_extraction         once               -                  -
coverage_maps            50,40              -                  -
...
```

If `start_frame`, `end_frame` and `reference_pixel` are all set, frame extraction runs without
the GUI. Otherwise the video scrubber opens.

## 3. Resume after an interruption

Run the same command again:

```bash
$LF run -s my.ini
```

Completed units are skipped. The unit that was interrupted restarts, and usually continues
part-way, because the wrapped modules keep their own fine-grained checkpoints in `0_checkpoints/`.

## 4. Add an analysis fraction to a finished run

```bash
$LF plan -s my.ini --add-analysis-fractions 0.4     # check first
$LF run  -s my.ini --add-analysis-fractions 0.4
```

- The new level is also added to the camera levels, so `coverage_maps` and `time_history` run for
  `40` first if they have not already.
- Downstream stages run **only** for `40`. Level `50` is untouched.
- You can pass several values: `--add-analysis-fractions 0.4 0.3`, or `0.4,0.3`.
- Additions apply to this run only. To make them permanent, edit `analysis_fractions` in the INI.
  Either way, completed levels stay recorded in the checkpoint.

Other options:
- `--add-cam-fractions 0.3` adds a camera level only (coverage maps and time history).
- `--analysis-fractions 0.5 0.4` *replaces* the INI list for this run. `--cam-fractions` does the
  same for camera levels.

## 5. Re-plot with a new plot-settings file (scenarios)

```bash
$LF run -s my.ini --only opencsp_plots --plot-settings new_plots.ini --scenario plots_v2
```

- Output goes to `9_sofast_data_compare/<level>/mirror_RT_align/single_camera_solution_set_<n>/plots_v2/`,
  together with a `scenario_info.json`. The default scenario keeps the original folder.
- The settings that define the scenario (`opencsp_plotting_settings`,
  `opencsp_mirror_configuration`) are recorded in `0_checkpoints/scenarios/plots_v2.json`.
- If you reuse `plots_v2` with *different* settings, the run is refused, so a folder never mixes
  two configurations. Choose a new name, or add `--force` to redo it in place.
- `--mirror-config path.json` overrides `opencsp_mirror_configuration`. If no mirror configuration
  is set, the stage is recorded as **skipped** with that reason. The plotting module is still work
  in progress.
- Plot failures are recorded as **failed**, do not stop the rest of the run, and are retried next
  time.

## 6. Choosing what runs

| Option | Effect |
|---|---|
| `--only A,B` | Run only stages A and B. **Overrides INI toggles**, so naming a stage runs it. |
| `--from A` / `--to B` | Run a contiguous slice. INI toggles are respected. |
| `--skip A,B` | Remove stages from the selection. |
| `--with-deps` | Also include upstream stages of the selection; they only do pending work. |
| `--levels 50 40` | Restrict level stages to these levels. |
| `--force` | Redo selected units even if they are complete. |
| `--keep-going` | Skip blocked or failed units instead of stopping. |
| `--enable A` / `--disable A` | Toggle a stage for this run. |

Stage names also accept the old INI and checkpoint names: `celestial_vectors_data`,
`lookfast_camera_adjust`, `opencsp_backend_plots`, `extracted_video_frames`, and so on.

**Dependencies.** Before doing any work, the pipeline checks that every scheduled unit's upstream
stages are complete for the same level. A stage counts as complete if the checkpoint says so, if it
is scheduled earlier in the same run, or (as a fallback) if its input files are found on disk. If
something is missing, the run stops immediately and lists what to add.

## 7. Overriding settings for one run

```bash
$LF run -s my.ini --set camera_time_shift="(0,0,5)" --set celestial_object=moon
$LF run -s my.ini --stage-set coverage_maps.max_workers=8 --stage-set time_history.batch_size=250
$LF run -s my.ini --primary-folder D:/scratch/run2       # same INI, different output folder
```

Values are parsed exactly like INI text (tuples, lists, numbers, `True`/`False`, `None`).

## 8. Progress, history and resets

```bash
$LF status -s my.ini
```

```
stage                    on   levels  (ok=complete FAIL=failed skip=skipped .=pending)
frame_extraction         yes  ok
coverage_maps            yes  40:ok  50:ok
opencsp_plots [default]  yes  50:skip
opencsp_plots [plots_v2] yes  50:ok
Recent runs:
  20261216_101500  complete    scenario=default  {'complete': 9, 'skipped': 1}
```

```bash
$LF reset -s my.ini --stage camera_adjust --level 50          # asks for confirmation
$LF reset -s my.ini --stage opencsp_plots --scenario plots_v2 --yes
```

`reset` only removes the pipeline's record; output files are kept. Each wrapped module also keeps
its own checkpoint (for example `rotate_translate_camera_adjust_checkpoint_50.json`) and will
resume from it. To force a full recompute, delete that file as well.

## 9. Batch processing

```bash
$LF batch a.ini b.ini c.ini                    # in series; continues past a failing file
$LF batch                                      # multi-file dialog
$LF batch a.ini b.ini --to camera_adjust       # any run option applies to every file
```

A summary table is printed at the end. The exit code is non-zero if any file failed.

## 10. Exit codes

| Code | Meaning |
|---|---|
| 0 | Success (or nothing to do) |
| 2 | Settings, dependency or scenario error. Nothing was run. |
| 3 | The run finished but some units failed (from stages that allow failure, or with `--keep-going`) |
| 130 | Interrupted (Ctrl-C). Progress up to the last finished unit is saved. |

## 11. Where things are written

```
<primary_folder>/
├── <video copy>                          (original video never modified)
├── interactive_scrubber_selections.json  (frame window + reference pixel)
├── full_processing_settings.ini          (compat; written by frame_extraction)
├── threshold_bmap_mask_paths.json        (compat; written by coverage_maps)
├── 0_checkpoints/
│   ├── lookfast_pipeline_checkpoint.json     (pipeline progress, v2)
│   ├── lookback_main_checkpoint.json(.legacy.bak)  (original driver, if any)
│   ├── *_checkpoint_mp[_<level>].json        (wrapped modules' own checkpoints)
│   ├── runs/<run_id>_effective_settings.ini
│   ├── logs/<run_id>.log
│   └── scenarios/<scenario>.json
└── 1_video_frames/ … 10_pointing_estimate/   (same names as before)
```
