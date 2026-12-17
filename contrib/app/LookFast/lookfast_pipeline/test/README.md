# test/ — pytest suite

```bash
cd /path/to/OpenCSP
python -m pytest contrib/app/LookFast/lookfast_pipeline/test -rs      # -rs lists skip reasons
```

## Policy

- **No monkeypatching or mocking. Ever.** Tests run real code on real or functional data: the
  example INIs in `contrib/app/LookFast/`, real files in `tmp_path`, and small real `Stage`
  subclasses (`stages_for_tests.py`) that do genuine file I/O.
- If a test needs data, context or dependencies that are not available, it calls `pytest.skip`
  **with the reason**. It never passes vacuously.
- pytest's `capsys` and `tmp_path` fixtures are used (output capture and temp folders). Neither
  replaces any code.

## Files

| File | Covers | Needs |
|---|---|---|
| `test_levels.py` | `Level` parsing, `module_key` truncation (#18) | stdlib |
| `test_ini_loader.py` | INI value rules (#12, #19), the three real example INIs, round-trips | example INIs |
| `test_schema.py` | DMS (#20), h/m/s (#2), levels/subset rules, overrides, required settings | example INIs |
| `test_checkpoint.py` | store, atomic save, reset, run history, legacy migration (#6, #7) | `data/legacy_lookback_main_checkpoint.json` |
| `test_pipeline.py` | selection, incremental levels, force, dependencies, artifact fallback, failure policy, scenarios | stdlib |
| `test_cli.py` | `plan` / `status` / `reset` / `stages` through `main()` | example INIs |
| `test_stages_with_data.py` | each real stage wrapper produces its outputs; add-a-level on real data | **dataset + full environment (skipped otherwise)** |

## Enabling the skipped tests

| Variable | Point it at | Enables |
|---|---|---|
| `LOOKFAST_TEST_DATASET` | A folder with `settings.ini` whose paths reference a **short** clip (a few hundred frames), the camera `.h5` and `de430t.bsp`. `start_frame`, `end_frame` and `reference_pixel` must be set (no GUI). Include one `cam_intensity_fraction` that is not an analysis fraction. | `test_stages_with_data.py` |
| `LOOKFAST_TEST_LEGACY_RUN` | A primary folder produced by the original driver. Only its `0_checkpoints/` is copied to a temp folder; the original is never touched. | `test_checkpoint.py::test_real_legacy_run_migrates` |

The data tests also need numpy, OpenCV, h5py, skyfield, scipy and OpenCSP to be importable. If
any is missing, they skip and name the missing module.

`test_opencsp_plots_scenario_on_real_data` is skipped on purpose until the plotting module is
finished. Replace the skip with a real assertion at that point.
