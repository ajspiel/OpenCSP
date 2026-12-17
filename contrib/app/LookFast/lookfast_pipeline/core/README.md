# core/ — pipeline framework

Contains no LookFast science and does no heavy imports (**pure standard library**). Everything
specific to a processing section lives in `stages/`.

| File | Class / function | Responsibility |
|---|---|---|
| `layout.py` | `RunLayout` | Every path of a run (same folder names as the original driver). Module-checkpoint naming. Scenario folder naming. |
| `checkpoint.py` | `CheckpointStore`, `migrate_legacy` | Progress per stage / level / scenario; run history; atomic saves; legacy checkpoint migration. See `docs/CHECKPOINTS.md`. |
| `stage.py` | `Stage`, `LevelSource`, `SkipUnit` | The extension point: declarations (`requires`, `level_source`, `required_settings`, …) plus `run_unit` / `run_batch`. |
| `registry.py` | `StageRegistry` | Ordered stage list; validates dependency order; resolves legacy names. |
| `context.py` | `RunContext`, `InputMissing` | What a stage receives: `config`, `layout`, `store`, `scenario`, `logger`, plus lazy cached helpers (`threshold_mask`, `reference_pixel_key`, `video_metadata`, `camera`). |
| `scenario.py` | `ScenarioRegistry`, `write_scenario_info` | Records the settings that define each scenario and refuses conflicting reuse. |
| `pipeline.py` | `Pipeline`, `Selection`, `format_plan` | Selection → units → dependency check → required-settings check → execution with per-unit checkpointing and error policy. |
| `logging_setup.py` | – | Console handler plus per-run log file in `0_checkpoints/logs/`. |

## Lifecycle of `run`

```
cli.build_config ─► LookFastConfig ─► RunContext.create (loads or migrates checkpoint)
                                         │
Pipeline.plan(ctx, Selection) ───────────┤  per stage: selected? enabled? levels → units
                                         │  unit: done | run | blocked (dependency check)
Pipeline.run ────────────────────────────┤  raise PipelineBlocked if blocked units (nothing ran)
                                         │  check_required(settings) · scenario checks
                                         │  begin_run → on_start (workspace, log file, settings snapshot)
                                         │  for stage, unit: run_unit/run_batch → store.mark(...) (saved)
                                         └  end_run(status) · PipelineFailed if a stopping failure
```

## Error policy

- `SkipUnit` → `skipped`. Retried next run; does not stop the pipeline.
- Any other exception → `failed`, with the traceback in the log. The pipeline stops unless the
  stage has `allow_failure = True` or the user passed `--keep-going`.
- Downstream units whose upstream unit did not complete are re-checked just before they run and
  reported as `blocked`.
- Ctrl-C → the run is recorded as `interrupted`. Units that already finished stay complete.

## Testing

`test/test_pipeline.py` exercises all of this with real file-writing stages
(`test/stages_for_tests.py`) and a real checkpoint file. Nothing is mocked.
