# Adding (or refactoring) a stage

A stage is a small class in `stages/`. The pipeline handles scheduling, dependencies, `--force`,
checkpointing, timing, logging and error policy, so the stage only describes itself and does its
work.

## 1. Write the stage

`stages/beam_quality.py`:

```python
"""
Stage ``beam_quality`` — <one paragraph: what it computes, inputs, outputs, tunables>.
"""

from __future__ import annotations

from ..core.stage import LevelSource, SkipUnit, Stage
from ._common import need_file, s


class BeamQualityStage(Stage):
    name = "beam_quality"                      # CLI / checkpoint / [stages] name (snake_case, unique)
    title = "Beam quality metrics"
    description = "Per-level beam quality from camera-adjust solution sets."
    requires = ("camera_adjust",)              # upstream stages, same level
    level_source = LevelSource.ANALYSIS        # NONE | CAM | ANALYSIS
    required_settings = ("timezone",)          # checked before ANY work starts
    # Optional flags:
    # enabled_by_default = False               # opt-in stage
    # legacy_toggle_keys = ("old_name",)       # old INI toggle names
    # batch_levels = True                      # implement run_batch(ctx, levels) instead
    # allow_failure = True                     # failure does not stop the pipeline
    # scenario_aware = True; scenario_settings_keys = ("my_settings_file",)

    def missing_inputs(self, ctx, level):
        # Inputs that must exist on disk. Used for dependency checks and right before running.
        return need_file(ctx.layout.solution_set_file(level, 1), "solution set 1")

    def run_unit(self, ctx, level):
        import contrib.app.LookFast.beam_quality_module as bq   # heavy import INSIDE run_unit

        threshold = self.tunable(ctx, "threshold", 0.8)          # [stage.beam_quality] threshold = ...
        if not ctx.config.has("timezone"):
            raise SkipUnit("timezone not set")                   # recorded as 'skipped'
        out = ctx.layout.folder("9_sofast_data_compare") / level.key / "beam_quality"
        bq.compute(s(ctx.layout.solution_set_file(level, 1)), s(out), threshold=threshold)
        return {"output": s(out)}                                # stored in the checkpoint record
```

## 2. Register it

In `stages/__init__.py`, import the class and add it to `STAGE_CLASSES` **after** every stage in
its `requires`. The registry refuses a wrong order when the program starts.

## 3. Add paths to the layout (if new)

If the stage writes to a new place, add a method to `core/layout.py::RunLayout`, for example
`beam_quality_folder(level)`, and use it from the stage. If downstream stages need the location,
they call the same method. Paths are never assembled in two places.

## 4. Document it

- Add a row to the stage table in the main `README.md` and in `stages/README.md`.
- Add new settings or tunables to `docs/CONFIG_REFERENCE.md`.

## 5. Test it

- Pipeline behaviour (dependencies, levels and so on) is already covered generically.
- Add a data test to `test/test_stages_with_data.py`, for example an `EXPECTED` entry with the
  output path. It is skipped until a dataset is available. **Never monkeypatch or mock** (project
  rule). If a test can't run on real data, it must `pytest.skip` with the reason.
- Small pure helpers (parsers, math) should get direct unit tests with real values.

## Rules of thumb

| Do | Don't |
|---|---|
| Read upstream results from files (via `ctx.layout` / `ctx` helpers) | Pass Python objects between stages |
| Import processing modules inside `run_unit` / `run_batch` | Import heavy modules at the top of the stage file |
| Get settings via `ctx.config` (`get`, typed accessors, `tunable`) | Read the INI yourself |
| Raise exceptions on real errors; `SkipUnit` for "not applicable" | Catch and swallow errors (the original plotting bug, KNOWN_BUGS #7) |
| Use `ctx.module_checkpoint(base, level)` for module checkpoint names | Share one module checkpoint across levels (KNOWN_BUGS #13) |
| Use `level.module_key` for folders/files named *by a module* that uses `int(f*100)` | Assume `level.key` everywhere (KNOWN_BUGS #18) |

## Refactoring a processing module later

When you refactor, for example, `coverage_map_mp`, the stage is the only caller to update. Keep
the stage's `name`, `requires` and output paths the same, so existing checkpoints and downstream
stages keep working. If the module's output naming changes, change the corresponding `RunLayout`
method, and remove the `module_key` workaround once the module rounds instead of truncating.
