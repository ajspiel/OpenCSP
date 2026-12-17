"""
Small but *real* Stage subclasses used to test the pipeline runner.

These are not mocks: each one performs genuine file I/O in the run's primary folder (writing
``<stage>/<level>.txt``), declares dependencies through the normal ``requires`` mechanism and
checks its real inputs in ``missing_inputs``. They let the runner's logic (selection, levels,
dependencies, force, scenarios, failure policy, checkpointing) be verified end to end without
video data.
"""

from __future__ import annotations

from pathlib import Path

from contrib.app.LookFast.lookfast_pipeline.core.registry import StageRegistry
from contrib.app.LookFast.lookfast_pipeline.core.stage import LevelSource, SkipUnit, Stage


def out_file(ctx, stage_name: str, level, scenario: str | None = None) -> Path:
    key = "once" if level is None else level.key
    folder = ctx.layout.primary_folder / "test_outputs" / stage_name
    if scenario:
        folder = folder / scenario
    return folder / f"{key}.txt"


class FileStage(Stage):
    """Writes one file per unit; requires its upstream files to exist."""

    def missing_inputs(self, ctx, level):
        missing = []
        for dep in self.requires:
            dep_stage_level = None if dep == "extract" else level
            p = out_file(ctx, dep, dep_stage_level)
            if not p.exists():
                missing.append(str(p))
        return missing

    def run_unit(self, ctx, level):
        p = out_file(ctx, self.name, level, ctx.scenario if self.scenario_aware else None)
        p.parent.mkdir(parents=True, exist_ok=True)
        runs = int(p.read_text()) + 1 if p.exists() else 1
        p.write_text(str(runs))
        return {"file": str(p)}


class ExtractStage(FileStage):
    name = "extract"
    level_source = LevelSource.NONE


class MapsStage(FileStage):
    """Batch stage over camera levels (like coverage_maps)."""

    name = "maps"
    requires = ("extract",)
    level_source = LevelSource.CAM
    batch_levels = True

    def run_batch(self, ctx, levels):
        for lvl in levels:
            self.run_unit(ctx, lvl)
        batches = ctx.layout.primary_folder / "test_outputs" / "maps_batches.txt"
        batches.parent.mkdir(parents=True, exist_ok=True)
        with batches.open("a") as f:
            f.write(",".join(l.key for l in levels) + "\n")
        return {"levels": [l.key for l in levels]}


class AnalyzeStage(FileStage):
    name = "analyze"
    requires = ("maps",)
    level_source = LevelSource.ANALYSIS
    legacy_toggle_keys = ("analyze_legacy",)


class FlakyStage(FileStage):
    """Fails for levels listed in tunable ``fail_levels`` (a real, deterministic failure)."""

    name = "flaky"
    requires = ("analyze",)
    level_source = LevelSource.ANALYSIS

    def run_unit(self, ctx, level):
        if level.key in [str(k) for k in self.tunable(ctx, "fail_levels", [])]:
            raise RuntimeError(f"configured failure for level {level.key}")
        return super().run_unit(ctx, level)


class PlotsStage(FileStage):
    """Scenario-aware, allowed to fail, skips without a settings file (like opencsp_plots)."""

    name = "plots"
    requires = ("analyze",)
    level_source = LevelSource.ANALYSIS
    scenario_aware = True
    scenario_settings_keys = ("plot_settings",)
    allow_failure = True

    def run_unit(self, ctx, level):
        settings = ctx.config.path("plot_settings")
        if settings is None:
            raise SkipUnit("plot_settings not set")
        if not settings.is_file():
            raise FileNotFoundError(settings)
        return super().run_unit(ctx, level)


def make_registry(*, include_flaky: bool = False) -> StageRegistry:
    stages = [ExtractStage(), MapsStage(), AnalyzeStage()]
    if include_flaky:
        stages.append(FlakyStage())
    stages.append(PlotsStage())
    return StageRegistry(stages)
