"""
Pipeline runner behaviour, end to end, with real file-writing stages (test/stages_for_tests.py)
and a real checkpoint file in tmp_path.
"""

import pytest

from contrib.app.LookFast.lookfast_pipeline.config.levels import Level
from contrib.app.LookFast.lookfast_pipeline.config.schema import ConfigError, LookFastConfig
from contrib.app.LookFast.lookfast_pipeline.core.checkpoint import COMPLETE, FAILED, SKIPPED
from contrib.app.LookFast.lookfast_pipeline.core.context import RunContext
from contrib.app.LookFast.lookfast_pipeline.core.pipeline import (
    DONE,
    RUN,
    Pipeline,
    PipelineBlocked,
    PipelineError,
    PipelineFailed,
    Selection,
    format_plan,
)
from contrib.app.LookFast.lookfast_pipeline.core.registry import RegistryError, StageRegistry
from contrib.app.LookFast.lookfast_pipeline.core.scenario import ScenarioConflict

from .stages_for_tests import AnalyzeStage, ExtractStage, MapsStage, make_registry, out_file


def make_ctx(tmp_path, scenario="default", **values):
    base = {"primary_folder": str(tmp_path / "run"), "cam_intensity_fractions": [0.5, 0.4], "analysis_fractions": [0.5]}
    base.update(values)
    cfg = LookFastConfig(values=base)
    ctx = RunContext.create(cfg, scenario=scenario)
    ctx.layout.create_folders()
    return ctx


def actions(plans, name):
    p = next(p for p in plans if p.stage.name == name)
    return {("once" if u.level is None else u.level.key): u.action for u in p.units}


def test_full_run_then_nothing_to_do(tmp_path):
    ctx, pipe = make_ctx(tmp_path), Pipeline(make_registry())
    report = pipe.run(ctx)
    assert report.counts() == {COMPLETE: 4, SKIPPED: 1}  # extract, maps x2, analyze x1, plots skipped
    assert out_file(ctx, "analyze", Level.parse("50")).read_text() == "1"
    # batch stage got both levels in ONE call
    assert (ctx.layout.primary_folder / "test_outputs" / "maps_batches.txt").read_text().splitlines() == ["50,40"]
    report2 = pipe.run(ctx)
    assert report2.counts() == {SKIPPED: 1}  # skipped units are retried, complete ones are not
    assert out_file(ctx, "analyze", Level.parse("50")).read_text() == "1"


def test_add_analysis_fraction_runs_only_new_level(tmp_path):
    ctx, pipe = make_ctx(tmp_path), Pipeline(make_registry())
    pipe.run(ctx)
    ctx.config = ctx.config.with_overrides(add_analysis_levels=["0.3"])
    plans = pipe.plan(ctx)
    assert actions(plans, "extract") == {"once": DONE}
    assert actions(plans, "maps") == {"50": DONE, "40": DONE, "30": RUN}
    assert actions(plans, "analyze") == {"50": DONE, "30": RUN}
    pipe.run(ctx)
    assert (ctx.layout.primary_folder / "test_outputs" / "maps_batches.txt").read_text().splitlines() == ["50,40", "30"]
    assert out_file(ctx, "analyze", Level.parse("30")).exists()
    assert out_file(ctx, "analyze", Level.parse("50")).read_text() == "1"


def test_force_and_levels_filter(tmp_path):
    ctx, pipe = make_ctx(tmp_path), Pipeline(make_registry())
    pipe.run(ctx)
    pipe.run(ctx, Selection(only=("maps",), levels=(Level.parse("40"),), force=True))
    assert out_file(ctx, "maps", Level.parse("40")).read_text() == "2"
    assert out_file(ctx, "maps", Level.parse("50")).read_text() == "1"


def test_only_blocks_when_upstream_missing_then_with_deps(tmp_path):
    ctx, pipe = make_ctx(tmp_path), Pipeline(make_registry())
    with pytest.raises(PipelineBlocked, match=r"maps\[50\]"):
        pipe.run(ctx, Selection(only=("analyze",)))
    assert not out_file(ctx, "extract", None).exists()  # nothing ran before the error
    pipe.run(ctx, Selection(only=("analyze",), with_deps=True))
    assert out_file(ctx, "analyze", Level.parse("50")).exists()


def test_artifact_fallback_when_checkpoint_lacks_upstream(tmp_path):
    ctx, pipe = make_ctx(tmp_path), Pipeline(make_registry())
    for lvl in (Level.parse("50"),):
        p = out_file(ctx, "maps", lvl)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("made by an older run")
    plans = pipe.plan(ctx, Selection(only=("analyze",)))
    unit = next(p for p in plans if p.stage.name == "analyze").units[0]
    assert unit.action == RUN and "inputs found on disk" in unit.reason


def test_from_to_skip_and_toggles(tmp_path):
    ctx, pipe = make_ctx(tmp_path, analyze_legacy=False), Pipeline(make_registry())  # legacy key disables 'analyze'
    chosen, _ = pipe.select(ctx, Selection())
    assert chosen == ["extract", "maps", "plots"]
    chosen, _ = pipe.select(ctx, Selection(only=("analyze",)))
    assert chosen == ["analyze"]  # explicit request overrides toggle
    ctx2 = make_ctx(tmp_path / "b")
    assert pipe.select(ctx2, Selection(start="maps", stop="analyze"))[0] == ["maps", "analyze"]
    assert pipe.select(ctx2, Selection(skip=("maps",)))[0] == ["extract", "analyze", "plots"]
    with pytest.raises(PipelineError):
        pipe.select(ctx2, Selection(start="analyze", stop="maps"))


def test_failure_stops_unless_keep_going(tmp_path):
    reg = make_registry(include_flaky=True)
    ctx = make_ctx(tmp_path, analysis_fractions=[0.5, 0.4])
    ctx.config = ctx.config.with_overrides(stage_tunables={"flaky": {"fail_levels": ["50"]}})
    with pytest.raises(PipelineFailed, match="flaky"):
        Pipeline(reg).run(ctx)
    assert ctx.store.record("flaky", Level.parse("50"))["status"] == FAILED
    assert ctx.store.record("plots", Level.parse("50")) is None  # stopped before later stages
    assert ctx.store.data["runs"][-1]["status"] == "failed"
    Pipeline(reg).run(ctx, Selection(keep_going=True))
    assert ctx.store.is_complete("flaky", Level.parse("40"))
    assert not ctx.store.is_complete("flaky", Level.parse("50"))


def test_allow_failure_stage_does_not_stop(tmp_path):
    ctx = make_ctx(tmp_path, plot_settings=str(tmp_path / "missing_settings.ini"))
    report = Pipeline(make_registry()).run(ctx)
    assert ctx.store.record("plots", Level.parse("50"), "default")["status"] == FAILED
    assert report.counts()[FAILED] == 1


def test_scenarios_separate_and_conflict(tmp_path):
    s1, s2 = tmp_path / "plots_a.ini", tmp_path / "plots_b.ini"
    s1.write_text("[Default]\n")
    s2.write_text("[Default]\n")
    reg = make_registry()
    ctx = make_ctx(tmp_path, plot_settings=str(s1))
    Pipeline(reg).run(ctx)
    assert out_file(ctx, "plots", Level.parse("50"), "default").exists()

    # New settings, default scenario -> nothing pending, plan explains how to proceed.
    ctx.config = ctx.config.with_overrides(values={"plot_settings": str(s2)})
    plans = Pipeline(reg).plan(ctx, Selection(only=("plots",)))
    assert "--scenario" in next(p for p in plans if p.stage.name == "plots").note
    with pytest.raises(ScenarioConflict, match="--scenario NAME"):
        Pipeline(reg).run(ctx, Selection(only=("plots",)))
    # A normal full run (stage not named, default scenario, nothing pending) is not blocked by it.
    assert Pipeline(reg).run(ctx).counts() == {}

    # New scenario -> separate folder, upstream untouched.
    ctx_v2 = RunContext.create(ctx.config, scenario="v2")
    Pipeline(reg).run(ctx_v2, Selection(only=("plots",)))
    assert out_file(ctx, "plots", Level.parse("50"), "v2").exists()
    assert ctx_v2.store.completed_levels("plots", "v2") == ["50"]
    assert out_file(ctx, "analyze", Level.parse("50")).read_text() == "1"

    # Reusing v2 with different settings is refused...
    ctx_v2.config = ctx_v2.config.with_overrides(values={"plot_settings": str(s1)})
    with pytest.raises(ScenarioConflict):
        Pipeline(reg).run(ctx_v2, Selection(only=("plots",), force=False))
    # ...unless forced, which re-runs in place and re-records.
    Pipeline(reg).run(ctx_v2, Selection(only=("plots",), force=True))
    assert out_file(ctx, "plots", Level.parse("50"), "v2").read_text() == "2"


def test_required_settings_checked_before_work(tmp_path):
    class NeedsSetting(AnalyzeStage):
        name = "needs"
        required_settings = ("observer_lat", "timezone")

    reg = StageRegistry([ExtractStage(), MapsStage(), AnalyzeStage(), NeedsSetting()])
    ctx = make_ctx(tmp_path)
    with pytest.raises(ConfigError, match="observer_lat"):
        Pipeline(reg).run(ctx)
    assert not out_file(ctx, "extract", None).exists()


def test_registry_validation():
    with pytest.raises(RegistryError):
        StageRegistry([MapsStage(), ExtractStage()])  # dependency registered after
    with pytest.raises(RegistryError):
        StageRegistry([ExtractStage(), ExtractStage()])
    reg = make_registry()
    assert reg.resolve("analyze_legacy") == "analyze"
    assert reg.resolve("Maps") == "maps"
    assert reg.upstream_closure(["analyze"]) == ["extract", "maps"]
    with pytest.raises(RegistryError):
        reg.resolve("nope")


def test_format_plan_mentions_blocked(tmp_path):
    ctx = make_ctx(tmp_path)
    text = format_plan(Pipeline(make_registry()).plan(ctx, Selection(only=("analyze",))), ctx.scenario)
    assert "! analyze[50]" in text and "Scenario: default" in text
