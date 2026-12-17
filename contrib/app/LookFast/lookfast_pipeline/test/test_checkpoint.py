"""CheckpointStore and legacy migration, using real files."""

import json
import shutil

import pytest

from contrib.app.LookFast.lookfast_pipeline.config.levels import Level
from contrib.app.LookFast.lookfast_pipeline.core.checkpoint import (
    COMPLETE,
    FAILED,
    SKIPPED,
    LEGACY_STEP_TO_STAGE,
    CheckpointError,
    CheckpointStore,
    migrate_legacy,
)
from contrib.app.LookFast.lookfast_pipeline.stages import default_registry

L50, L40 = Level.parse("50"), Level.parse("40")


def test_mark_query_persist(tmp_path):
    p = tmp_path / "ckpt.json"
    store = CheckpointStore(p)
    assert not p.exists()  # nothing written until something is recorded
    store.mark("extract", COMPLETE)
    store.mark("maps", COMPLETE, level=L50, seconds=1.0)
    store.mark("maps", FAILED, level=L40, message="boom")
    store.mark("plots", SKIPPED, level=L50, scenario="v2")
    again = CheckpointStore(p)
    assert again.is_complete("extract")
    assert again.is_complete("maps", level=0.5) and not again.is_complete("maps", level="40")
    assert again.completed_levels("maps") == ["50"]
    assert again.record("plots", L50, "v2")["status"] == SKIPPED
    assert again.scenarios("plots") == ["v2"]
    assert not list(tmp_path.glob("*.tmp"))  # atomic write leaves no temp files


def test_reset_variants(tmp_path):
    store = CheckpointStore(tmp_path / "c.json")
    store.mark("maps", COMPLETE, level=L50)
    store.mark("maps", COMPLETE, level=L40)
    store.mark("plots", COMPLETE, level=L50, scenario="default")
    store.mark("plots", COMPLETE, level=L50, scenario="v2")
    assert store.reset("maps", level="40") and store.completed_levels("maps") == ["50"]
    assert store.reset("plots", scenario="v2") and store.scenarios("plots") == ["default"]
    assert store.reset("maps") and not store.is_complete("maps", L50)
    assert not store.reset("never_ran")


def test_corrupt_and_wrong_schema(tmp_path):
    p = tmp_path / "c.json"
    p.write_text("{not json")
    with pytest.raises(CheckpointError):
        CheckpointStore(p)
    p.write_text(json.dumps({"schema_version": 99}))
    with pytest.raises(CheckpointError):
        CheckpointStore(p)


def test_run_history(tmp_path):
    store = CheckpointStore(tmp_path / "c.json")
    rid = store.begin_run(argv=["x"])
    store.end_run(rid, "complete", counts={"complete": 2})
    run = CheckpointStore(tmp_path / "c.json").data["runs"][-1]
    assert run["status"] == "complete" and run["counts"] == {"complete": 2} and "finished" in run


def test_migrate_legacy_fixture(legacy_checkpoint_file):
    legacy = json.loads(legacy_checkpoint_file.read_text())
    data, report = migrate_legacy(legacy, source="fixture")
    st = data["stages"]
    assert st["frame_extraction"]["status"] == COMPLETE
    assert st["accelerated_video"]["status"] == COMPLETE
    assert sorted(st["coverage_maps"]["levels"]) == ["40", "50"]  # floats -> keys
    assert sorted(st["time_history"]["levels"]) == ["40", "50"]
    for stage in ("pixel_transitions", "celestial_vectors", "camera_adjust", "pointing_estimate"):
        assert list(st[stage]["levels"]) == ["50"]
    assert "opencsp_plots" not in st  # bug #7: never trusted
    assert any("opencsp_backend_plots_levels" in n for n in report["not_imported"])
    assert any("OpenCSP_backend_plotting" in n for n in report["not_imported"])
    assert report["unknown"] == []


def test_store_migrates_and_backs_up(tmp_path, legacy_checkpoint_file):
    legacy = tmp_path / "lookback_main_checkpoint.json"
    shutil.copy(legacy_checkpoint_file, legacy)
    store = CheckpointStore(tmp_path / "lookfast_pipeline_checkpoint.json", legacy)
    assert store.migration_report is not None
    assert (tmp_path / "lookback_main_checkpoint.json.legacy.bak").exists()
    assert legacy.read_text() == legacy_checkpoint_file.read_text()  # legacy left untouched
    assert store.is_complete("camera_adjust", L50)
    # second load reads the v2 file, no re-migration
    assert CheckpointStore(tmp_path / "lookfast_pipeline_checkpoint.json", legacy).migration_report is None


def test_legacy_names_map_to_registered_stages():
    names = set(default_registry().names)
    assert set(LEGACY_STEP_TO_STAGE.values()) <= names


def test_real_legacy_run_migrates(legacy_run_copy):
    """Un-skipped by LOOKFAST_TEST_LEGACY_RUN (a copy of a real primary folder)."""
    ckpt = legacy_run_copy / "0_checkpoints"
    store = CheckpointStore(ckpt / "lookfast_pipeline_checkpoint.json", ckpt / "lookback_main_checkpoint.json")
    assert store.migration_report is not None
    assert store.migration_report["unknown"] == [], store.migration_report
