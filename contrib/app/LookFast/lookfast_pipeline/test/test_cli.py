"""
CLI commands that do not need video data (plan / status / reset / stages), run through the real
``main()`` entry point against the real end-to-end example INI with a tmp primary folder.
pytest's ``capsys`` only *captures* stdout; nothing is patched.
"""

import shutil

from contrib.app.LookFast.lookfast_pipeline.cli import main
from contrib.app.LookFast.lookfast_pipeline.core.checkpoint import CheckpointStore


def _args(ini, folder, *extra):
    return ["-s", str(ini), "--primary-folder", str(folder), "--no-interactive", *extra]


def test_stages_lists_everything(capsys):
    assert main(["stages"]) == 0
    out = capsys.readouterr().out
    for name in ("frame_extraction", "coverage_maps", "camera_adjust", "opencsp_plots", "pointing_estimate"):
        assert name in out


def test_plan_fresh_folder_has_no_side_effects(capsys, tmp_path, end_to_end_ini):
    run = tmp_path / "run"
    assert main(["plan", *_args(end_to_end_ini, run)]) == 0
    out = capsys.readouterr().out
    assert "coverage_maps            50,40" in out
    assert "frame_extraction         once" in out
    assert not run.exists()  # plan is read-only


def test_plan_with_added_fraction_after_legacy_run(capsys, tmp_path, end_to_end_ini, legacy_checkpoint_file):
    run = tmp_path / "run"
    (run / "0_checkpoints").mkdir(parents=True)
    shutil.copy(legacy_checkpoint_file, run / "0_checkpoints" / "lookback_main_checkpoint.json")
    assert main(["plan", *_args(end_to_end_ini, run, "--add-analysis-fractions", "0.4")]) == 0
    out = capsys.readouterr().out
    # cam level 40 was done by the legacy run; analysis level 40 is new everywhere downstream.
    assert "coverage_maps            -                  50,40" in out
    assert "pixel_transitions        40                 50" in out
    # 40 is blocked only because the legacy folder has no real data files in this test
    assert "camera_adjust" in out


def test_plan_only_plots_blocked_without_solution_sets(capsys, tmp_path, end_to_end_ini):
    assert main(["plan", *_args(end_to_end_ini, tmp_path / "r", "--only", "opencsp_plots")]) == 0
    assert "! opencsp_plots[50] needs camera_adjust[50]" in capsys.readouterr().out
    # `run` refuses before doing any work
    assert main(["run", *_args(end_to_end_ini, tmp_path / "r", "--only", "opencsp_plots")]) == 2
    assert "unmet dependencies" in capsys.readouterr().err


def test_status_and_reset(capsys, tmp_path, end_to_end_ini, legacy_checkpoint_file):
    run = tmp_path / "run"
    (run / "0_checkpoints").mkdir(parents=True)
    shutil.copy(legacy_checkpoint_file, run / "0_checkpoints" / "lookback_main_checkpoint.json")
    assert main(["status", *_args(end_to_end_ini, run)]) == 0
    out = capsys.readouterr().out
    assert "camera_adjust" in out and "50:ok" in out
    assert "opencsp_plots [default]" in out and "50:." in out  # legacy plots not trusted (bug #7)
    assert main(["reset", *_args(end_to_end_ini, run, "--stage", "lookfast_camera_adjust", "--level", "50", "--yes")]) == 0
    store = CheckpointStore(run / "0_checkpoints" / "lookfast_pipeline_checkpoint.json")
    assert not store.is_complete("camera_adjust", "50") and store.is_complete("celestial_vectors", "50")


def test_bad_inputs_exit_code_2(capsys, tmp_path, end_to_end_ini):
    assert main(["plan", *_args(end_to_end_ini, tmp_path, "--analysis-fractions", "0.2")]) == 2
    assert "not in cam_intensity_fractions" in capsys.readouterr().err
    assert main(["plan", *_args(end_to_end_ini, tmp_path, "--only", "no_such_stage")]) == 2
    assert main(["plan", "-s", str(tmp_path / "missing.ini"), "--no-interactive"]) == 2
