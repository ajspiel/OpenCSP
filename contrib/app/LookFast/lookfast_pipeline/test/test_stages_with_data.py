"""
Stage wrappers against REAL LookFast data.

These tests need a dataset and the full processing environment (numpy, OpenCV, OpenCSP, skyfield,
ffmpeg...). Without them every test here is SKIPPED with the reason — never reported as passed.

To enable: set ``LOOKFAST_TEST_DATASET`` to a folder containing ``settings.ini`` (paths pointing at
a *short* clip, camera .h5, ephemeris) — see test/README.md. Outputs go to pytest's tmp_path.
"""

import pytest

from contrib.app.LookFast.lookfast_pipeline.cli import main
from contrib.app.LookFast.lookfast_pipeline.config.schema import LookFastConfig
from contrib.app.LookFast.lookfast_pipeline.core.checkpoint import CheckpointStore

from .conftest import require_modules

HEAVY = ("numpy", "cv2", "h5py", "skyfield", "scipy", "opencsp")

# (stage, a file/folder relative to primary_folder that must exist afterwards; {k} = level key)
EXPECTED = [
    ("frame_extraction", "interactive_scrubber_selections.json"),
    ("coverage_maps", "threshold_bmap_mask_paths.json"),
    ("time_history", "6_time_history_output/{k}"),
    ("pixel_transitions", "7_pixel_timing_interrogation/{k}/time_history_transition_parallel_{k}_final.json.gz"),
    ("celestial_vectors", "8_pixel_vector_information/{k}/celestial_vector_data_mask_{k}.json.gz"),
    ("camera_adjust", "9_sofast_data_compare/{k}/mirror_RT_align/mir_solution_set_1.json.gz"),
    ("pointing_estimate", "10_pointing_estimate/{k}"),
]


@pytest.mark.parametrize("stage,expected", EXPECTED, ids=[e[0] for e in EXPECTED])
def test_stage_produces_outputs(stage, expected, lookfast_dataset, tmp_path):
    require_modules(*HEAVY)
    ini = lookfast_dataset / "settings.ini"
    run = tmp_path / "run"
    rc = main(["run", "-s", str(ini), "--primary-folder", str(run), "--no-interactive",
               "--only", stage, "--with-deps"])
    assert rc == 0
    key = LookFastConfig.from_ini(ini).analysis_levels[0].key
    assert (run / expected.format(k=key)).exists()
    assert CheckpointStore(run / "0_checkpoints" / "lookfast_pipeline_checkpoint.json").is_complete(
        stage, None if stage == "frame_extraction" else key
    )


def test_add_analysis_fraction_on_real_data(lookfast_dataset, tmp_path):
    """After a full run, --add-analysis-fractions runs only the new level downstream."""
    require_modules(*HEAVY)
    ini = lookfast_dataset / "settings.ini"
    cfg = LookFastConfig.from_ini(ini)
    extra = [l for l in cfg.cam_levels if l not in cfg.analysis_levels]
    if not extra:
        pytest.skip("Dataset settings.ini needs a cam_intensity_fraction that is not an analysis_fraction.")
    run = tmp_path / "run"
    base = ["run", "-s", str(ini), "--primary-folder", str(run), "--no-interactive", "--to", "camera_adjust"]
    assert main(base) == 0
    assert main(base + ["--add-analysis-fractions", extra[0].key]) == 0
    store = CheckpointStore(run / "0_checkpoints" / "lookfast_pipeline_checkpoint.json")
    assert store.is_complete("camera_adjust", extra[0].key)
    assert (run / "0_checkpoints" / f"rotate_translate_camera_adjust_checkpoint_{extra[0].key}.json").exists()


def test_opencsp_plots_scenario_on_real_data(lookfast_dataset, tmp_path):
    require_modules(*HEAVY)
    pytest.skip(
        "opencsp_plots is work in progress (lookfast_plotting_opencsp_standard) and needs an "
        "opencsp_mirror_configuration file; add this test when the plotting module is finished."
    )
