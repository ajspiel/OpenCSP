"""
Shared fixtures for lookfast_pipeline tests.

TEST POLICY (project rule): **no monkeypatching or mocking of any kind.** Tests exercise real code
on real/functional data:

* real example settings files shipped in ``contrib/app/LookFast/*.ini``;
* real files written to pytest's ``tmp_path``;
* small, real ``Stage`` subclasses (``test/stages_for_tests.py``) that do genuine file work.

Tests that need data or context we do not have (a LookFast video dataset, a camera calibration
file, a real legacy checkpoint from a production run, numpy/OpenCV/OpenCSP installed) are
**skipped with an explicit reason** — they never report "passed" without running.

Environment variables that un-skip data-dependent tests
--------------------------------------------------------
``LOOKFAST_TEST_DATASET``
    Folder containing a small LookFast dataset: ``settings.ini`` whose paths point at a short
    video, camera ``.h5`` etc. (see ``test/README.md``).
``LOOKFAST_TEST_LEGACY_RUN``
    A *copy* of a primary output folder produced by ``lookfast_main_VCLI_argparse.py`` (needs
    ``0_checkpoints/lookback_main_checkpoint.json``).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path

import pytest

LOOKFAST_DIR = Path(__file__).resolve().parents[2]
TEST_DATA = Path(__file__).resolve().parent / "data"

EXAMPLE_INIS = {
    "end_to_end": LOOKFAST_DIR / "2026_06_24_SNL_LookFast_default_end_to_end_example_settings.ini",
    "solar_dynamics": LOOKFAST_DIR / "2026_07_29_SNL_SolarDynamics_LOOKFAST.ini",
    "template": LOOKFAST_DIR / "2026_XX_XX_SNL_LOOKFAST_example_settings.ini",
}


def example_ini(name: str) -> Path:
    p = EXAMPLE_INIS[name]
    if not p.is_file():
        pytest.skip(f"Example settings file not present in this checkout: {p}")
    return p


@pytest.fixture
def end_to_end_ini() -> Path:
    return example_ini("end_to_end")


@pytest.fixture
def sectioned_ini() -> Path:
    return Path(__file__).resolve().parents[1] / "examples" / "settings_sectioned_example.ini"


@pytest.fixture
def legacy_checkpoint_file() -> Path:
    """Legacy checkpoint in the exact structure the original driver writes (see data/README.md)."""
    return TEST_DATA / "legacy_lookback_main_checkpoint.json"


def require_modules(*names: str) -> None:
    """Skip (not pass) when optional heavy dependencies are not installed."""
    missing = [n for n in names if importlib.util.find_spec(n) is None]
    if missing:
        pytest.skip(f"Requires modules not installed in this environment: {missing}")


@pytest.fixture
def lookfast_dataset() -> Path:
    root = os.environ.get("LOOKFAST_TEST_DATASET")
    if not root or not Path(root, "settings.ini").is_file():
        pytest.skip(
            "No LookFast test dataset available. Set LOOKFAST_TEST_DATASET to a folder with "
            "settings.ini + short video + camera .h5 (see test/README.md)."
        )
    return Path(root)


@pytest.fixture
def legacy_run_copy(tmp_path) -> Path:
    src = os.environ.get("LOOKFAST_TEST_LEGACY_RUN")
    if not src or not Path(src, "0_checkpoints", "lookback_main_checkpoint.json").is_file():
        pytest.skip(
            "No legacy run folder available. Set LOOKFAST_TEST_LEGACY_RUN to a primary folder "
            "produced by lookfast_main_VCLI_argparse.py (it is copied, never modified)."
        )
    dest = tmp_path / "legacy_run"
    shutil.copytree(Path(src, "0_checkpoints"), dest / "0_checkpoints")
    return dest
