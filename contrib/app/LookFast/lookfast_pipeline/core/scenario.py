"""
Scenarios — run a scenario-aware stage again with different settings *without* overwriting
earlier results.

Typical use: you have finished a full run and want the OpenCSP plots with a new plot-settings
file::

    python -m contrib.app.LookFast.lookfast_pipeline run -s my.ini \
        --only opencsp_plots --plot-settings new_plots.ini --scenario plots_v2

* Progress for scenario-aware stages is tracked per scenario in the checkpoint.
* The settings that define a scenario (``Stage.scenario_settings_keys``, e.g.
  ``opencsp_plotting_settings`` and ``opencsp_mirror_configuration``) are recorded in
  ``0_checkpoints/scenarios/<scenario>.json`` the first time the scenario runs.
* Re-using a scenario name with *different* settings is refused (so a folder never mixes plots
  from two settings files) unless ``--force`` is given, which re-runs and re-records.
* Each scenario output folder gets a ``scenario_info.json`` describing what produced it.

The ``default`` scenario writes to the same folders as the original driver.
Pure standard library.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .layout import DEFAULT_SCENARIO, validate_scenario_name


class ScenarioConflict(Exception):
    """Raised when a scenario name is reused with different defining settings."""


def _jsonable(v):
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, tuple):
        return list(v)
    return v


class ScenarioRegistry:
    """Reads/writes ``0_checkpoints/scenarios/<name>.json`` records."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def path(self, scenario: str) -> Path:
        return self.folder / f"{validate_scenario_name(scenario)}.json"

    def load(self, scenario: str) -> dict:
        p = self.path(scenario)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def list(self) -> list[str]:
        return sorted(p.stem for p in self.folder.glob("*.json")) if self.folder.is_dir() else []

    def ensure(self, scenario: str, stage: str, settings: dict, force: bool = False) -> bool:
        """
        Record ``settings`` for ``stage`` in ``scenario``, or verify they match the recorded ones.

        Returns ``True`` when settings were (re-)recorded, ``False`` when they matched.

        Raises
        ------
        ScenarioConflict
            Recorded settings differ and ``force`` is False.
        """
        settings = {k: _jsonable(v) for k, v in settings.items()}
        data = self.load(scenario)
        recorded = data.get("stages", {}).get(stage, {}).get("settings")
        if recorded is not None and recorded == settings:
            return False
        if recorded is not None and not force:
            diff = {k: {"recorded": recorded.get(k), "requested": settings.get(k)} for k in set(recorded) | set(settings) if recorded.get(k) != settings.get(k)}
            hint = (
                "Use a new --scenario name to keep both results"
                if scenario != DEFAULT_SCENARIO
                else "Use --scenario NAME to write these results to a separate folder"
            )
            raise ScenarioConflict(
                f"Scenario {scenario!r} for stage {stage!r} was produced with different settings: "
                f"{json.dumps(diff, indent=2)}\n{hint}, or --force to re-run it in place."
            )
        data.setdefault("scenario", scenario)
        data.setdefault("created", datetime.now().isoformat(timespec="seconds"))
        data.setdefault("stages", {})[stage] = {
            "settings": settings,
            "recorded_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path(scenario).write_text(json.dumps(data, indent=2), encoding="utf-8")
        return True

    def differs(self, scenario: str, stage: str, settings: dict) -> bool:
        """True if a record exists and differs from ``settings`` (used by ``plan``/``status`` hints)."""
        recorded = self.load(scenario).get("stages", {}).get(stage, {}).get("settings")
        return recorded is not None and recorded != {k: _jsonable(v) for k, v in settings.items()}


def write_scenario_info(folder, scenario: str, stage: str, settings: dict, extra: dict | None = None) -> Path:
    """Write ``scenario_info.json`` into an output folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "scenario": scenario,
        "stage": stage,
        "settings": {k: _jsonable(v) for k, v in settings.items()},
        "written_at": datetime.now().isoformat(timespec="seconds"),
        **(extra or {}),
    }
    p = folder / "scenario_info.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p
