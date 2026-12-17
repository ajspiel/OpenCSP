"""
:class:`CheckpointStore` — the pipeline's progress record (``0_checkpoints/lookfast_pipeline_checkpoint.json``).

Format (schema version 2)
-------------------------
::

    {
      "schema_version": 2,
      "created": "2026-12-16T10:00:00", "updated": "...",
      "legacy_migration": {...} | null,
      "stages": {
        "frame_extraction": {"status": "complete", "completed_at": "..."},
        "coverage_maps":    {"levels": {"50": {"status": "complete", "completed_at": "..."}}},
        "opencsp_plots":    {"scenarios": {"default": {"levels": {"50": {"status": "skipped", ...}}},
                                           "plots_v2": {"levels": {...}}}}
      },
      "runs": [{"run_id": "...", "started": "...", "argv": [...], "status": "complete", ...}]
    }

Only ``status == "complete"`` counts as done. ``failed`` and ``skipped`` entries are kept for the
``status`` report and are retried on the next run.

Writes are atomic: the JSON is written to a temporary file in the same folder, then renamed over
the real file, so an interrupted run can never leave a half-written checkpoint.

Legacy migration
----------------
If only the original driver's ``lookback_main_checkpoint.json`` exists, it is converted on first
load (the old file is copied to ``lookback_main_checkpoint.json.legacy.bak`` and otherwise left
alone, so the original script can still resume its own run). See docs/CHECKPOINTS.md.

Pure standard library.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

from ..config.levels import Level, LevelError, parse_levels

SCHEMA_VERSION = 2
COMPLETE, FAILED, SKIPPED = "complete", "failed", "skipped"
STATUSES = (COMPLETE, FAILED, SKIPPED)

#: Original driver ``Completed_Steps`` names -> pipeline stage names.
LEGACY_STEP_TO_STAGE = {
    "preprocessing": "preprocessing",
    "extracted_video_frames": "frame_extraction",
    "coverage_maps": "coverage_maps",
    "accelerated_video": "accelerated_video",
    "time_history": "time_history",
    "pixel_transitions": "pixel_transitions",
    "pixel_transition_plots": "pixel_transition_plots",
    "celestial_vectors_data": "celestial_vectors",
    "celestial_vectors_plots": "celestial_vector_plots",
    "lookfast_camera_adjust": "camera_adjust",
    "OpenCSP_backend_plotting": "opencsp_plots",
    "pointing_estimate": "pointing_estimate",
}

#: Original driver ``*_levels`` lists -> pipeline stage names.
LEGACY_LEVELS_TO_STAGE = {
    "coverage_maps_levels": "coverage_maps",
    "time_history_levels": "time_history",
    "pixel_transition_levels": "pixel_transitions",
    "pixel_transition_plot_levels": "pixel_transition_plots",
    "celestial_vectors_data_levels": "celestial_vectors",
    "celestial_vectors_plots_levels": "celestial_vector_plots",
    "lookfast_camera_adjust_levels": "camera_adjust",
    "pointing_estimate_levels": "pointing_estimate",
    # "opencsp_backend_plots_levels" is deliberately NOT imported: the original driver marked
    # levels complete even though the plotting call always failed (KNOWN_BUGS.md #7).
}
_LEGACY_NOT_IMPORTED = ("opencsp_backend_plots_levels",)
_NON_LEVEL_STAGES_IN_LEGACY = {"preprocessing", "frame_extraction", "accelerated_video"}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _level_key(level) -> str | None:
    if level is None:
        return None
    return level.key if isinstance(level, Level) else Level.parse(level).key


class CheckpointError(Exception):
    """Raised when a checkpoint file is unreadable or has an unsupported schema."""


class CheckpointStore:
    """
    Load, query, update and atomically save the pipeline checkpoint.

    Parameters
    ----------
    path:
        The v2 checkpoint file.
    legacy_path:
        Optional original-driver checkpoint to migrate when ``path`` does not exist yet.

    Every ``mark_*`` / ``reset`` call saves immediately, so progress survives a crash.

    Example
    -------
    >>> store = CheckpointStore(Path(tmp) / "ckpt.json")             # doctest: +SKIP
    >>> store.mark("coverage_maps", COMPLETE, level=Level.parse(0.5))  # doctest: +SKIP
    >>> store.is_complete("coverage_maps", level=Level.parse("50"))     # doctest: +SKIP
    True
    """

    def __init__(self, path, legacy_path=None):
        self.path = Path(path)
        self.legacy_path = Path(legacy_path) if legacy_path else None
        self.migration_report: dict | None = None
        self.data = self._load()

    # ------------------------------------------------------------------ load / save
    @staticmethod
    def empty() -> dict:
        now = _now()
        return {
            "schema_version": SCHEMA_VERSION,
            "created": now,
            "updated": now,
            "legacy_migration": None,
            "stages": {},
            "runs": [],
        }

    def _load(self) -> dict:
        if self.path.exists() and self.path.stat().st_size > 0:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                raise CheckpointError(
                    f"Checkpoint {self.path} is not valid JSON ({e}). Fix or delete it; "
                    f"a backup may exist next to it."
                ) from e
            if data.get("schema_version") != SCHEMA_VERSION:
                raise CheckpointError(
                    f"Checkpoint {self.path} has schema_version {data.get('schema_version')!r}; "
                    f"this pipeline supports {SCHEMA_VERSION}."
                )
            data.setdefault("stages", {})
            data.setdefault("runs", [])
            return data
        if self.legacy_path and self.legacy_path.exists() and self.legacy_path.stat().st_size > 0:
            legacy = json.loads(self.legacy_path.read_text(encoding="utf-8"))
            data, report = migrate_legacy(legacy, source=str(self.legacy_path))
            backup = self.legacy_path.with_name(self.legacy_path.name + ".legacy.bak")
            if not backup.exists():
                shutil.copy2(self.legacy_path, backup)
            report["backup"] = str(backup)
            data["legacy_migration"] = report
            self.migration_report = report
            self.data = data
            self.save()
            return data
        return self.empty()

    def save(self) -> None:
        """Atomically write the checkpoint (temp file + rename; retries briefly on locked files)."""
        self.data["updated"] = _now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.data, indent=2, sort_keys=False)
        fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            for attempt in range(10):
                try:
                    os.replace(tmp, self.path)
                    break
                except PermissionError:  # Windows/network share briefly locking the target
                    if attempt == 9:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    # ------------------------------------------------------------------ record access
    def _container(self, stage: str, scenario: str | None, create: bool) -> dict | None:
        stages = self.data["stages"]
        if stage not in stages:
            if not create:
                return None
            stages[stage] = {}
        node = stages[stage]
        if scenario is not None:
            scen = node.get("scenarios")
            if scen is None:
                if not create:
                    return None
                scen = node["scenarios"] = {}
            if scenario not in scen:
                if not create:
                    return None
                scen[scenario] = {}
            node = scen[scenario]
        return node

    def record(self, stage: str, level=None, scenario: str | None = None) -> dict | None:
        """The raw record dict for one unit of work, or ``None``."""
        node = self._container(stage, scenario, create=False)
        if node is None:
            return None
        key = _level_key(level)
        if key is None:
            return node if "status" in node else None
        return node.get("levels", {}).get(key)

    def is_complete(self, stage: str, level=None, scenario: str | None = None) -> bool:
        rec = self.record(stage, level, scenario)
        return bool(rec) and rec.get("status") == COMPLETE

    def completed_levels(self, stage: str, scenario: str | None = None) -> list[str]:
        """Sorted keys of levels with status ``complete``."""
        node = self._container(stage, scenario, create=False) or {}
        return sorted(k for k, r in node.get("levels", {}).items() if r.get("status") == COMPLETE)

    def mark(self, stage: str, status: str, level=None, scenario: str | None = None, **info) -> None:
        """Record the outcome of one unit of work and save."""
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        node = self._container(stage, scenario, create=True)
        rec = {"status": status, "completed_at" if status == COMPLETE else "at": _now(), **info}
        key = _level_key(level)
        if key is None:
            for k in [k for k in node if k not in ("levels", "scenarios")]:
                del node[k]
            node.update(rec)
        else:
            node.setdefault("levels", {})[key] = rec
        self.save()

    def reset(self, stage: str, level=None, scenario: str | None = None) -> bool:
        """
        Forget progress for a stage (optionally one level / one scenario). Returns ``True`` if
        anything was removed. Output files are *not* deleted.
        """
        stages = self.data["stages"]
        if stage not in stages:
            return False
        key = _level_key(level)
        removed = False
        if scenario is None and key is None:
            del stages[stage]
            removed = True
        else:
            node = self._container(stage, scenario, create=False)
            if node is not None:
                if key is None:
                    if scenario is not None:
                        del stages[stage]["scenarios"][scenario]
                        removed = True
                elif key in node.get("levels", {}):
                    del node["levels"][key]
                    removed = True
        if removed:
            self.save()
        return removed

    def scenarios(self, stage: str) -> list[str]:
        return sorted(self.data["stages"].get(stage, {}).get("scenarios", {}).keys())

    # ------------------------------------------------------------------ run history
    def begin_run(self, **info) -> str:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.data["runs"].append({"run_id": run_id, "started": _now(), "status": "running", **info})
        self.save()
        return run_id

    def end_run(self, run_id: str, status: str, **info) -> None:
        for run in reversed(self.data["runs"]):
            if run.get("run_id") == run_id:
                run.update({"finished": _now(), "status": status, **info})
                break
        self.save()


# ---------------------------------------------------------------------------------------------
def migrate_legacy(legacy: dict, source: str = "") -> tuple[dict, dict]:
    """
    Convert an original-driver checkpoint dict into a v2 checkpoint dict.

    Rules
    -----
    * Non-level steps in ``Completed_Steps`` (preprocessing, extracted_video_frames,
      accelerated_video) become ``complete``.
    * Level stages import their ``*_levels`` list (floats and keys both accepted, nested lists
      flattened). A level stage listed in ``Completed_Steps`` with an empty level list is *not*
      marked complete (we cannot know which levels were done) and is reported.
    * ``opencsp_backend_plots_levels`` is ignored (KNOWN_BUGS.md #7).
    * Unknown keys / names are reported, never silently dropped.

    Returns ``(v2_data, report)``.
    """
    data = CheckpointStore.empty()
    report = {"source": source, "migrated_at": _now(), "imported": {}, "not_imported": [], "unknown": []}
    stamp = {"status": COMPLETE, "completed_at": None, "source": "legacy"}

    steps = legacy.get("Completed_Steps", []) or []
    for step in dict.fromkeys(steps):  # de-duplicate, keep order (legacy appended repeatedly)
        stage = LEGACY_STEP_TO_STAGE.get(step)
        if stage is None:
            report["unknown"].append(f"Completed_Steps:{step}")
        elif stage in _NON_LEVEL_STAGES_IN_LEGACY:
            data["stages"][stage] = dict(stamp)
            report["imported"][stage] = "complete"

    for legacy_key, stage in LEGACY_LEVELS_TO_STAGE.items():
        try:
            levels = parse_levels(legacy.get(legacy_key, []))
        except LevelError as e:
            report["not_imported"].append(f"{legacy_key}: unparseable ({e})")
            continue
        if levels:
            data["stages"][stage] = {"levels": {l.key: dict(stamp) for l in levels}}
            report["imported"][stage] = sorted(l.key for l in levels)

    for step in dict.fromkeys(steps):
        stage = LEGACY_STEP_TO_STAGE.get(step)
        if stage and stage not in _NON_LEVEL_STAGES_IN_LEGACY and stage not in report["imported"]:
            report["not_imported"].append(
                f"{step}: listed as completed but no level list recorded; levels will be re-checked"
            )
    for k in _LEGACY_NOT_IMPORTED:
        if legacy.get(k):
            report["not_imported"].append(
                f"{k}={legacy[k]!r}: original driver marked these complete even when plotting failed"
            )
    known = {"Completed_Steps", *LEGACY_LEVELS_TO_STAGE, *_LEGACY_NOT_IMPORTED}
    report["unknown"] += [k for k in legacy if k not in known]
    return data, report
