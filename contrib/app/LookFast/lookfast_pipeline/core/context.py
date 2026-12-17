"""
:class:`RunContext` — everything a stage may use, handed to every ``run_unit`` call.

Contents
--------
``ctx.config``     :class:`~lookfast_pipeline.config.LookFastConfig` (settings + CLI overrides)
``ctx.layout``     :class:`~lookfast_pipeline.core.layout.RunLayout` (all paths)
``ctx.store``      :class:`~lookfast_pipeline.core.checkpoint.CheckpointStore` (progress)
``ctx.scenario``   active scenario name (``"default"`` unless ``--scenario``)
``ctx.scenarios``  :class:`~lookfast_pipeline.core.scenario.ScenarioRegistry`
``ctx.logger``     run logger (console + ``0_checkpoints/logs/<run>.log``)

Shared, derived data is exposed as **lazy, cached methods** that read from disk, e.g.
:meth:`reference_pixel_key` and :meth:`threshold_mask`. This replaces the original driver's
local variables (``thresh_maps_paths``, ``reference_pixel_key``) that only existed if an earlier
branch had executed — the root cause of the ``NameError`` crashes on resumed runs
(KNOWN_BUGS.md #5).

Heavy imports (OpenCSP Camera, lookback_tools -> h5py/skyfield/cv2) happen *inside* the methods
that need them, so the context itself is cheap to build and test.
"""

from __future__ import annotations

import json
import logging
import shutil
from functools import cached_property
from pathlib import Path

from ..config.levels import Level
from ..config.schema import ConfigError, LookFastConfig
from .checkpoint import CheckpointStore
from .layout import DEFAULT_SCENARIO, RunLayout, validate_scenario_name
from .scenario import ScenarioRegistry


class InputMissing(Exception):
    """Raised by context helpers when an upstream artifact is not on disk."""


class RunContext:
    """
    Build with :meth:`RunContext.create`. Stages must treat the context as read-only except for
    the checkpoint store, which the pipeline (not the stage) updates.
    """

    def __init__(
        self,
        config: LookFastConfig,
        layout: RunLayout,
        store: CheckpointStore,
        scenario: str = DEFAULT_SCENARIO,
        logger: logging.Logger | None = None,
        force: bool = False,
    ):
        self.config = config
        self.layout = layout
        self.store = store
        self.scenario = validate_scenario_name(scenario)
        self.scenarios = ScenarioRegistry(layout.scenarios_folder)
        self.logger = logger or logging.getLogger("lookfast_pipeline")
        self.force = force

    @classmethod
    def create(
        cls, config: LookFastConfig, scenario: str = DEFAULT_SCENARIO, logger=None, force: bool = False
    ) -> "RunContext":
        """Build layout + checkpoint store from ``config`` (migrates a legacy checkpoint if present)."""
        og = config.get("og_video_path")
        layout = RunLayout(Path(str(config.primary_folder)), Path(str(og)).name if og else None)
        store = CheckpointStore(layout.checkpoint_file, layout.legacy_checkpoint_file)
        return cls(config, layout, store, scenario=scenario, logger=logger, force=force)

    # ------------------------------------------------------------------ workspace
    def prepare_workspace(self, copy_video: bool = True) -> None:
        """
        Create the output folder tree and (if ``copy_video``) copy the original video into
        ``primary_folder`` once. The original video is never modified. The CLI passes
        ``copy_video=False`` when no scheduled stage needs the video (e.g. a plots-only rerun
        while the original video's network share is offline).
        """
        self.layout.create_folders()
        og = self.config.get("og_video_path")
        if og is None or not copy_video:
            return
        og = Path(str(og))
        dest = self.layout.video_copy
        if dest.exists():
            return
        if not og.is_file():
            raise ConfigError(f"og_video_path does not exist and no copy is present in primary_folder: {og}")
        self.logger.info("Copying original video %s -> %s", og, dest)
        shutil.copy2(og, dest)

    # ------------------------------------------------------------------ module checkpoints
    def module_checkpoint(self, base_name: str, level: Level | None = None) -> str:
        """Per-level checkpoint file name for a wrapped module (see RunLayout.module_checkpoint_name)."""
        return self.layout.module_checkpoint_name(base_name, level)

    # ------------------------------------------------------------------ derived data (lazy)
    def reference_pixel_key(self) -> str:
        """
        Reference pixel as the ``"(row, col)"`` string the camera-adjust module expects.

        Source order: ``interactive_scrubber_selections.json`` (written by frame extraction),
        then the ``reference_pixel`` setting.
        """
        p = self.layout.scrubber_selections
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("reference_pixel"):
                return str(data["reference_pixel"])
        rp = self.config.reference_pixel
        if rp is not None:
            return f"({rp[0]}, {rp[1]})"
        raise InputMissing(
            f"No reference pixel: {p.name} is missing and 'reference_pixel' is not set. "
            "Run frame_extraction or set reference_pixel = (row, col)."
        )

    def threshold_mask(self, level: Level) -> Path:
        """The single compiled coverage map for ``level``; raises :class:`InputMissing` otherwise."""
        cands = self.layout.coverage_mask_candidates(level)
        if not cands:
            raise InputMissing(
                f"No compiled coverage map for level {level.key} in {self.layout.folder('4_coverage_map')} "
                f"(expected '*_compiled_binary_map_{level.module_key}.png'). Run coverage_maps for this level."
            )
        if len(cands) > 1:
            raise InputMissing(f"Several compiled coverage maps match level {level.key}: {[c.name for c in cands]}")
        if level.key != level.module_key:
            self.logger.warning(
                "Level %s is stored by the stage modules as '%s' (int() truncation, KNOWN_BUGS.md #18).",
                level.key,
                level.module_key,
            )
        return cands[0]

    @cached_property
    def _video_metadata(self) -> dict:
        import contrib.app.LookFast.lookback_tools as lbt

        return lbt.extract_detailed_video_metadata(str(self.layout.video_copy))

    def video_metadata(self) -> dict:
        """Metadata of the analysed video copy (cached)."""
        return self._video_metadata

    @cached_property
    def _camera(self):
        from opencsp.common.lib.camera.Camera import Camera

        self.config.check_required(["file_camera"])
        return Camera.load_from_hdf(str(self.config.get("file_camera")))

    def camera(self):
        """OpenCSP Camera loaded from ``file_camera`` (cached)."""
        return self._camera
