"""
Stage base class — the single extension point of the pipeline.

A *stage* is one processing section of the original driver (coverage maps, time history, ...).
Each stage is a small class that **declares** what it needs and **does** one thing:

.. code-block:: python

    class CelestialVectorsStage(Stage):
        name = "celestial_vectors"                 # CLI / checkpoint / [stages] name
        title = "Celestial vector solutions"
        requires = ("pixel_transitions",)          # upstream stages (same level)
        level_source = LevelSource.ANALYSIS        # NONE | CAM | ANALYSIS
        legacy_toggle_keys = ("celestial_vectors_data",)
        required_settings = ("celestial_object", "timezone", ...)

        def missing_inputs(self, ctx, level):      # files that must exist before running
            return [] if ctx.layout.transitions_file(level).exists() else [...]

        def run_unit(self, ctx, level):            # do the work for ONE level
            import contrib.app.LookFast.celestial_vectors as astro_math   # lazy heavy import
            astro_math.extract_pixel_timing_and_celestial_vectors_parallel(...)

The :class:`~lookfast_pipeline.core.pipeline.Pipeline` handles everything else: deciding which
levels are pending, dependency checks, ``--force``, checkpointing after every unit, timing,
logging, and error policy.

Rules for stage authors (see docs/ADDING_A_STAGE.md)
----------------------------------------------------
* Import heavy/processing modules **inside** ``run_unit``/``run_batch`` so unrelated runs never
  import them.
* Get every path from ``ctx.layout`` and every setting from ``ctx.config``.
* Never read another stage's in-memory variables. Read the files it wrote (via ``ctx`` helpers).
* Raise :class:`SkipUnit` to record "skipped" (e.g. optional input missing); any other exception
  records "failed".
"""

from __future__ import annotations

from abc import ABC
from enum import Enum
from typing import TYPE_CHECKING, ClassVar

from ..config.levels import Level

if TYPE_CHECKING:  # pragma: no cover
    from .context import RunContext


class LevelSource(Enum):
    """Which level list a stage iterates over."""

    NONE = "none"  # runs once per run (e.g. frame extraction)
    CAM = "cam"  # once per cam_intensity_fractions level
    ANALYSIS = "analysis"  # once per analysis_fractions level


class SkipUnit(Exception):
    """Raise from a stage to record the unit as *skipped* (not failed, not complete) with a reason."""


class Stage(ABC):
    """
    Base class for all stages. Subclasses set the class attributes and override
    :meth:`run_unit` (or :meth:`run_batch` when ``batch_levels = True``).
    """

    #: Unique snake_case name used on the CLI (``--only``), in ``[stages]`` and in checkpoints.
    name: ClassVar[str] = ""
    #: One-line human title for logs and ``status``.
    title: ClassVar[str] = ""
    #: Longer description shown by ``lookfast_pipeline stages``.
    description: ClassVar[str] = ""
    #: Upstream stage names that must be complete (for the same level) before this one runs.
    requires: ClassVar[tuple[str, ...]] = ()
    #: Which level list this stage iterates.
    level_source: ClassVar[LevelSource] = LevelSource.NONE
    #: Old flat-INI toggle keys that also enable/disable this stage.
    legacy_toggle_keys: ClassVar[tuple[str, ...]] = ()
    #: Toggle value when neither ``[stages]`` nor a legacy key sets it.
    enabled_by_default: ClassVar[bool] = True
    #: Settings keys that must be set if this stage will run (checked before anything runs).
    required_settings: ClassVar[tuple[str, ...]] = ()
    #: If True, progress is tracked per scenario (``--scenario``) and outputs go to scenario folders.
    scenario_aware: ClassVar[bool] = False
    #: Settings keys whose values define a scenario (recorded and compared between runs).
    scenario_settings_keys: ClassVar[tuple[str, ...]] = ()
    #: If True, :meth:`run_batch` receives all pending levels at once (module processes them together).
    batch_levels: ClassVar[bool] = False
    #: If True, a failure in this stage does not stop the pipeline (e.g. work-in-progress plotting).
    allow_failure: ClassVar[bool] = False

    # ------------------------------------------------------------------ declarations
    def is_enabled(self, ctx: "RunContext") -> bool:
        return ctx.config.toggle(self.name, self.legacy_toggle_keys, self.enabled_by_default)

    def levels(self, ctx: "RunContext") -> list[Level | None]:
        """Levels this stage should cover for this run (``[None]`` for non-level stages)."""
        if self.level_source is LevelSource.CAM:
            return list(ctx.config.cam_levels)
        if self.level_source is LevelSource.ANALYSIS:
            return list(ctx.config.analysis_levels)
        return [None]

    def tunable(self, ctx: "RunContext", key: str, default):
        """Shortcut for ``ctx.config.tunable(self.name, key, default)``."""
        return ctx.config.tunable(self.name, key, default)

    def missing_inputs(self, ctx: "RunContext", level: Level | None) -> list[str]:
        """
        Human-readable list of required input files/folders that do not exist for ``level``.
        Empty list means ready. Used for dependency checks and before each unit runs.
        """
        return []

    # ------------------------------------------------------------------ work
    def run_unit(self, ctx: "RunContext", level: Level | None) -> dict | None:
        """
        Do the work for one level (or once, for non-level stages).

        May return a small JSON-serializable dict stored with the checkpoint record
        (e.g. output paths). Raise :class:`SkipUnit` to record "skipped".
        """
        raise NotImplementedError(f"{type(self).__name__} must implement run_unit or run_batch")

    def run_batch(self, ctx: "RunContext", levels: list[Level]) -> dict | None:
        """
        For ``batch_levels = True`` stages: process all pending levels in one call. Every level
        is marked complete only if this returns without raising.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement run_batch")

    # ------------------------------------------------------------------ helpers
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<Stage {self.name}>"
