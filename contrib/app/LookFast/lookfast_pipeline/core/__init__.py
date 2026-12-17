"""
Framework core: paths, checkpoints, stage base class, registry, scenarios, pipeline runner.

Pure standard library — no stage/processing code is imported here. See ``core/README.md``.
"""

from .checkpoint import COMPLETE, FAILED, SKIPPED, CheckpointError, CheckpointStore, migrate_legacy
from .context import InputMissing, RunContext
from .layout import DATA_OUTPUT_FOLDERS, DEFAULT_SCENARIO, RunLayout
from .pipeline import Pipeline, PipelineBlocked, PipelineError, PipelineFailed, RunReport, Selection, format_plan
from .registry import RegistryError, StageRegistry
from .scenario import ScenarioConflict, ScenarioRegistry
from .stage import LevelSource, SkipUnit, Stage

__all__ = [
    "COMPLETE",
    "DATA_OUTPUT_FOLDERS",
    "DEFAULT_SCENARIO",
    "FAILED",
    "SKIPPED",
    "CheckpointError",
    "CheckpointStore",
    "InputMissing",
    "LevelSource",
    "Pipeline",
    "PipelineBlocked",
    "PipelineError",
    "PipelineFailed",
    "RegistryError",
    "RunContext",
    "RunLayout",
    "RunReport",
    "ScenarioConflict",
    "ScenarioRegistry",
    "Selection",
    "SkipUnit",
    "Stage",
    "StageRegistry",
    "format_plan",
    "migrate_legacy",
]
