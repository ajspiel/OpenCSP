"""
Stage wrappers — one module per processing section of the original driver.

Importing this package is cheap: every stage imports its processing module lazily inside
``run_unit`` / ``run_batch``. The execution order is defined by :data:`STAGE_CLASSES`.

To add a stage: write a module here, then add its class to :data:`STAGE_CLASSES` at the right
position (after everything in its ``requires``). See ``stages/README.md``.
"""

from ..core.registry import StageRegistry
from .accelerated_video import AcceleratedVideoStage
from .camera_adjust import CameraAdjustStage
from .celestial_vector_plots import CelestialVectorPlotsStage
from .celestial_vectors import CelestialVectorsStage
from .coverage_maps import CoverageMapsStage
from .frame_extraction import FrameExtractionStage
from .opencsp_plots import OpenCSPPlotsStage
from .pixel_transition_plots import PixelTransitionPlotsStage
from .pixel_transitions import PixelTransitionsStage
from .pointing_estimate import PointingEstimateStage
from .preprocessing import PreprocessingStage
from .time_history import TimeHistoryStage

#: Execution order (same order as the original driver).
STAGE_CLASSES = (
    PreprocessingStage,
    FrameExtractionStage,
    CoverageMapsStage,
    AcceleratedVideoStage,
    TimeHistoryStage,
    PixelTransitionsStage,
    PixelTransitionPlotsStage,
    CelestialVectorsStage,
    CelestialVectorPlotsStage,
    CameraAdjustStage,
    OpenCSPPlotsStage,
    PointingEstimateStage,
)


def default_registry() -> StageRegistry:
    """Registry with one instance of every standard stage, in execution order."""
    return StageRegistry([cls() for cls in STAGE_CLASSES])


__all__ = ["STAGE_CLASSES", "default_registry"] + [c.__name__ for c in STAGE_CLASSES]
