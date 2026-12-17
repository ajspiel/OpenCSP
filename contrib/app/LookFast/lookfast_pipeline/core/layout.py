"""
:class:`RunLayout` — every file and folder path of a LookFast run, in one place.

The folder names are identical to the original driver, so the new pipeline can resume runs that
were started with ``lookfast_main_VCLI_argparse.py``::

    <primary_folder>/
        <video copy>.MOV
        interactive_scrubber_selections.json
        threshold_bmap_mask_paths.json
        full_processing_settings.ini
        0_checkpoints/                 lookfast_pipeline_checkpoint.json, runs/, logs/, scenarios/
        1_video_frames/
        2_video_frames_cropped/
        3_specific_cropped_frames/
        4_coverage_map/
        5_accelerated_test_video/
        6_time_history_output/<module_key>/
        7_pixel_timing_interrogation/<key>/
        8_pixel_vector_information/<key>/
        9_sofast_data_compare/<key>/mirror_RT_align/
        10_pointing_estimate/<key>/
        reference_images/

Stages must get paths from here (never build them inline) so a folder rename is a one-line change.
Pure standard library.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..config.levels import Level

DATA_OUTPUT_FOLDERS = (
    "0_checkpoints",
    "1_video_frames",
    "2_video_frames_cropped",
    "3_specific_cropped_frames",
    "4_coverage_map",
    "5_accelerated_test_video",
    "6_time_history_output",
    "7_pixel_timing_interrogation",
    "8_pixel_vector_information",
    "9_sofast_data_compare",
    "10_pointing_estimate",
    "reference_images",
)

CHECKPOINT_FILE = "lookfast_pipeline_checkpoint.json"
LEGACY_CHECKPOINT_FILE = "lookback_main_checkpoint.json"
DEFAULT_SCENARIO = "default"
_SCENARIO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def validate_scenario_name(name: str) -> str:
    """Scenario names become folder names: letters, digits, ``_ . -``; max 64 chars."""
    if not _SCENARIO_RE.match(name or ""):
        raise ValueError(
            f"Invalid scenario name {name!r}: use letters, digits, '_', '.', '-' (must start with a letter/digit)."
        )
    return name


@dataclass(frozen=True)
class RunLayout:
    """
    Paths for one run.

    Parameters
    ----------
    primary_folder:
        Top-level output folder (``primary_folder`` setting).
    video_file_name:
        File name (with extension) of the original video; the analysed copy lives in
        ``primary_folder`` under the same name. ``None`` if no video is configured.
    """

    primary_folder: Path
    video_file_name: str | None = None

    # ------------------------------------------------------------------ folders
    def folder(self, name: str) -> Path:
        """One of :data:`DATA_OUTPUT_FOLDERS` (validated)."""
        if name not in DATA_OUTPUT_FOLDERS:
            raise KeyError(f"Unknown output folder {name!r}")
        return self.primary_folder / name

    def create_folders(self) -> None:
        for name in DATA_OUTPUT_FOLDERS:
            (self.primary_folder / name).mkdir(parents=True, exist_ok=True)
        for sub in ("runs", "logs", "scenarios"):
            (self.checkpoint_folder / sub).mkdir(parents=True, exist_ok=True)

    @property
    def checkpoint_folder(self) -> Path:
        return self.primary_folder / "0_checkpoints"

    @property
    def checkpoint_file(self) -> Path:
        return self.checkpoint_folder / CHECKPOINT_FILE

    @property
    def legacy_checkpoint_file(self) -> Path:
        return self.checkpoint_folder / LEGACY_CHECKPOINT_FILE

    @property
    def runs_folder(self) -> Path:
        return self.checkpoint_folder / "runs"

    @property
    def logs_folder(self) -> Path:
        return self.checkpoint_folder / "logs"

    @property
    def scenarios_folder(self) -> Path:
        return self.checkpoint_folder / "scenarios"

    # ------------------------------------------------------------------ top-level files
    @property
    def video_copy(self) -> Path:
        if not self.video_file_name:
            raise ValueError("No video configured (og_video_path is unset).")
        return self.primary_folder / self.video_file_name

    @property
    def scrubber_selections(self) -> Path:
        return self.primary_folder / "interactive_scrubber_selections.json"

    @property
    def threshold_mask_index(self) -> Path:
        return self.primary_folder / "threshold_bmap_mask_paths.json"

    @property
    def full_processing_settings(self) -> Path:
        return self.primary_folder / "full_processing_settings.ini"

    # ------------------------------------------------------------------ stage-module checkpoints
    def module_checkpoint_name(self, base_name: str, level: Level | None = None) -> str:
        """
        File name for a wrapped module's internal checkpoint.

        With a level, ``"x_checkpoint_mp.json"`` -> ``"x_checkpoint_mp_50.json"``. This gives every
        level its own checkpoint; the original shared one file across levels so a newly added level
        looked already processed (KNOWN_BUGS.md #13).
        """
        if level is None:
            return base_name
        stem, dot, ext = base_name.rpartition(".")
        return f"{stem}_{level.key}.{ext}" if dot else f"{base_name}_{level.key}"

    def module_checkpoint_for_read(self, base_name: str, level: Level) -> str:
        """
        Name of a module checkpoint that a *later* stage reads (e.g. celestial plots read the
        celestial data checkpoint). Prefers the per-level file; falls back to the legacy shared
        file for levels that were completed by the original driver.
        """
        per_level = self.module_checkpoint_name(base_name, level)
        if (self.checkpoint_folder / per_level).exists() or not (self.checkpoint_folder / base_name).exists():
            return per_level
        return base_name

    # ------------------------------------------------------------------ per-level artifacts
    def coverage_mask_candidates(self, level: Level) -> list[Path]:
        """
        Compiled coverage maps written by ``coverage_map_mp`` for this level
        (``<prefix>_compiled_binary_map_<module_key>.png``; prefix is ``traditional`` or ``raw``).
        Exact-name matching replaces the original substring match (KNOWN_BUGS.md #14).
        """
        folder = self.folder("4_coverage_map")
        if not folder.is_dir():
            return []
        suffix = f"_compiled_binary_map_{level.module_key}.png"
        return sorted(p for p in folder.iterdir() if p.is_file() and p.name.endswith(suffix))

    def time_history_folder(self, level: Level) -> Path:
        return self.folder("6_time_history_output") / level.module_key

    def transitions_folder(self, level: Level) -> Path:
        return self.folder("7_pixel_timing_interrogation") / level.key

    def transitions_file(self, level: Level) -> Path:
        return self.transitions_folder(level) / f"time_history_transition_parallel_{level.key}_final.json.gz"

    def transition_plots_folder(self, level: Level) -> Path:
        return self.folder("7_pixel_timing_interrogation") / "pixel_timing_plots" / level.key

    def celestial_folder(self, level: Level) -> Path:
        return self.folder("8_pixel_vector_information") / level.key

    def celestial_file(self, level: Level) -> Path:
        return self.celestial_folder(level) / f"celestial_vector_data_mask_{level.key}.json.gz"

    def celestial_plots_folder(self, level: Level) -> Path:
        return self.celestial_folder(level) / "celestial_vector_plots"

    def camera_adjust_folder(self, level: Level) -> Path:
        return self.folder("9_sofast_data_compare") / level.key

    def solution_set_file(self, level: Level, n: int) -> Path:
        return self.camera_adjust_folder(level) / "mirror_RT_align" / f"mir_solution_set_{n}.json.gz"

    def opencsp_plot_folder(self, level: Level, n: int, scenario: str = DEFAULT_SCENARIO) -> Path:
        """
        ``.../mirror_RT_align/single_camera_solution_set_<n>`` for the default scenario (same as
        the original driver) and ``.../single_camera_solution_set_<n>/<scenario>`` otherwise.
        """
        base = self.camera_adjust_folder(level) / "mirror_RT_align" / f"single_camera_solution_set_{n}"
        return base if scenario == DEFAULT_SCENARIO else base / validate_scenario_name(scenario)

    def pointing_folder(self, level: Level) -> Path:
        return self.folder("10_pointing_estimate") / level.key
