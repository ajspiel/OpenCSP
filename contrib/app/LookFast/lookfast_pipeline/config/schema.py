"""
:class:`LookFastConfig` — the validated, typed view of one run's settings.

Design
------
* **Lazy validation.** Settings are only checked when a stage asks for them. A plotting-only run
  therefore does not fail because ``observer_lat`` is missing. Before anything runs, the pipeline
  calls :meth:`LookFastConfig.check_required` with the union of the selected stages'
  ``required_settings`` so all problems are reported at once, up front.
* **One source of truth.** Settings come from the INI file, then CLI overrides are layered on top
  (:meth:`LookFastConfig.with_overrides`). The merged result is snapshotted to
  ``0_checkpoints/runs/<timestamp>_effective_settings.ini`` at the start of every run.
* **No stage knowledge.** This module does not import any stage; stages look up their own toggles
  and tunables via :meth:`toggle` / :meth:`tunable`.

This module is pure standard library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

from .ini_loader import PATH_KEYS, LoadedIni, normalize_path, parse_value, read_ini
from .levels import Level, LevelError, merge_levels, parse_levels


class ConfigError(Exception):
    """Raised when settings are missing or malformed. The message lists every problem found."""


# ---------------------------------------------------------------------------------------------
# Small pure helpers (unit-tested directly)
# ---------------------------------------------------------------------------------------------
DMS_CONVENTIONS = ("signed", "legacy")


def dms_to_decimal(dms, convention: str = "signed") -> float:
    """
    Convert ``(degrees, minutes, seconds)`` to decimal degrees.

    ``convention="signed"`` (default, correct)
        The sign of ``degrees`` applies to the whole angle:
        ``(-106, 30, 34.90)`` -> ``-106.50969``.
    ``convention="legacy"``
        Reproduces ``lookback_tools.lat_long_to_decimal`` exactly (``d + m/60 + s/3600``), which is
        wrong for negative degrees: ``(-106, 30, 34.90)`` -> ``-105.49031`` (KNOWN_BUGS.md #20).
        Use only to keep a run that was started with the old driver internally consistent.

    A negative-zero degree (``-0.0``) is honoured in signed mode: ``(-0.0, 30, 0)`` -> ``-0.5``.
    """
    if not (isinstance(dms, (list, tuple)) and len(dms) == 3):
        raise ConfigError(f"Expected a (deg, min, sec) 3-tuple, got {dms!r}")
    d, m, s = (float(x) for x in dms)
    if convention == "legacy":
        return d + m / 60 + s / 3600
    if convention != "signed":
        raise ConfigError(f"Unknown dms_convention {convention!r}; use one of {DMS_CONVENTIONS}")
    if m < 0 or s < 0:
        raise ConfigError(f"Minutes/seconds must be non-negative in signed convention: {dms!r}")
    sign = -1.0 if math.copysign(1.0, d) < 0 else 1.0
    return sign * (abs(d) + m / 60 + s / 3600)


def hms_to_timedelta(hms) -> timedelta:
    """
    ``(hours, minutes, seconds)`` -> :class:`datetime.timedelta`.

    The original driver called ``timedelta(h, m, s)``, which Python interprets as
    ``(days, seconds, microseconds)`` (KNOWN_BUGS.md #2). ``(1, 0, 0)`` was a one-*day* shift.
    """
    if not (isinstance(hms, (list, tuple)) and len(hms) == 3):
        raise ConfigError(f"camera_time_shift must be an (hours, minutes, seconds) 3-tuple, got {hms!r}")
    h, m, s = hms
    return timedelta(hours=h, minutes=m, seconds=s)


# ---------------------------------------------------------------------------------------------
# The config object
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LookFastConfig:
    """
    Immutable settings for one run.

    Attributes
    ----------
    values:
        Flat ``{key: value}`` settings (INI general sections + CLI overrides).
    stage_toggles:
        ``{stage_name_or_legacy_key: bool}`` from a ``[stages]`` section or CLI.
    stage_tunables:
        ``{stage_name: {key: value}}`` from ``[stage.<name>]`` sections or CLI.
    source_path:
        Settings file this config was read from (``None`` when built in code).
    added_cam_levels / added_analysis_levels:
        Extra levels requested on the command line for this run only.
    warnings:
        Non-fatal issues found while loading (shown at run start).
    """

    values: dict = field(default_factory=dict)
    stage_toggles: dict = field(default_factory=dict)
    stage_tunables: dict = field(default_factory=dict)
    source_path: Path | None = None
    added_cam_levels: tuple = ()
    added_analysis_levels: tuple = ()
    warnings: tuple = ()

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_ini(cls, path) -> "LookFastConfig":
        """Read a legacy or sectioned settings file."""
        return cls.from_loaded(read_ini(path))

    @classmethod
    def from_loaded(cls, loaded: LoadedIni) -> "LookFastConfig":
        warnings = tuple(f"Key '{k}' defined in more than one section; last value used." for k in loaded.duplicates)
        return cls(
            values=dict(loaded.values),
            stage_toggles=dict(loaded.stage_toggles),
            stage_tunables={k: dict(v) for k, v in loaded.stage_tunables.items()},
            source_path=loaded.path,
            warnings=warnings,
        )

    def with_overrides(
        self,
        values: dict | None = None,
        stage_toggles: dict | None = None,
        stage_tunables: dict | None = None,
        add_cam_levels=None,
        add_analysis_levels=None,
    ) -> "LookFastConfig":
        """
        Return a new config with CLI overrides applied (the original is unchanged).

        ``values`` entries given as strings are parsed with the same rules as INI text, so
        ``{"camera_time_shift": "(0, 0, 5)"}`` becomes a tuple.
        """
        new_vals = dict(self.values)
        for k, v in (values or {}).items():
            v = parse_value(v) if isinstance(v, str) else v
            new_vals[k] = normalize_path(v) if k in PATH_KEYS else v
        new_tog = dict(self.stage_toggles)
        new_tog.update({k: parse_value(v) if isinstance(v, str) else v for k, v in (stage_toggles or {}).items()})
        new_tun = {k: dict(v) for k, v in self.stage_tunables.items()}
        for stage, kv in (stage_tunables or {}).items():
            new_tun.setdefault(stage, {}).update({k: parse_value(v) if isinstance(v, str) else v for k, v in kv.items()})
        return replace(
            self,
            values=new_vals,
            stage_toggles=new_tog,
            stage_tunables=new_tun,
            added_cam_levels=tuple(merge_levels(self.added_cam_levels, parse_levels(add_cam_levels or []))),
            added_analysis_levels=tuple(
                merge_levels(self.added_analysis_levels, parse_levels(add_analysis_levels or []))
            ),
        )

    # ------------------------------------------------------------------ generic access
    def get(self, key: str, default=None):
        """Raw setting value (``None`` counts as unset)."""
        v = self.values.get(key)
        return default if v is None else v

    def has(self, key: str) -> bool:
        return self.values.get(key) not in (None, "")

    def check_required(self, keys) -> None:
        """Raise :class:`ConfigError` listing every key in ``keys`` that is unset."""
        missing = sorted({k for k in keys if not self.has(k)})
        if missing:
            src = f" in {self.source_path}" if self.source_path else ""
            raise ConfigError(f"Missing required settings{src}: {missing}")

    def toggle(self, stage_name: str, legacy_keys=(), default: bool = True) -> bool:
        """
        Is a stage enabled? Lookup order: ``[stages] <stage_name>``, ``[stages] <legacy key>``,
        then flat legacy keys (e.g. ``coverage_maps = True`` in ``[DEFAULT]``), then ``default``.
        Unset means *enabled* for most stages, matching the original ``is False`` checks.
        """
        for k in (stage_name, *legacy_keys):
            if self.stage_toggles.get(k) is not None:
                return bool(self.stage_toggles[k])
        for k in (stage_name, *legacy_keys):
            if self.values.get(k) is not None:
                return bool(self.values[k])
        return default

    def tunable(self, stage_name: str, key: str, default):
        """Per-stage tunable from ``[stage.<stage_name>] key = ...``, else ``default``."""
        v = self.stage_tunables.get(stage_name, {}).get(key)
        return default if v is None else v

    # ------------------------------------------------------------------ levels
    @property
    def cam_levels(self) -> list[Level]:
        """``cam_intensity_fractions`` plus CLI additions (analysis additions are included too)."""
        try:
            base = parse_levels(self.values.get("cam_intensity_fractions") or [])
        except LevelError as e:
            raise ConfigError(f"cam_intensity_fractions: {e}") from e
        return merge_levels(base, self.added_cam_levels, self.added_analysis_levels)

    @property
    def analysis_levels(self) -> list[Level]:
        """``analysis_fractions`` plus CLI additions. Must be a subset of :attr:`cam_levels`."""
        try:
            base = parse_levels(self.values.get("analysis_fractions") or [])
        except LevelError as e:
            raise ConfigError(f"analysis_fractions: {e}") from e
        levels = merge_levels(base, self.added_analysis_levels)
        extra = [l.key for l in levels if l not in set(self.cam_levels)]
        if extra:
            raise ConfigError(
                f"analysis_fractions {extra} are not in cam_intensity_fractions "
                f"{[l.key for l in self.cam_levels]}. Add them to cam_intensity_fractions "
                "(or use --add-analysis-fractions, which adds them to both)."
            )
        return levels

    # ------------------------------------------------------------------ typed accessors
    def path(self, key: str) -> Path | None:
        v = self.get(key)
        return None if v is None else Path(str(v))

    @property
    def primary_folder(self) -> Path:
        self.check_required(["primary_folder"])
        return Path(str(self.values["primary_folder"]))

    @property
    def dms_convention(self) -> str:
        conv = str(self.get("dms_convention", "signed")).lower()
        if conv not in DMS_CONVENTIONS:
            raise ConfigError(f"dms_convention must be one of {DMS_CONVENTIONS}, got {conv!r}")
        return conv

    def location(self, prefix: str) -> tuple[float, float, float]:
        """``(lat_deg, long_deg, elevation_m)`` for prefix ``"observer"`` or ``"target"``."""
        keys = [f"{prefix}_lat", f"{prefix}_long", f"{prefix}_elevation"]
        self.check_required(keys)
        conv = self.dms_convention
        return (
            dms_to_decimal(self.values[keys[0]], conv),
            dms_to_decimal(self.values[keys[1]], conv),
            float(self.values[keys[2]]),
        )

    @property
    def camera_time_shift(self) -> timedelta:
        """Unset -> zero shift (same as the original default)."""
        v = self.get("camera_time_shift")
        return timedelta(0) if v is None else hms_to_timedelta(v)

    @property
    def ideal_spot_cross_time(self) -> datetime:
        from zoneinfo import ZoneInfo

        self.check_required(["ideal_time_spot_cross_camera", "timezone"])
        t = self.values["ideal_time_spot_cross_camera"]
        # Lists are accepted because lookback_tools.custom_serializer now writes tuples as JSON lists.
        if not (isinstance(t, (list, tuple)) and len(t) == 6):
            raise ConfigError("ideal_time_spot_cross_camera must be (yyyy, mm, dd, hh, mm, ss).")
        return datetime(*[int(x) for x in t], tzinfo=ZoneInfo(str(self.values["timezone"])))

    @property
    def ideal_spot_details(self) -> dict:
        """Dict passed to ``pointing_estimate(ideal_spot_parameters=...)``. Unset keys use the module defaults."""
        return {
            "center": tuple(self.get("ideal_spot_center", (0, 0))),
            "axis_ratio": self.get("ideal_spot_axis_ratio", 1),
            "axis_orientation_angle": self.get("ideal_spot_axis_orientation_angle", 0),
            "traverse_direction": self.get("ideal_spot_traverse_direction", 0.0),
        }

    @property
    def reference_pixel(self) -> tuple[int, int] | None:
        v = self.get("reference_pixel")
        if v is None:
            return None
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            raise ConfigError(f"reference_pixel must be (row, column), got {v!r}")
        return (int(v[0]), int(v[1]))

    def optional_int(self, key: str) -> int | None:
        """Integer setting where 0 is a valid value (the original treated 0 as unset)."""
        v = self.get(key)
        if v is None:
            return None
        if isinstance(v, bool):
            raise ConfigError(f"{key} must be an integer, got {v!r}")
        return int(v)

    # ------------------------------------------------------------------ static checks
    def validate_static(self) -> list[str]:
        """
        Cheap checks that do not depend on which stages run. Returns a list of problems
        (empty when valid). The pipeline turns a non-empty list into a :class:`ConfigError`.
        """
        problems = []
        try:
            self.analysis_levels  # also validates cam_levels
        except ConfigError as e:
            problems.append(str(e))
        for key in ("observer_lat", "observer_long", "target_lat", "target_long"):
            v = self.values.get(key)
            if v is not None and not (isinstance(v, (list, tuple)) and len(v) == 3):
                problems.append(f"{key} must be a (deg, min, sec) 3-tuple, got {v!r}")
        for key, n in (("camera_time_shift", 3), ("ideal_time_spot_cross_camera", 6), ("reference_pixel", 2)):
            v = self.values.get(key)
            if v is not None and not (isinstance(v, (list, tuple)) and len(v) == n):
                problems.append(f"{key} must be a {n}-tuple, got {v!r}")
        try:
            self.dms_convention
        except ConfigError as e:
            problems.append(str(e))
        start, end = self.values.get("start_frame"), self.values.get("end_frame")
        if isinstance(start, int) and isinstance(end, int) and end < start:
            problems.append(f"end_frame ({end}) is before start_frame ({start})")
        return problems

    # ------------------------------------------------------------------ snapshot
    def to_sections(self) -> dict:
        """Sectioned dict for :func:`ini_loader.write_ini_sections` (round-trips through read_ini)."""
        values = dict(self.values)
        values["cam_intensity_fractions"] = [l.fraction for l in self._safe(lambda: self.cam_levels, [])]
        values["analysis_fractions"] = [l.fraction for l in self._safe(lambda: self.analysis_levels, [])]
        sections = {"settings": values, "stages": dict(self.stage_toggles)}
        for stage, kv in sorted(self.stage_tunables.items()):
            sections[f"stage.{stage}"] = dict(kv)
        return sections

    @staticmethod
    def _safe(fn, default):
        try:
            return fn()
        except ConfigError:
            return default
