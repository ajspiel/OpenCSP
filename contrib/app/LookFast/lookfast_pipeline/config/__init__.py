"""
Settings layer: INI parsing, level handling and the typed :class:`LookFastConfig`.

Pure standard library — importable without numpy/OpenCV/OpenCSP. See ``config/README.md``.
"""

from .ini_loader import (
    PATH_KEYS,
    LoadedIni,
    SettingsFileError,
    normalize_path,
    parse_value,
    read_ini,
    write_ini,
    write_ini_sections,
)
from .levels import Level, LevelError, merge_levels, parse_levels
from .schema import ConfigError, LookFastConfig, dms_to_decimal, hms_to_timedelta

__all__ = [
    "PATH_KEYS",
    "ConfigError",
    "Level",
    "LevelError",
    "LoadedIni",
    "LookFastConfig",
    "SettingsFileError",
    "dms_to_decimal",
    "hms_to_timedelta",
    "merge_levels",
    "normalize_path",
    "parse_levels",
    "parse_value",
    "read_ini",
    "write_ini",
    "write_ini_sections",
]
