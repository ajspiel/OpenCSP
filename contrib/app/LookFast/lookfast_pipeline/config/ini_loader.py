"""
Read LookFast settings ``.ini`` files.

Two layouts are accepted, and they can be mixed:

1. **Legacy flat layout** (all existing LookFast INIs) — everything in ``[DEFAULT]``::

       [DEFAULT]
       primary_folder = r"C:\\data\\run1"
       cam_intensity_fractions = [0.5, 0.4]
       coverage_maps = True

2. **Sectioned layout** (optional, see ``examples/settings_sectioned_example.ini``)::

       [paths]
       primary_folder = r"C:\\data\\run1"
       [analysis]
       cam_intensity_fractions = [0.5, 0.4]
       [stages]
       coverage_maps = True
       [stage.coverage_maps]
       batch_size = 2000

   Keys in any section other than ``[stages]`` and ``[stage.<name>]`` are merged into one flat
   namespace, so ``[paths]``/``[analysis]``/``[site]`` are purely organizational.

Value parsing (:func:`parse_value`) fixes two problems of the original parser:

* ``"1"``/``"0"`` were converted to ``True``/``False``, so ``ideal_spot_axis_ratio = 1`` became
  ``True`` and ``start_frame = 0`` became ``False`` (KNOWN_BUGS.md #12). Only the words
  true/false/yes/no/on/off are booleans now.
* Inline comments (``value  # comment``) are stripped by configparser instead of relying on
  ``ast.literal_eval`` silently ignoring them (it failed when the comment contained a comma).

This module is pure standard library so it can be imported and tested without numpy/OpenCV.
"""

from __future__ import annotations

import ast
import configparser
from dataclasses import dataclass, field
from pathlib import Path

# Keys whose string values are file-system paths and get slash-normalized.
PATH_KEYS = frozenset(
    {
        "primary_folder",
        "og_video_path",
        "file_camera",
        "reference_image_path",
        "reference_regions_json_path",
        "video_path",
        "ephem_path",
        "opencsp_plotting_settings",
        "opencsp_mirror_configuration",
    }
)

_TRUE_WORDS = {"true", "yes", "on"}
_FALSE_WORDS = {"false", "no", "off"}
_NONE_WORDS = {"none", "null"}

# A section name configparser will never see in a LookFast file; this turns the special
# configparser DEFAULT section into an ordinary section so its keys are not copied into
# every other section.
_NO_DEFAULT_SECTION = "__lookfast_pipeline_no_default_section__"


class SettingsFileError(Exception):
    """Raised when a settings file cannot be read."""


def normalize_path(value):
    """
    Normalize Windows drive-letter and UNC paths to forward slashes (works on every OS).

    ``r"\\\\server\\share\\x"`` -> ``"//server/share/x"``; ``r"C:\\a\\b"`` -> ``"C:/a/b"``.
    Other values are returned unchanged.
    """
    if isinstance(value, str):
        if value.startswith(("\\\\", "//")) or (len(value) > 1 and value[1] == ":"):
            return value.replace("\\", "/")
    return value


def parse_value(value):
    """
    Convert one raw INI string into a Python value.

    ======================  =========================
    INI text                result
    ======================  =========================
    ``(empty)``/``None``    ``None``
    ``True``/``yes``/``on`` ``True`` (case-insensitive)
    ``1`` / ``0``           ``1`` / ``0`` (ints, *not* bools)
    ``1.5``                 ``1.5``
    ``[0.5, 0.4]``          ``[0.5, 0.4]``
    ``(34, 57, 44.5)``      ``(34, 57, 44.5)``
    ``r"C:\\x"`` / ``"s"``  ``'C:\\x'`` / ``'s'``
    ``0.5, 0.4``            ``[0.5, 0.4]`` (bare comma list)
    anything else           the stripped string
    ======================  =========================
    """
    if not isinstance(value, str):
        return value
    s = value.strip()
    if s == "" or s.lower() in _NONE_WORDS:
        return None
    low = s.lower()
    if low in _TRUE_WORDS:
        return True
    if low in _FALSE_WORDS:
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    # Python literals: lists, tuples, dicts, quoted / raw strings.
    if s[0] in "[({'\"" or s[:2].lower() in ("r'", 'r"'):
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError):
            pass
    if "," in s:
        return [parse_value(item) for item in s.split(",")]
    return s


def _clean(key: str, raw: str):
    v = parse_value(raw)
    if key in PATH_KEYS:
        if v == "":
            v = None
        v = normalize_path(v)
    return v


@dataclass
class LoadedIni:
    """
    Raw result of reading one settings file.

    Attributes
    ----------
    path:
        The file that was read.
    values:
        Flat ``{key: parsed_value}`` from every general section (legacy ``[DEFAULT]`` included).
    stage_toggles:
        ``{key: value}`` from a ``[stages]`` section (sectioned layout only).
    stage_tunables:
        ``{stage_name: {key: value}}`` from ``[stage.<name>]`` sections.
    duplicates:
        Keys defined in more than one general section (last one wins) — reported as warnings.
    """

    path: Path
    values: dict = field(default_factory=dict)
    stage_toggles: dict = field(default_factory=dict)
    stage_tunables: dict = field(default_factory=dict)
    duplicates: list = field(default_factory=list)


def read_ini(path) -> LoadedIni:
    """
    Read a LookFast settings file (legacy flat or sectioned layout).

    Raises
    ------
    SettingsFileError
        If the file does not exist or cannot be parsed.
    """
    path = Path(path)
    if not path.is_file():
        raise SettingsFileError(f"Settings file not found: {path}")
    cp = configparser.ConfigParser(
        interpolation=None, inline_comment_prefixes=("#",), default_section=_NO_DEFAULT_SECTION
    )
    try:
        cp.read(path, encoding="utf-8")
    except configparser.Error as e:
        raise SettingsFileError(f"Could not parse {path}: {e}") from e

    out = LoadedIni(path=path)
    for section in cp.sections():
        sec_low = section.strip().lower()
        items = {k: _clean(k, v) for k, v in cp.items(section)}
        if sec_low == "stages":
            out.stage_toggles.update(items)
        elif sec_low.startswith("stage."):
            out.stage_tunables.setdefault(sec_low[len("stage.") :], {}).update(items)
        else:
            for k, v in items.items():
                if k in out.values:
                    out.duplicates.append(k)
                out.values[k] = v
    return out


def write_ini_sections(sections: dict, path, header: str | None = None) -> Path:
    """
    Write ``{section_name: {key: value}}`` as an INI file that :func:`read_ini` reads back identically.

    Values are written as Python literals (``repr``) so tuples stay tuples and paths stay strings.
    Empty sections are omitted.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if header:
        lines += [f"# {line}" if line else "#" for line in header.splitlines()]
    for section, values in sections.items():
        if not values:
            continue
        lines.append(f"[{section}]")
        for k in sorted(values):
            v = values[k]
            lines.append(f"{k} = {'None' if v is None else repr(v)}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_ini(values: dict, path, section: str = "DEFAULT", header: str | None = None) -> Path:
    """Write a flat ``{key: value}`` dict into a single section (see :func:`write_ini_sections`)."""
    return write_ini_sections({section: values}, path, header=header)
