"""
Intensity / analysis *levels* — one canonical representation for the whole pipeline.

Background
----------
LookFast thresholds camera frames at "intensity fractions" (0.0 = dark, 1.0 = saturated).
The original driver accepted these in many spellings (``0.5``, ``50``, ``"50"``, ``"0.5"``) and
converted them in three slightly different helper functions. This module replaces those helpers
with a single immutable value object, :class:`Level`.

Two keys per level
------------------
``Level.key``
    Canonical two-digit percent key, computed with ``round()``: 0.29 -> ``"29"``.
    Used for pipeline checkpoints and for folders the *driver* names
    (``7_pixel_timing_interrogation/<key>``, ``8_...``, ``9_...``, ``10_...``).

``Level.module_key``
    The key the wrapped *stage modules* compute internally with ``int(fraction * 100)``
    (truncation). Floating point makes ``int(0.29 * 100) == 28``, so for some fractions the
    modules write ``..._28.png`` / ``6_time_history_output/28`` while the driver expected 29
    (KNOWN_BUGS.md #18). Paths that point at module-generated output use ``module_key``.

Examples
--------
>>> Level.parse(0.5).key, Level.parse("50").key, Level.parse(50).key
('50', '50', '50')
>>> Level.parse(0.29).key, Level.parse(0.29).module_key
('29', '28')
>>> [lvl.key for lvl in parse_levels([0.5, "40", 0.05])]
['50', '40', '05']
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


class LevelError(ValueError):
    """Raised when a level value cannot be parsed or is out of range."""


@dataclass(frozen=True, order=True)
class Level:
    """
    One intensity level, stored as an integer percent in [0, 100].

    Build instances with :meth:`Level.parse` rather than the constructor so that every accepted
    spelling is normalized the same way.
    """

    percent: int

    def __post_init__(self):
        if not isinstance(self.percent, int) or isinstance(self.percent, bool):
            raise LevelError(f"Level percent must be an int, got {self.percent!r}")
        if not 0 <= self.percent <= 100:
            raise LevelError(f"Level percent {self.percent} out of range [0, 100].")

    # ------------------------------------------------------------------ parsing
    @classmethod
    def parse(cls, value) -> "Level":
        """
        Parse any accepted level spelling.

        Rules (identical to the original driver's heuristics):

        * ``str`` made only of digits -> percent  (``"50"`` -> 50 %, ``"05"`` -> 5 %)
        * other ``str`` -> parsed as a number, then the numeric rules apply
        * number ``<= 1`` -> fraction (``0.5`` -> 50 %, ``1`` -> 100 %)
        * number ``> 1``  -> percent (``50`` -> 50 %)

        Note the deliberate ambiguity inherited from the original code: the integer ``1`` means
        100 %, not 1 %. Write ``0.01`` (or the string ``"01"``) for 1 %.
        """
        if isinstance(value, Level):
            return value
        if isinstance(value, bool):
            raise LevelError(f"Boolean {value!r} is not a valid level.")
        if isinstance(value, str):
            s = value.strip()
            if not s:
                raise LevelError("Empty string is not a valid level.")
            if s.isdigit():
                return cls(int(s))
            try:
                value = float(s)
            except ValueError as e:
                raise LevelError(f"Could not parse level value {value!r}.") from e
        if isinstance(value, (int, float)):
            x = float(value)
            if x < 0:
                raise LevelError(f"Level {value!r} is negative.")
            percent = int(round(x * 100)) if x <= 1.0 else int(round(x))
            return cls(percent)
        raise LevelError(f"Unsupported type for level value: {type(value).__name__}")

    # --------------------------------------------------------------- properties
    @property
    def fraction(self) -> float:
        """Level as a fraction in [0, 1] (the form the stage modules expect)."""
        return self.percent / 100.0

    @property
    def key(self) -> str:
        """Canonical 2-digit key ("05", "50", "100")."""
        return f"{self.percent:02d}"

    @property
    def module_key(self) -> str:
        """Key exactly as the wrapped stage modules derive it: ``f"{int(fraction * 100):02d}"``."""
        return f"{int(self.fraction * 100):02d}"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.key


def _flatten(values):
    if values is None:
        return
    if isinstance(values, (list, tuple, set, frozenset)):
        for v in values:
            yield from _flatten(v)
    else:
        yield values


def parse_levels(values) -> list[Level]:
    """
    Parse a scalar, list, or arbitrarily nested list of level values.

    Duplicates are removed; the first-seen order is preserved (order matters only for logging).

    >>> [l.key for l in parse_levels([[0.5, "50"], 0.4])]
    ['50', '40']
    """
    out: list[Level] = []
    seen = set()
    for v in _flatten(values):
        lvl = Level.parse(v)
        if lvl not in seen:
            seen.add(lvl)
            out.append(lvl)
    return out


def merge_levels(*groups: Iterable[Level]) -> list[Level]:
    """Union of several level lists, keeping first-seen order."""
    return parse_levels([list(g) for g in groups])


def keys(levels: Iterable[Level]) -> list[str]:
    """Convenience: ``[lvl.key for lvl in levels]``."""
    return [lvl.key for lvl in levels]
