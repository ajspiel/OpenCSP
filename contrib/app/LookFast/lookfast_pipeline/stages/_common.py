"""Small helpers shared by stage wrappers (pure standard library)."""

from __future__ import annotations

from pathlib import Path


def s(path) -> str:
    """Wrapped modules expect ``str`` paths (they use ``os.path`` / ``file_tools``)."""
    return str(path)


def need_file(path: Path, what: str) -> list[str]:
    """``[]`` if ``path`` is a file, else a one-item list describing what is missing."""
    return [] if Path(path).is_file() else [f"{what}: {path}"]


def need_nonempty_dir(path: Path, what: str, pattern: str = "*") -> list[str]:
    """``[]`` if ``path`` is a folder containing at least one entry matching ``pattern``."""
    p = Path(path)
    if p.is_dir() and any(p.glob(pattern)):
        return []
    return [f"{what}: {p}{'' if p.is_dir() else ' (folder missing)'}"]
