"""
:class:`StageRegistry` — the ordered list of stages and name lookup.

Order matters: stages run in registration order, and every stage's ``requires`` must name stages
registered *before* it (checked at construction). Names can be looked up by canonical name, by a
legacy INI toggle key (``celestial_vectors_data``) or by a legacy checkpoint step name
(``lookfast_camera_adjust``), so old habits keep working on the command line.

Pure standard library.
"""

from __future__ import annotations

from .checkpoint import LEGACY_STEP_TO_STAGE
from .stage import Stage


class RegistryError(Exception):
    """Raised for duplicate names, unknown names or bad dependency order."""


class StageRegistry:
    """
    Parameters
    ----------
    stages:
        Stage *instances* in execution order.
    """

    def __init__(self, stages):
        self._stages: list[Stage] = list(stages)
        self._by_name: dict[str, Stage] = {}
        self._aliases: dict[str, str] = {}
        for idx, st in enumerate(self._stages):
            if not st.name:
                raise RegistryError(f"{type(st).__name__} has no name")
            if st.name in self._by_name:
                raise RegistryError(f"Duplicate stage name {st.name!r}")
            earlier = {s.name for s in self._stages[:idx]}
            for dep in st.requires:
                if dep not in earlier:
                    raise RegistryError(f"Stage {st.name!r} requires {dep!r}, which is not registered before it")
            self._by_name[st.name] = st
        for st in self._stages:
            for alias in st.legacy_toggle_keys:
                self._aliases.setdefault(alias, st.name)
        for legacy, canonical in LEGACY_STEP_TO_STAGE.items():
            if canonical in self._by_name:
                self._aliases.setdefault(legacy, canonical)

    def __iter__(self):
        return iter(self._stages)

    def __len__(self):
        return len(self._stages)

    @property
    def names(self) -> list[str]:
        return [s.name for s in self._stages]

    def resolve(self, name: str) -> str:
        """Canonical stage name for a canonical/legacy name (case- and dash-insensitive)."""
        key = name.strip().replace("-", "_")
        for candidate in (key, key.lower()):
            if candidate in self._by_name:
                return candidate
            if candidate in self._aliases:
                return self._aliases[candidate]
        raise RegistryError(f"Unknown stage {name!r}. Known stages: {', '.join(self.names)}")

    def get(self, name: str) -> Stage:
        return self._by_name[self.resolve(name)]

    def index(self, name: str) -> int:
        return self.names.index(self.resolve(name))

    def upstream_closure(self, names) -> list[str]:
        """All stages ``names`` depend on (transitively), in registry order, excluding ``names``."""
        wanted = {self.resolve(n) for n in names}
        out: set[str] = set()
        stack = list(wanted)
        while stack:
            for dep in self._by_name[stack.pop()].requires:
                if dep not in out:
                    out.add(dep)
                    stack.append(dep)
        return [n for n in self.names if n in out and n not in wanted]
