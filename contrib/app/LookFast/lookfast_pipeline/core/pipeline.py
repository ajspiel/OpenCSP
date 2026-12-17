"""
:class:`Pipeline` — decides *what* to run, checks dependencies, runs stages, records progress.

How a run is decided
--------------------
1. **Stage selection** (:class:`Selection`)
   * ``only``   – exactly these stages (overrides INI toggles: naming a stage runs it).
   * ``start``/``stop`` – a contiguous slice of the registry (``--from`` / ``--to``), toggles respected.
   * ``skip``   – remove stages.
   * ``with_deps`` – also include upstream stages of the selection (they only do pending work).
2. **Units**: for every selected stage, each level (or once, for non-level stages; per scenario for
   scenario-aware stages) is a *unit*. A unit is ``done`` if the checkpoint says complete
   (unless ``force``), else it is scheduled to ``run``.
3. **Dependencies**: a scheduled unit needs every ``requires`` stage complete *for the same level*
   — either in the checkpoint, scheduled earlier in this run, or (fallback) the stage's
   ``missing_inputs`` finds the input files on disk. Otherwise the unit is ``blocked`` and the run
   stops *before doing any work* with a message telling you what to add (``keep_going`` skips
   blocked units instead).
4. **Settings**: the union of ``required_settings`` of all stages with work is checked up front.

How a run executes
------------------
Stages run in registry order. After **every** unit the checkpoint is saved (complete / skipped /
failed + duration). A failing unit stops the run unless the stage has ``allow_failure`` or
``keep_going`` is set. Interrupting a run (Ctrl-C) loses at most the unit in progress; the wrapped
modules' own checkpoints usually let that unit resume part-way.

Pure standard library; stages do their own heavy imports.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field

from ..config.levels import Level
from .checkpoint import COMPLETE, FAILED, SKIPPED
from .context import RunContext
from .layout import DEFAULT_SCENARIO
from .registry import StageRegistry
from .stage import LevelSource, SkipUnit, Stage

RUN, DONE, BLOCKED = "run", "done", "blocked"


class PipelineError(Exception):
    """Base class for pipeline-level errors."""


class PipelineBlocked(PipelineError):
    """Raised before any work when scheduled units have unmet dependencies."""


class PipelineFailed(PipelineError):
    """Raised after a unit failed in a stage without ``allow_failure``."""


@dataclass(frozen=True)
class Selection:
    """Which stages/levels to consider. All fields optional; the default means "everything enabled"."""

    only: tuple = ()
    start: str | None = None
    stop: str | None = None
    skip: tuple = ()
    levels: tuple = ()  # tuple[Level]; empty = all configured levels
    force: bool = False
    with_deps: bool = False
    keep_going: bool = False


@dataclass
class UnitPlan:
    level: Level | None
    action: str  # RUN | DONE | BLOCKED
    reason: str = ""

    @property
    def label(self) -> str:
        return "-" if self.level is None else self.level.key


@dataclass
class StagePlan:
    stage: Stage
    selected: bool
    enabled: bool
    scenario: str | None
    units: list = field(default_factory=list)
    note: str = ""
    explicit: bool = False  # named via --only

    @property
    def to_run(self) -> list[UnitPlan]:
        return [u for u in self.units if u.action == RUN]

    @property
    def blocked(self) -> list[UnitPlan]:
        return [u for u in self.units if u.action == BLOCKED]


@dataclass
class UnitResult:
    stage: str
    level: str
    status: str
    seconds: float
    message: str = ""


@dataclass
class RunReport:
    run_id: str | None
    results: list = field(default_factory=list)
    stopped_early: bool = False

    def counts(self) -> dict:
        out: dict = {}
        for r in self.results:
            out[r.status] = out.get(r.status, 0) + 1
        return out


class Pipeline:
    """
    Parameters
    ----------
    registry:
        :class:`StageRegistry` with the stages to run, in order.
    """

    def __init__(self, registry: StageRegistry):
        self.registry = registry

    # ================================================================== planning
    def select(self, ctx: RunContext, sel: Selection) -> tuple[list[str], set[str]]:
        """Return (selected stage names in order, names requested explicitly via ``only``)."""
        names = self.registry.names
        explicit: set[str] = set()
        if sel.only:
            explicit = {self.registry.resolve(n) for n in sel.only}
            chosen = [n for n in names if n in explicit]
        else:
            lo = self.registry.index(sel.start) if sel.start else 0
            hi = self.registry.index(sel.stop) if sel.stop else len(names) - 1
            if lo > hi:
                raise PipelineError(f"--from {sel.start} comes after --to {sel.stop}")
            chosen = names[lo : hi + 1]
        skip = {self.registry.resolve(n) for n in sel.skip}
        chosen = [n for n in chosen if n not in skip]
        chosen = [n for n in chosen if n in explicit or self.registry.get(n).is_enabled(ctx)]
        if sel.with_deps:
            extra = set(self.registry.upstream_closure(chosen)) - skip
            chosen = [n for n in names if n in extra or n in chosen]
        return chosen, explicit

    def _unit_levels(self, stage: Stage, ctx: RunContext, sel: Selection) -> list:
        levels = stage.levels(ctx)
        if sel.levels and stage.level_source is not LevelSource.NONE:
            wanted = set(sel.levels)
            levels = [l for l in levels if l in wanted]
        return levels

    def _dep_level(self, dep: Stage, level):
        return None if dep.level_source is LevelSource.NONE else level

    def _deps_satisfied(self, stage: Stage, level, ctx: RunContext, scheduled: dict) -> tuple[bool, str]:
        unmet = []
        for dep_name in stage.requires:
            dep = self.registry.get(dep_name)
            dl = self._dep_level(dep, level)
            dkey = "-" if dl is None else dl.key
            if ctx.store.is_complete(dep_name, dl) or dkey in scheduled.get(dep_name, set()):
                continue
            unmet.append(f"{dep_name}[{dkey}]")
        if not unmet:
            return True, ""
        missing = stage.missing_inputs(ctx, level)
        if not missing:
            return True, f"upstream {', '.join(unmet)} not in checkpoint but inputs found on disk"
        return False, f"needs {', '.join(unmet)}; missing: {'; '.join(missing)}"

    def plan(self, ctx: RunContext, sel: Selection = Selection()) -> list[StagePlan]:
        """Compute the full plan without running anything (also used by ``plan``/``--dry-run``)."""
        chosen, explicit = self.select(ctx, sel)
        scheduled: dict[str, set[str]] = {}
        plans = []
        for stage in self.registry:
            selected = stage.name in chosen
            enabled = stage.is_enabled(ctx)
            scenario = ctx.scenario if stage.scenario_aware else None
            sp = StagePlan(stage, selected, enabled, scenario, explicit=stage.name in explicit)
            if not selected:
                sp.note = "disabled in settings" if not enabled else "not selected"
                plans.append(sp)
                continue
            if stage.name in explicit and not enabled:
                sp.note = "disabled in settings but requested explicitly"
            for level in self._unit_levels(stage, ctx, sel):
                if ctx.store.is_complete(stage.name, level, scenario) and not sel.force:
                    sp.units.append(UnitPlan(level, DONE, "complete in checkpoint"))
                    continue
                ok, why = self._deps_satisfied(stage, level, ctx, scheduled)
                if ok:
                    reason = "forced" if sel.force and ctx.store.is_complete(stage.name, level, scenario) else "pending"
                    sp.units.append(UnitPlan(level, RUN, f"{reason}{'; ' + why if why else ''}"))
                    scheduled.setdefault(stage.name, set()).add("-" if level is None else level.key)
                else:
                    sp.units.append(UnitPlan(level, BLOCKED, why))
            if stage.scenario_aware and stage.scenario_settings_keys:
                settings = {k: ctx.config.get(k) for k in stage.scenario_settings_keys}
                if ctx.scenarios.differs(ctx.scenario, stage.name, settings) and not sp.to_run:
                    sp.note = (
                        f"settings differ from those recorded for scenario '{ctx.scenario}' — "
                        "use --scenario NAME (new folder) or --force (re-run in place)"
                    )
            plans.append(sp)
        return plans

    # ================================================================== execution
    def run(self, ctx: RunContext, sel: Selection = Selection(), argv=None, on_start=None) -> RunReport:
        """
        Plan, validate, then execute. Raises :class:`PipelineBlocked` / :class:`PipelineFailed`.

        ``on_start(run_id)`` is called once validation passed and the run is recorded (the CLI uses
        it to attach the per-run log file and write the effective-settings snapshot).
        """
        plans = self.plan(ctx, sel)
        blocked = [(p.stage.name, u) for p in plans for u in p.blocked]
        if blocked and not sel.keep_going:
            lines = [f"  {name}[{u.label}]: {u.reason}" for name, u in blocked]
            raise PipelineBlocked(
                "Cannot run — unmet dependencies:\n"
                + "\n".join(lines)
                + "\nAdd the upstream stages (e.g. --with-deps), or --keep-going to skip these units."
            )
        work = [p for p in plans if p.to_run]
        required = sorted({k for p in work for k in p.stage.required_settings})
        ctx.config.check_required(required)
        # Scenario settings are verified for stages with work, and also for stages the user asked
        # for explicitly or under a named scenario — so reusing a scenario name with different
        # settings is refused instead of silently doing nothing.
        scenario_checks = [
            p for p in plans
            if p.selected and (p.to_run or p.explicit or ctx.scenario != DEFAULT_SCENARIO)
        ]
        for p in scenario_checks:
            if p.stage.scenario_aware and p.stage.scenario_settings_keys:
                settings = {k: ctx.config.get(k) for k in p.stage.scenario_settings_keys}
                ctx.scenarios.ensure(ctx.scenario, p.stage.name, settings, force=sel.force)

        log = ctx.logger
        run_id = ctx.store.begin_run(
            argv=list(argv or []),
            settings=str(ctx.config.source_path) if ctx.config.source_path else None,
            scenario=ctx.scenario,
            planned={p.stage.name: [u.label for u in p.to_run] for p in work},
        )
        report = RunReport(run_id)
        if on_start is not None:
            on_start(run_id)
        if not work:
            log.info("Nothing to do — every selected unit is complete. (Use --force to redo, or `status` to inspect.)")
        status = "complete"
        try:
            for p in work:
                if not self._execute_stage(ctx, p, sel, report):
                    report.stopped_early = True
                    status = "failed"
                    break
        except KeyboardInterrupt:
            status = "interrupted"
            ctx.store.end_run(run_id, status, counts=report.counts())
            raise
        ctx.store.end_run(run_id, status, counts=report.counts())
        if report.stopped_early:
            last = report.results[-1]
            raise PipelineFailed(f"Stage {last.stage}[{last.level}] failed: {last.message}")
        return report

    def _ready_now(self, ctx: RunContext, stage: Stage, level) -> tuple[bool, str]:
        """Re-check dependencies at execution time (an upstream unit may have failed in this run)."""
        return self._deps_satisfied(stage, level, ctx, scheduled={})

    def _execute_stage(self, ctx: RunContext, p: StagePlan, sel: Selection, report: RunReport) -> bool:
        """Run one stage's units. Returns False if the pipeline must stop."""
        stage, log = p.stage, ctx.logger
        log.info("=== %s (%s) — %d unit(s): %s", stage.title or stage.name, stage.name, len(p.to_run), ", ".join(u.label for u in p.to_run))
        ready, units = [], []
        for u in p.to_run:
            ok, why = self._ready_now(ctx, stage, u.level)
            if ok:
                units.append(u)
                ready.append(u.level)
            else:
                log.warning("Skipping %s[%s]: %s", stage.name, u.label, why)
                report.results.append(UnitResult(stage.name, u.label, "blocked", 0.0, why))
        if not units:
            return True

        if stage.batch_levels and stage.level_source is not LevelSource.NONE:
            batches = [(ready, ", ".join(u.label for u in units))]
        else:
            batches = [([u.level], u.label) for u in units]

        for levels, label in batches:
            t0 = time.perf_counter()
            status, msg, info = COMPLETE, "", None
            try:
                if stage.batch_levels and stage.level_source is not LevelSource.NONE:
                    info = stage.run_batch(ctx, levels)
                else:
                    info = stage.run_unit(ctx, levels[0])
            except SkipUnit as e:
                status, msg = SKIPPED, str(e)
            except Exception as e:  # noqa: BLE001 - recorded, then policy decides
                status, msg = FAILED, f"{type(e).__name__}: {e}"
                log.error("%s[%s] failed:\n%s", stage.name, label, traceback.format_exc())
            dt = time.perf_counter() - t0
            extra = {"seconds": round(dt, 1), "run_id": report.run_id}
            if msg:
                extra["message"] = msg
            if isinstance(info, dict):
                extra["info"] = info
            for lvl in levels:
                ctx.store.mark(stage.name, status, level=lvl, scenario=p.scenario, **extra)
                report.results.append(UnitResult(stage.name, "-" if lvl is None else lvl.key, status, dt, msg))
            log.info("%s[%s] %s in %.1f s%s", stage.name, label, status, dt, f" — {msg}" if msg else "")
            if status == FAILED and not (stage.allow_failure or sel.keep_going):
                return False
        return True


# ---------------------------------------------------------------------------------------------
def format_plan(plans: list[StagePlan], scenario: str) -> str:
    """Human-readable plan table for ``plan`` / ``--dry-run``."""
    def labels(units):
        return ",".join("once" if u.level is None else u.level.key for u in units) or "-"

    lines = [
        f"Scenario: {scenario}   (columns list levels; 'once' = stage without levels)",
        f"{'stage':<24} {'run':<18} {'done':<18} {'blocked':<10} note",
    ]
    for p in plans:
        run = labels(p.to_run)
        done = labels([u for u in p.units if u.action == DONE])
        blk = labels(p.blocked)
        mark = "" if p.selected else "  (" + p.note + ")"
        note = p.note if p.selected else ""
        lines.append(f"{p.stage.name:<24} {run:<18} {done:<18} {blk:<10} {note}{mark}".rstrip())
        for u in p.blocked:
            lines.append(f"{'':<4}! {p.stage.name}[{u.label}] {u.reason}")
    return "\n".join(lines)
