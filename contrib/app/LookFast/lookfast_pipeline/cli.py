"""
Command-line interface::

    python -m contrib.app.LookFast.lookfast_pipeline <command> [options]

Commands
--------
``run``     run pending work (``--dry-run`` = plan only)
``plan``    show what ``run`` would do, and why
``status``  progress table: stages x levels (+ scenarios, recent runs)
``reset``   forget progress for a stage / level / scenario (files are not deleted)
``stages``  list stages, their dependencies, toggles and required settings
``batch``   ``run`` several settings files in series

Run ``... <command> --help`` for all options. Usage cookbook: ``docs/USAGE.md``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config.ini_loader import SettingsFileError, write_ini_sections
from .config.levels import LevelError, parse_levels
from .config.schema import ConfigError, LookFastConfig
from .core import logging_setup
from .core.checkpoint import COMPLETE, FAILED, SKIPPED, CheckpointError
from .core.context import RunContext
from .core.layout import DEFAULT_SCENARIO
from .core.pipeline import Pipeline, PipelineError, Selection, format_plan
from .core.registry import RegistryError
from .core.scenario import ScenarioConflict
from .core.stage import LevelSource
from .stages import default_registry

PROG = "python -m contrib.app.LookFast.lookfast_pipeline"
USER_ERRORS = (
    ConfigError,
    SettingsFileError,
    LevelError,
    CheckpointError,
    RegistryError,
    ScenarioConflict,
    PipelineError,
    ValueError,
)


# =============================================================================================
# argument parsing
# =============================================================================================
def _split_list(values) -> list[str]:
    """Accept ``--x a b``, ``--x a,b`` and repeated ``--x a --x b``."""
    out = []
    for v in values or []:
        if isinstance(v, (list, tuple)):
            out += _split_list(v)
        else:
            out += [p.strip() for p in str(v).split(",") if p.strip()]
    return out


def _key_value(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    k, v = text.split("=", 1)
    return k.strip().lower(), v.strip()


def _add_settings_arg(p):
    p.add_argument(
        "-s",
        "--settings",
        dest="settings",
        help="LookFast settings .ini (legacy flat or sectioned). Opens a file dialog if omitted in a terminal.",
    )
    p.add_argument("--verbose", "-v", action="store_true", help="Debug-level console output.")
    p.add_argument("--no-interactive", action="store_true", help="Never open file dialogs; fail instead.")


def _add_override_args(p):
    g = p.add_argument_group("settings overrides (applied on top of the .ini for this run only)")
    g.add_argument("--set", dest="set_values", action="append", type=_key_value, default=[], metavar="KEY=VALUE",
                   help="Override any setting, parsed like INI text. Repeatable. e.g. --set camera_time_shift='(0,0,5)'")
    g.add_argument("--stage-set", dest="stage_set", action="append", type=_key_value, default=[], metavar="STAGE.KEY=VALUE",
                   help="Override a stage tunable, e.g. --stage-set coverage_maps.batch_size=2000")
    g.add_argument("--enable", action="append", default=[], metavar="STAGE", help="Enable stage(s) (overrides INI toggle).")
    g.add_argument("--disable", action="append", default=[], metavar="STAGE", help="Disable stage(s).")
    g.add_argument("--primary-folder", help="Override primary_folder.")
    g.add_argument("--og-video-path", help="Override og_video_path.")
    g.add_argument("--cam-fractions", nargs="+", metavar="F", help="Replace cam_intensity_fractions.")
    g.add_argument("--analysis-fractions", nargs="+", metavar="F", help="Replace analysis_fractions.")
    g.add_argument("--add-cam-fractions", nargs="+", metavar="F", help="Add camera-intensity levels for this run.")
    g.add_argument("--add-analysis-fractions", nargs="+", metavar="F",
                   help="Add analysis levels for this run (also added to the camera levels). e.g. 0.4 or 40")
    g.add_argument("--plot-settings", help="Override opencsp_plotting_settings (combine with --scenario).")
    g.add_argument("--mirror-config", help="Override opencsp_mirror_configuration.")


def _add_selection_args(p):
    g = p.add_argument_group("stage / level selection")
    g.add_argument("--only", action="append", default=[], metavar="STAGE",
                   help="Run only these stages (comma list or repeat). Overrides INI toggles.")
    g.add_argument("--from", dest="start", metavar="STAGE", help="Start at this stage.")
    g.add_argument("--to", dest="stop", metavar="STAGE", help="Stop after this stage.")
    g.add_argument("--skip", action="append", default=[], metavar="STAGE", help="Skip these stages.")
    g.add_argument("--levels", nargs="+", metavar="F", help="Restrict level stages to these levels.")
    g.add_argument("--force", action="store_true", help="Redo selected units even if complete.")
    g.add_argument("--with-deps", action="store_true", help="Also run pending upstream stages of the selection.")
    g.add_argument("--keep-going", action="store_true", help="Skip blocked/failed units instead of stopping.")
    g.add_argument("--scenario", default=DEFAULT_SCENARIO,
                   help="Scenario name for scenario-aware stages (opencsp_plots). Results go to a subfolder.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="Run pending work.")
    _add_settings_arg(p)
    _add_override_args(p)
    _add_selection_args(p)
    p.add_argument("--dry-run", action="store_true", help="Show the plan and exit.")

    p = sub.add_parser("plan", help="Show what `run` would do.")
    _add_settings_arg(p)
    _add_override_args(p)
    _add_selection_args(p)

    p = sub.add_parser("status", help="Show progress.")
    _add_settings_arg(p)
    p.add_argument("--primary-folder", help="Override primary_folder.")
    p.add_argument("--runs", type=int, default=5, help="Number of recent runs to list.")

    p = sub.add_parser("reset", help="Forget progress (output files are kept).")
    _add_settings_arg(p)
    p.add_argument("--primary-folder", help="Override primary_folder.")
    p.add_argument("--stage", required=True)
    p.add_argument("--level", help="Only this level.")
    p.add_argument("--scenario", help="Only this scenario (scenario-aware stages).")
    p.add_argument("--yes", action="store_true", help="Do not ask for confirmation.")

    sub.add_parser("stages", help="List stages.")

    p = sub.add_parser("batch", help="Run several settings files in series.")
    p.add_argument("settings_files", nargs="*", help="Settings files. Opens a multi-file dialog if omitted.")
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--no-interactive", action="store_true")
    _add_override_args(p)
    _add_selection_args(p)
    return parser


# =============================================================================================
# building config / context
# =============================================================================================
def _interactive(args) -> bool:
    return not getattr(args, "no_interactive", False) and sys.stdin.isatty()


def _resolve_settings_path(args) -> Path:
    if args.settings:
        return Path(args.settings)
    if not _interactive(args):
        raise ConfigError("--settings/-s is required when running non-interactively.")
    import contrib.app.LookFast.lookback_tools as lbt

    chosen = lbt.select_file(window_title="Select a LookFast settings .ini", file_types="*.ini")
    if not chosen:
        raise ConfigError("A settings file must be specified.")
    return Path(chosen)


def _levels_arg(values):
    return [l.fraction for l in parse_levels(_split_list(values))] if values else None


def build_config(args, settings_path: Path) -> LookFastConfig:
    """INI + CLI overrides -> LookFastConfig."""
    cfg = LookFastConfig.from_ini(settings_path)
    values = dict(getattr(args, "set_values", []) or [])
    for attr, key in (("primary_folder", "primary_folder"), ("og_video_path", "og_video_path"),
                      ("plot_settings", "opencsp_plotting_settings"), ("mirror_config", "opencsp_mirror_configuration")):
        if getattr(args, attr, None):
            values[key] = getattr(args, attr)
    if getattr(args, "cam_fractions", None):
        values["cam_intensity_fractions"] = _levels_arg(args.cam_fractions)
    if getattr(args, "analysis_fractions", None):
        values["analysis_fractions"] = _levels_arg(args.analysis_fractions)
    toggles = {}
    for name in _split_list(getattr(args, "enable", [])):
        toggles[name] = True
    for name in _split_list(getattr(args, "disable", [])):
        toggles[name] = False
    tunables: dict = {}
    for dotted, v in getattr(args, "stage_set", []) or []:
        stage, _, key = dotted.partition(".")
        if not key:
            raise ConfigError(f"--stage-set expects STAGE.KEY=VALUE, got {dotted!r}")
        tunables.setdefault(stage, {})[key] = v
    return cfg.with_overrides(
        values=values,
        stage_toggles=toggles,
        stage_tunables=tunables,
        add_cam_levels=_split_list(getattr(args, "add_cam_fractions", None)),
        add_analysis_levels=_split_list(getattr(args, "add_analysis_fractions", None)),
    )


def _canonical_toggles(cfg: LookFastConfig, registry) -> LookFastConfig:
    """Map --enable/--disable names (possibly legacy) to canonical stage names."""
    fixed = {}
    for k, v in cfg.stage_toggles.items():
        try:
            fixed[registry.resolve(k)] = v
        except RegistryError:
            fixed[k] = v
    return cfg.with_overrides(stage_toggles=fixed)


def _prompt_missing_paths(args, cfg: LookFastConfig, keys) -> LookFastConfig:
    """Open file dialogs for unset path settings (only in an interactive terminal)."""
    missing = [k for k in keys if not cfg.has(k)]
    if not missing or not _interactive(args):
        return cfg
    import contrib.app.LookFast.lookback_tools as lbt

    dialogs = {
        "primary_folder": lambda: lbt.select_dir(window_title="Select Primary Output Directory"),
        "og_video_path": lambda: lbt.select_file(window_title="Select Original Video to Copy and Process", file_types="*.mov *.mp4"),
        "file_camera": lambda: lbt.select_file(window_title="Select OpenCSP camera calibration file", file_types="*.h5"),
    }
    chosen = {k: dialogs[k]() for k in missing if k in dialogs}
    return cfg.with_overrides(values={k: v for k, v in chosen.items() if v})


def _selection(args, registry) -> Selection:
    levels = tuple(parse_levels(_split_list(args.levels))) if getattr(args, "levels", None) else ()
    return Selection(
        only=tuple(_split_list(args.only)),
        start=args.start,
        stop=args.stop,
        skip=tuple(_split_list(args.skip)),
        levels=levels,
        force=args.force,
        with_deps=args.with_deps,
        keep_going=args.keep_going,
    )


def _make_context(args, settings_path, scenario=DEFAULT_SCENARIO, force=False):
    registry = default_registry()
    cfg = _canonical_toggles(build_config(args, settings_path), registry)
    cfg = _prompt_missing_paths(args, cfg, ["primary_folder", "og_video_path"])
    problems = cfg.validate_static()
    if problems:
        raise ConfigError("Invalid settings:\n  " + "\n  ".join(problems))
    logger = logging_setup.configure_console(getattr(args, "verbose", False))
    for w in cfg.warnings:
        logger.warning(w)
    ctx = RunContext.create(cfg, scenario=scenario, logger=logger, force=force)
    if ctx.store.migration_report:
        r = ctx.store.migration_report
        logger.info("Migrated legacy checkpoint %s (backup: %s). Imported: %s", r["source"], r.get("backup"), r["imported"])
        for note in r["not_imported"]:
            logger.warning("Legacy checkpoint: %s", note)
    return registry, ctx


# =============================================================================================
# commands
# =============================================================================================
def cmd_run(args, settings_path=None, dry_run=None) -> int:
    settings_path = settings_path or _resolve_settings_path(args)
    registry, ctx = _make_context(args, settings_path, scenario=args.scenario, force=args.force)
    pipeline, sel = Pipeline(registry), _selection(args, registry)
    plans = pipeline.plan(ctx, sel)
    dry = args.dry_run if dry_run is None else dry_run
    print(format_plan(plans, ctx.scenario))
    if dry:
        return 0
    needed = sorted({k for p in plans if p.to_run for k in p.stage.required_settings})
    cfg = _prompt_missing_paths(args, ctx.config, [k for k in needed if k == "file_camera"])
    ctx.config = cfg
    needs_video = "og_video_path" in needed

    handler = {}

    def on_start(run_id):
        # Called by the pipeline only after dependency/settings validation passed.
        ctx.prepare_workspace(copy_video=needs_video)
        handler["h"] = logging_setup.attach_run_file(ctx.layout.logs_folder, run_id)
        snap = ctx.layout.runs_folder / f"{run_id}_effective_settings.ini"
        write_ini_sections(ctx.config.to_sections(), snap,
                           header=f"Effective settings for run {run_id}\nsource: {settings_path}\nargv: {' '.join(sys.argv)}")
        ctx.logger.info("Run %s — settings snapshot: %s", run_id, snap)

    try:
        report = pipeline.run(ctx, sel, argv=sys.argv, on_start=on_start)
    finally:
        if "h" in handler:
            logging_setup.detach(handler["h"])
    ctx.logger.info("Finished. %s", report.counts() or "nothing to do")
    return 0 if not report.counts().get(FAILED) else 3


def cmd_plan(args) -> int:
    return cmd_run(args, dry_run=True)


_SYMBOL = {COMPLETE: "ok", FAILED: "FAIL", SKIPPED: "skip"}


def cmd_status(args) -> int:
    settings_path = _resolve_settings_path(args)
    registry, ctx = _make_context(args, settings_path)
    store = ctx.store
    try:
        configured = {"cam": [l.key for l in ctx.config.cam_levels], "analysis": [l.key for l in ctx.config.analysis_levels]}
    except ConfigError:
        configured = {"cam": [], "analysis": []}
    print(f"Primary folder: {ctx.layout.primary_folder}")
    print(f"Checkpoint:     {ctx.layout.checkpoint_file}")
    print(f"Levels in settings: cam={configured['cam']} analysis={configured['analysis']}\n")
    print(f"{'stage':<24} {'on':<4} levels  (ok=complete FAIL=failed skip=skipped .=pending)")
    for st in registry:
        on = "yes" if st.is_enabled(ctx) else "no"
        if st.level_source is LevelSource.NONE:
            rec = store.record(st.name)
            print(f"{st.name:<24} {on:<4} {_SYMBOL.get(rec.get('status'), '.') if rec else '.'}")
            continue
        wanted = configured["cam" if st.level_source is LevelSource.CAM else "analysis"]
        scen_list = store.scenarios(st.name) if st.scenario_aware else [None]
        if st.scenario_aware and DEFAULT_SCENARIO not in scen_list:
            scen_list = [DEFAULT_SCENARIO] + scen_list
        for scen in scen_list:
            node = store._container(st.name, scen, create=False) or {}
            keys = sorted(set(wanted) | set(node.get("levels", {})))
            cells = []
            for k in keys:
                rec = node.get("levels", {}).get(k)
                cells.append(f"{k}:{_SYMBOL.get(rec.get('status'), '.') if rec else '.'}")
            label = st.name if scen is None else f"{st.name} [{scen}]"
            print(f"{label:<24} {on:<4} {'  '.join(cells) or '-'}")
    runs = store.data.get("runs", [])[-args.runs:]
    if runs:
        print("\nRecent runs:")
        for r in runs:
            print(f"  {r.get('run_id')}  {r.get('status'):<11} scenario={r.get('scenario')}  {r.get('counts', '')}")
    if store.data.get("legacy_migration"):
        print(f"\nMigrated from legacy checkpoint: {store.data['legacy_migration'].get('source')}")
    return 0


def cmd_reset(args) -> int:
    settings_path = _resolve_settings_path(args)
    registry, ctx = _make_context(args, settings_path)
    stage = registry.resolve(args.stage)
    what = f"{stage}" + (f" level {args.level}" if args.level else "") + (f" scenario {args.scenario}" if args.scenario else "")
    if not args.yes:
        if not sys.stdin.isatty():
            raise ConfigError("Refusing to reset without --yes in a non-interactive session.")
        if input(f"Forget progress for {what}? Output files are kept. [y/N] ").strip().lower() != "y":
            print("Cancelled.")
            return 1
    removed = ctx.store.reset(stage, level=args.level, scenario=args.scenario)
    print(("Reset " if removed else "Nothing recorded for ") + what)
    if removed:
        print("Note: wrapped modules keep their own checkpoints in 0_checkpoints/ "
              "(e.g. *_checkpoint_mp_<level>.json); delete those too to force a full recompute.")
    return 0


def cmd_stages(args) -> int:
    for st in default_registry():
        print(f"{st.name}  —  {st.title}")
        print(f"    {st.description}")
        print(f"    levels: {st.level_source.value}   requires: {', '.join(st.requires) or '-'}"
              f"   default: {'on' if st.enabled_by_default else 'off'}")
        if st.legacy_toggle_keys:
            print(f"    legacy INI toggles: {', '.join(st.legacy_toggle_keys)}")
        if st.required_settings:
            print(f"    required settings: {', '.join(st.required_settings)}")
        flags = [f for f, on in (("scenario-aware", st.scenario_aware), ("failure does not stop run", st.allow_failure)) if on]
        if flags:
            print(f"    {'; '.join(flags)}")
    return 0


def cmd_batch(args) -> int:
    files = [Path(f) for f in args.settings_files]
    if not files:
        if not _interactive(args):
            raise ConfigError("Give settings files, or run in a terminal to pick them in a dialog.")
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        files = [Path(f) for f in filedialog.askopenfilenames(title="Select LookFast .ini files", filetypes=[("INI", "*.ini")])]
        root.destroy()
    results = {}
    for f in files:
        print(f"\n##### {f}")
        args.settings, args.dry_run = str(f), False
        try:
            results[f] = "ok" if cmd_run(args, settings_path=f) == 0 else "failures"
        except USER_ERRORS as e:
            print(f"ERROR: {e}", file=sys.stderr)
            results[f] = f"error: {type(e).__name__}"
    print("\nBatch summary:")
    for f, r in results.items():
        print(f"  {r:<12} {f}")
    return 0 if all(r == "ok" for r in results.values()) else 3


COMMANDS = {"run": cmd_run, "plan": cmd_plan, "status": cmd_status, "reset": cmd_reset, "stages": cmd_stages, "batch": cmd_batch}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except USER_ERRORS as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted — progress up to the last completed unit is saved.", file=sys.stderr)
        return 130
