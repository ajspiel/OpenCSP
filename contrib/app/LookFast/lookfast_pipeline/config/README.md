# config/ — settings layer

Converts settings files and CLI overrides into one immutable, typed object. **Pure standard
library**: it can be imported and tested without numpy, OpenCV or OpenCSP.

| File | Responsibility |
|---|---|
| `ini_loader.py` | `read_ini()` reads legacy flat or sectioned INIs into a `LoadedIni` (flat `values`, `stage_toggles`, `stage_tunables`). `parse_value()` holds the INI value rules. `write_ini` / `write_ini_sections` write files that read back identically. |
| `levels.py` | `Level` value object: one canonical representation of an intensity fraction (`key`, `fraction`, `module_key`). `parse_levels()` accepts every spelling the original driver did. |
| `schema.py` | `LookFastConfig`: typed accessors (`location()`, `camera_time_shift`, `ideal_spot_cross_time`, `cam_levels`, `analysis_levels`, `toggle()`, `tunable()` …), `with_overrides()`, `check_required()`, `validate_static()`, `to_sections()`. Also the pure helpers `dms_to_decimal()` and `hms_to_timedelta()`. |

## Usage

```python
from contrib.app.LookFast.lookfast_pipeline.config import LookFastConfig

cfg = LookFastConfig.from_ini("my.ini").with_overrides(
    values={"camera_time_shift": "(0, 0, 5)"},     # strings parsed like INI text
    add_analysis_levels=["0.4"],                  # also added to cam levels
    stage_tunables={"coverage_maps": {"batch_size": 2000}},
)
cfg.analysis_levels            # [Level(50), Level(40)]
cfg.location("observer")       # (lat°, long°, elev_m), signed DMS conversion
cfg.toggle("camera_adjust", ("lookfast_camera_adjust",))   # True unless disabled
```

## Design notes

- **Lazy validation.** Accessors validate only what they read. The pipeline calls
  `check_required(union of selected stages' required_settings)` before running, so every missing
  key is reported at once, and only for stages that will actually run.
- **Immutable.** `with_overrides()` returns a new object, so a config can't change half-way
  through a run.
- **No stage knowledge.** Stages pass their own name and legacy keys to `toggle()` / `tunable()`.
  Adding a stage never requires editing this package.
- To add a new typed setting, add a property to `LookFastConfig`, a test in
  `test/test_schema.py`, and a row in `docs/CONFIG_REFERENCE.md`.
