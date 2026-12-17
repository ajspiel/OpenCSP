# Test data

| File | What it is | Provenance |
|---|---|---|
| `legacy_lookback_main_checkpoint.json` | A checkpoint in the exact structure `lookfast_main_VCLI_argparse.py` writes after a full run with `cam_intensity_fractions = [0.5, 0.4]`, `analysis_fractions = [0.5]`. | Hand-written from the driver source: coverage/time-history levels are stored as **floats** (the driver `extend()`s raw fractions), later stages as **keys** (`"50"`), and `"coverage_maps"` appears twice in `Completed_Steps` (the driver appends on every rerun). `opencsp_backend_plots_levels` is present even though plotting always failed (KNOWN_BUGS #7). |

Replace / supplement with a checkpoint copied from a real production run when available, or
point `LOOKFAST_TEST_LEGACY_RUN` at a copy of a real primary folder (see `../README.md`).
