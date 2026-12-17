# Settings reference

A settings file can use the **legacy flat layout** (everything under `[DEFAULT]`, like all
existing LookFast INIs) or the **sectioned layout** (see
[`examples/settings_sectioned_example.ini`](../examples/settings_sectioned_example.ini)). In the
sectioned layout, keys in `[paths]`, `[analysis]`, `[site]`, `[pointing]` (or any other section
name) are merged into one namespace. `[stages]` and `[stage.<name>]` are special.

## Value syntax

| Write | Parsed as |
|---|---|
| `True` / `False` / `yes` / `no` / `on` / `off` | bool |
| `1`, `0`, `14800` | int (**not** bool; see KNOWN_BUGS #12) |
| `1.2` | float |
| `[0.5, 0.4]` or `0.5, 0.4` | list |
| `(34, 57, 44.56)` | tuple |
| `r"C:\path\file"`, `"C:/path/file"`, `"sun"`, `sun` | str |
| `None`, empty | unset |
| `value   # comment` | `value` (put a space before `#`) |

Windows paths are normalized to forward slashes. UNC paths become `//server/share/...`.

## Paths

| Key | Needed by | Notes |
|---|---|---|
| `primary_folder` | everything | Output root. A dialog opens if unset in an interactive terminal. |
| `og_video_path` | frame_extraction, accelerated_video, celestial_vectors, pointing_estimate | Copied once into `primary_folder`. Not needed for plots-only reruns. |
| `file_camera` | camera_adjust | OpenCSP camera `.h5`. A dialog opens if unset and needed. |
| `ephem_path` | celestial_vectors | Local `de430t.bsp`. If unset, the module downloads it. |
| `reference_image_path` | preprocessing (and a side output of frame_extraction) | Optional. |
| `reference_regions_json_path` | preprocessing | Optional. |
| `opencsp_plotting_settings` | opencsp_plots | Plot-control INI. CLI: `--plot-settings`. |
| `opencsp_mirror_configuration` | opencsp_plots | **New, optional.** Ideal/real mirror definition. If unset, plots are recorded as *skipped*. CLI: `--mirror-config`. |
| `video_path` | – | Accepted for compatibility; not used. |

## Analysis

| Key | Type | Default | Notes |
|---|---|---|---|
| `cam_intensity_fractions` | list of levels | – | Coverage-map and time-history thresholds. |
| `analysis_fractions` | list of levels | – | Must be a subset of `cam_intensity_fractions`. |
| `celestial_object` | str | – | `sun` or `moon`. |
| `timezone` | str | – | For example `America/Denver`. |
| `start_frame`, `end_frame` | int | unset → GUI | `0` is a valid start frame. |
| `reference_pixel` | (row, col) | unset → GUI | Pixel nearest the measured reference point. |
| `camera_time_shift` | (h, m, s) | (0, 0, 0) | **Really hours/minutes/seconds now** (KNOWN_BUGS #2). |
| `cam_to_optic_reference_distance` | float (m) | – | camera_adjust, pointing_estimate. |

## Site

| Key | Type | Notes |
|---|---|---|
| `observer_lat`, `observer_long` | (deg, min, sec) | Negative degrees = south / west. |
| `observer_elevation` | float (m) | |
| `target_lat`, `target_long`, `target_elevation` | same | |
| `dms_convention` | `signed` (default) \| `legacy` | `legacy` reproduces the original, incorrect conversion for runs started with the old driver (KNOWN_BUGS #20). |

## Pointing estimate

| Key | Type | Default |
|---|---|---|
| `ideal_time_spot_cross_camera` | (yyyy, mm, dd, hh, mm, ss) in `timezone` | required by pointing_estimate |
| `ideal_spot_center` | (x, y) m | (0, 0) |
| `ideal_spot_axis_ratio` | float | 1 |
| `ideal_spot_axis_orientation_angle` | float | 0 |
| `ideal_spot_traverse_direction` | float | 0 |
| `sun_diameter_pad_multi` | float | 1.2 |

## Stage toggles

Set toggles in a `[stages]` section, using canonical names, or with the legacy flat keys. **Unset
means enabled**, except for `preprocessing`, which defaults to off.

| Stage | Legacy flat keys also accepted |
|---|---|
| `preprocessing` | – |
| `frame_extraction` | `extracted_video_frames`, `extract_video_frames` |
| `coverage_maps` | `coverage_maps` |
| `accelerated_video` | `accelerated_video` |
| `time_history` | `time_history` |
| `pixel_transitions` | `pixel_transitions` |
| `pixel_transition_plots` | `pixel_transition_plots` |
| `celestial_vectors` | `celestial_vectors_data` |
| `celestial_vector_plots` | `celestial_vectors_plots` |
| `camera_adjust` | `lookfast_camera_adjust` |
| `opencsp_plots` | `opencsp_backend_plots`, `OpenCSP_backend_plotting` |
| `pointing_estimate` | `pointing_estimate` |

Lookup order: `[stages] <name>`, then `[stages] <legacy>`, then the flat `<name>`, then the flat
`<legacy>`, then the default. On the CLI, `--enable/--disable` override all of these, and naming a
stage in `--only` runs it regardless of its toggle.

## Stage tunables (`[stage.<name>]`)

The defaults are the values that were hard-coded in the original driver.

| Section | Key | Default |
|---|---|---|
| `[stage.coverage_maps]` | `batch_size` | 1000 |
| | `max_workers` | 4 |
| `[stage.time_history]` | `batch_size` | 500 |
| | `overlap` | 1 |
| | `num_workers` | 4 |
| `[stage.accelerated_video]` | `accel_factor` | 10 |
| `[stage.celestial_vectors]` | `batch_size` | 5000 |
| `[stage.celestial_vector_plots]` | `batch_size` | 1000 |
| `[stage.preprocessing]` | `canny_edges_gradient`, `canny_non_edges_gradient`, `edge_coarse_width`, `output_ppt_gen`, `debug` | 100, 50, 50, True, True |

CLI: `--stage-set coverage_maps.batch_size=2000`.
