# stages/ — processing-section wrappers

Each file wraps **one** section of the original driver. A stage makes the same call, with the same
arguments, as `lookfast_main_VCLI_argparse.py`. The only differences are the driver-level fixes
listed in `docs/KNOWN_BUGS.md`, and each module's docstring names the ones it contains.

Processing modules are imported **inside** `run_unit` / `run_batch`. Importing this package, or
running a plots-only job, therefore never loads OpenCV, skyfield or multiprocessing code that the
job does not need.

| File | Stage | Levels | Requires | Wrapped call | Driver fixes |
|---|---|---|---|---|---|
| `preprocessing.py` | `preprocessing` (off by default) | – | – | `lf_pre.interactive_region_detection` | #13, #17 |
| `frame_extraction.py` | `frame_extraction` | – | – | `interactive_video_select` | #12 (frame 0), #17 |
| `coverage_maps.py` | `coverage_maps` (batch) | cam | frame_extraction | `cvg_map.construct_binary_maps_parallel` | #4, #14 |
| `accelerated_video.py` | `accelerated_video` | – | – | `lbt.accelerate_video_ffmpeg_no_audio` | tunable factor |
| `time_history.py` | `time_history` (batch) | cam | frame_extraction | `time_hist.create_binary_pixel_array_parallel_with_multiprocessing` | #8 |
| `pixel_transitions.py` | `pixel_transitions` | analysis | coverage_maps, time_history | `transitions.analyze_pixel_brightness_parallel_npz` | #5, #13, #14, #18 |
| `pixel_transition_plots.py` | `pixel_transition_plots` | analysis | pixel_transitions | `transitions.create_timing_plots_json_parallel` | #13 |
| `celestial_vectors.py` | `celestial_vectors` | analysis | pixel_transitions | `astro_math.extract_pixel_timing_and_celestial_vectors_parallel` | #2, #13, #20 |
| `celestial_vector_plots.py` | `celestial_vector_plots` | analysis | celestial_vectors | `astro_math.plotting_pixel_transition_vectors_decoupled_mp` | #13 |
| `camera_adjust.py` | `camera_adjust` | analysis | coverage_maps, celestial_vectors | `rt_cam_adjust.main` | #5, #13 |
| `opencsp_plots.py` | `opencsp_plots` (scenario-aware, allow_failure) | analysis | camera_adjust | `standard_plotting.opencsp_standard_plotting` | #6, #7 |
| `pointing_estimate.py` | `pointing_estimate` | analysis | pixel_transitions | `pointing_math.pointing_estimate` | #2 |
| `_common.py` | helpers | | | `s()`, `need_file()`, `need_nonempty_dir()` | |

`__init__.py` defines `STAGE_CLASSES` (execution order) and `default_registry()`.

To add a stage, see `docs/ADDING_A_STAGE.md`.
