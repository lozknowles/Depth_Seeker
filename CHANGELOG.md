# Changelog

All notable changes to Depth Seeker will be documented in this file.

## Unreleased

- Added `AGENTS.md` with repository guidance for future coding agents.
- Reworked `README.md` with the real GitHub repository URL, current setup steps, usage examples, verification commands, and artifact guidance.
- Hardened `.gitignore` so local virtual environments, generated outputs, images, videos, point clouds, PDFs, and model weights stay out of GitHub.
- Recreated the local `myenv` virtual environment with Python 3.12 and installed `requirements.txt`.
- Updated verification guidance to avoid writing bytecode into local `__pycache__` directories.
- Updated `Depth_Seeker.py` so heavyweight ML dependencies load lazily, allowing `--help` to work in minimal environments.
- Added clearer CLI validation for missing image/video inputs and invalid webcam indexes.
- Fixed webcam mode so it respects the numeric camera index provided by the user.
- Split the single script into `depth_seeker` package modules while keeping `Depth_Seeker.py` as the CLI wrapper.
- Added lightweight `unittest` coverage for pure processing and CLI validation logic.
- Scoped the documented test command to `tests/` so ignored local experiment files are not discovered.
- Added explicit `--device` selection for auto, CPU, CUDA, or a CUDA index.
- Added video/webcam controls for `--max-frames`, `--frame-stride`, and `--resize-width`.
- Improved run status output with selected device/model details and processed/skipped counts.
- Changed video output naming to use the input stem instead of overwriting `depth_seeker_video.mp4`.
- Added dependency upper bounds for more reproducible installs.
- Documented that point cloud exports are approximate without camera calibration.
- Added `pyproject.toml` package metadata and a `depth-seeker` console script.
- Added a GitHub Actions CI workflow for syntax checks, tests, and dependency consistency.
- Added an MIT `LICENSE` file.
- Added `--depth-model` for custom Depth Anything model names or local paths.
- Added `--pointcloud-step` and calibrated `--fx/--fy/--cx/--cy` point cloud intrinsics.
- Added `--no-display`, `--output-video-name`, and `--verbose`.
- Replaced runtime `print` calls with standard logging.
