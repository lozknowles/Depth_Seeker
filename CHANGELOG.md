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
