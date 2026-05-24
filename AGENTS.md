# AGENTS.md

Guidance for coding agents working in this repository.

## Project Shape

- Main entry point: `Depth_Seeker.py`
- Package modules: `depth_seeker/`
- Tests: `tests/`
- User-facing docs: `README.md`
- Runtime dependencies: `requirements.txt`
- Package metadata: `pyproject.toml`
- CI workflow: `.github/workflows/ci.yml`
- License: `LICENSE`
- Change history: `CHANGELOG.md`
- Default output directory: `depth_seeker_outputs/`

Depth Seeker is a Python CLI that combines Ultralytics YOLO object detection or segmentation with Hugging Face Depth Anything V2 depth estimation. The script supports image folders, videos, webcam input, heatmap blending, object tracking, metric depth models, and optional PLY point cloud export.

## Local Files And Large Artifacts

This workspace may contain generated images, model weights, PDFs, sample media, and a local virtual environment. Treat these as local artifacts unless the user explicitly asks to modify or organize them.

- Do not edit files under `myenv/`.
- Do not stage or commit sample images, generated result images, videos, point clouds, model weights, PDFs, or downloaded model repositories.
- Do not include `myenv/`, generated outputs, downloaded model weights, or sample media in broad searches unless directly relevant.
- Prefer targeted commands such as `rg --glob '!myenv/**' --glob '!Depth-Anything/**' ...`.
- Avoid deleting or moving large local artifacts without explicit user approval.

## Setup

Use a virtual environment and install the declared dependencies:

```bash
python -m venv myenv
myenv\Scripts\activate
python -m pip install -r requirements.txt
```

The local `myenv` should be treated as disposable and reproducible from `requirements.txt`. The first real processing run can download YOLO and Depth Anything model assets from external services.

## Run Commands

Single image:

```bash
python Depth_Seeker.py image.jpg
```

Folder:

```bash
python Depth_Seeker.py ./images
```

Video:

```bash
python Depth_Seeker.py video.mp4 --mode video
```

Webcam:

```bash
python Depth_Seeker.py 0 --mode webcam
```

Common flags:

- `--seg` uses a YOLO segmentation model.
- `--track` enables persistent object IDs for video/webcam processing.
- `--blend` overlays the depth heatmap on the original frame.
- `--metric` uses the metric Depth Anything V2 model.
- `--pointcloud` exports a `.ply` file for image inputs.
- `--pointcloud-step N` and `--fx/--fy/--cx/--cy` control point cloud sampling and calibration.
- `--device auto|cpu|cuda|N` selects the depth-estimation device.
- `--depth-model MODEL` overrides the default Depth Anything model.
- `--max-frames N`, `--frame-stride N`, and `--resize-width N` keep video runs manageable.
- `--no-display` and `--output-video-name NAME.mp4` support headless webcam/video output.
- `--yolo-model PATH_OR_NAME` overrides the default YOLO model.

## Verification

For low-cost checks after code edits:

```bash
python -c "import ast, pathlib; ast.parse(pathlib.Path('Depth_Seeker.py').read_text())"
python Depth_Seeker.py --help
python -m unittest discover -s tests
python -m pip check
```

End-to-end image/video runs are expensive because they load large ML models and may download weights. Run them only when needed, and tell the user if network, GPU, or runtime constraints prevent a full smoke test.

## Coding Notes

- Keep the script usable as a plain CLI.
- Keep `Depth_Seeker.py` as a thin compatibility wrapper around `depth_seeker.cli`.
- Keep imports that require heavyweight ML packages lazy enough that `--help` can run in a minimal Python environment.
- Use `logging` rather than `print` for new runtime output.
- Preserve Windows path compatibility.
- Keep image arrays in OpenCV BGR format unless converting explicitly for PIL or model input.
- Be careful when resizing depth maps and masks; mismatched image dimensions can silently produce wrong object depth labels.
- Use explicit error messages for invalid inputs or unavailable video/webcam sources.
- If adding tests, keep model-loading paths injectable or mockable so checks do not require downloading large models.
- Point cloud export defaults to approximate synthetic intrinsics, but supports calibrated `fx/fy/cx/cy` values.

## Git Hygiene

Before staging, inspect the exact file list and stage only intentional source/docs changes. This repo should normally commit only code, docs, and dependency metadata.
