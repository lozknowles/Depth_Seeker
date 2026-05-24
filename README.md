# Depth Seeker

Depth Seeker is a Python CLI for combining object detection with monocular depth estimation. It uses Ultralytics YOLO11 for object detection or segmentation and Hugging Face Depth Anything V2 for depth maps, then saves side-by-side visualizations with object depth labels.

## Features

- YOLO11 bounding boxes and confidence labels
- Optional YOLO segmentation masks
- Depth Anything V2 relative depth estimation
- Optional metric depth model
- Object depth labels based on median depth inside boxes or masks
- Video and webcam processing
- Optional object tracking IDs for video/webcam input
- Optional depth heatmap blending
- Optional `.ply` point cloud export for image inputs
- Explicit `--device` selection
- Depth model override for local or Hugging Face model IDs
- Video controls for frame limits, frame stride, and input resizing
- Optional headless webcam capture with `--no-display`

## Repository Contents

- `Depth_Seeker.py` - main CLI entry point
- `depth_seeker/` - package modules for CLI, model loading, processing, and export
- `tests/` - lightweight tests for pure logic
- `.github/workflows/ci.yml` - GitHub Actions CI
- `pyproject.toml` - package metadata and console script
- `requirements.txt` - Python runtime dependencies
- `AGENTS.md` - guidance for future coding agents
- `CHANGELOG.md` - project history
- `LICENSE` - MIT License

Local images, generated outputs, downloaded model weights, and virtual environments are intentionally ignored and should not be committed.

## Installation

Clone the repository:

```bash
git clone https://github.com/lozknowles/Depth_Seeker.git
cd Depth_Seeker
```

Create and activate a virtual environment:

```bash
python -m venv myenv
myenv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Alternatively, install the package in editable mode:

```bash
python -m pip install -e .
depth-seeker --help
```

The first real processing run may download YOLO and Depth Anything model assets. A CUDA-enabled PyTorch install is recommended for NVIDIA GPUs, but CPU mode works more slowly.

## Usage

Show CLI options:

```bash
python Depth_Seeker.py --help
```

Process one image:

```bash
python Depth_Seeker.py image.jpg
```

Process a folder of images:

```bash
python Depth_Seeker.py ./images
```

Process a video:

```bash
python Depth_Seeker.py video.mp4 --mode video
```

Use a webcam:

```bash
python Depth_Seeker.py 0 --mode webcam
```

Press `q` to quit webcam mode.

## Options

- `--seg` uses YOLO segmentation masks.
- `--track` enables persistent object IDs for video/webcam input.
- `--blend` overlays the depth heatmap on the original frame.
- `--metric` uses the metric Depth Anything V2 model.
- `--pointcloud` exports a `.ply` point cloud for image inputs.
- `--pointcloud-step N` samples every Nth pixel for point cloud export.
- `--fx`, `--fy`, `--cx`, `--cy` provide calibrated camera intrinsics for point cloud export.
- `--device auto|cpu|cuda|N` selects the depth-estimation device.
- `--depth-model MODEL` overrides the default Depth Anything model.
- `--max-frames N` stops video/webcam processing after N processed frames.
- `--frame-stride N` processes every Nth frame for video/webcam input.
- `--resize-width N` downscales inputs wider than N pixels before inference.
- `--no-display` saves webcam output without opening a preview window.
- `--output-video-name NAME.mp4` sets the output MP4 filename.
- `--verbose` enables debug logging.
- `--yolo-model PATH_OR_NAME` overrides the default YOLO model.
- `--conf FLOAT` sets the detection confidence threshold.
- `--outdir PATH` sets the output directory.

Example:

```bash
python Depth_Seeker.py image.jpg --seg --blend --metric --pointcloud
```

CPU-friendly video sample:

```bash
python Depth_Seeker.py video.mp4 --mode video --device cpu --resize-width 640 --frame-stride 5 --max-frames 100
```

## Output

By default, outputs are saved into:

```text
depth_seeker_outputs/
```

Example output names:

```text
image_depth_seeker.png
video_depth_seeker.mp4
image_pointcloud.ply
```

Point cloud export is approximate unless you add real camera calibration parameters. The current exporter uses simple synthetic intrinsics based on image dimensions.

## Verification

Low-cost checks:

```bash
python -c "import ast, pathlib; ast.parse(pathlib.Path('Depth_Seeker.py').read_text())"
python Depth_Seeker.py --help
python -m unittest discover -s tests
```

Full image/video tests load large ML models and may download weights, so run them when model access and runtime are available.

## License

MIT License
