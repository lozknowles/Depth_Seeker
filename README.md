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

## Repository Contents

- `Depth_Seeker.py` - main CLI entry point
- `requirements.txt` - Python runtime dependencies
- `AGENTS.md` - guidance for future coding agents
- `CHANGELOG.md` - project history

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
- `--yolo-model PATH_OR_NAME` overrides the default YOLO model.
- `--conf FLOAT` sets the detection confidence threshold.
- `--outdir PATH` sets the output directory.

Example:

```bash
python Depth_Seeker.py image.jpg --seg --blend --metric --pointcloud
```

## Output

By default, outputs are saved into:

```text
depth_seeker_outputs/
```

Example output names:

```text
image_depth_seeker.png
depth_seeker_video.mp4
image_pointcloud.ply
```

## Verification

Low-cost checks:

```bash
python -c "import ast, pathlib; ast.parse(pathlib.Path('Depth_Seeker.py').read_text())"
python Depth_Seeker.py --help
```

Full image/video tests load large ML models and may download weights, so run them when model access and runtime are available.

## License

MIT License
