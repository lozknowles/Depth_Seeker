"""Command-line interface for Depth Seeker."""

import argparse
import logging
from pathlib import Path

from .processing import process_images, process_video


def build_parser():
    parser = argparse.ArgumentParser(description="Depth Seeker: depth + object detection")

    parser.add_argument("input", help="Image, folder, video path, or webcam index like 0")
    parser.add_argument("--mode", choices=["image", "video", "webcam"], default="image")
    parser.add_argument("--outdir", default="depth_seeker_outputs")

    parser.add_argument("--yolo-model", default=None)
    parser.add_argument("--depth-model", default=None, help="Override the default Depth Anything model name/path")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA index such as 0")
    parser.add_argument("--verbose", action="store_true", help="Show debug logging")

    parser.add_argument("--seg", action="store_true", help="Use YOLO segmentation")
    parser.add_argument("--track", action="store_true", help="Enable tracking IDs")
    parser.add_argument("--blend", action="store_true", help="Blend heatmap over image")
    parser.add_argument("--metric", action="store_true", help="Use metric depth model")
    parser.add_argument("--pointcloud", action="store_true", help="Export approximate PLY point cloud for images")
    parser.add_argument("--pointcloud-step", type=int, default=2, help="Sample every Nth pixel for point cloud export")
    parser.add_argument("--fx", type=float, default=None, help="Camera focal length in pixels for point cloud export")
    parser.add_argument("--fy", type=float, default=None, help="Camera focal length in pixels for point cloud export")
    parser.add_argument("--cx", type=float, default=None, help="Camera principal point X for point cloud export")
    parser.add_argument("--cy", type=float, default=None, help="Camera principal point Y for point cloud export")

    parser.add_argument("--max-frames", type=int, default=0, help="Maximum processed frames for video/webcam")
    parser.add_argument("--frame-stride", type=int, default=1, help="Process every Nth frame for video/webcam")
    parser.add_argument("--resize-width", type=int, default=0, help="Downscale inputs wider than this before inference")
    parser.add_argument("--no-display", action="store_true", help="Do not open a display window in webcam mode")
    parser.add_argument("--output-video-name", default=None, help="Output MP4 filename for video/webcam saves")

    return parser


def validate_args(parser, args):
    input_path = Path(args.input)

    if args.conf < 0 or args.conf > 1:
        parser.error("--conf must be between 0 and 1")

    if args.frame_stride < 1:
        parser.error("--frame-stride must be 1 or greater")

    if args.max_frames < 0:
        parser.error("--max-frames must be 0 or greater")

    if args.resize_width < 0:
        parser.error("--resize-width must be 0 or greater")

    if args.pointcloud_step < 1:
        parser.error("--pointcloud-step must be 1 or greater")

    if args.metric and args.depth_model:
        parser.error("--metric and --depth-model cannot be used together")

    intrinsics = [args.fx, args.fy, args.cx, args.cy]
    if any(value is not None for value in intrinsics) and not all(value is not None for value in intrinsics):
        parser.error("--fx, --fy, --cx, and --cy must be supplied together")

    if args.output_video_name and Path(args.output_video_name).name != args.output_video_name:
        parser.error("--output-video-name must be a filename, not a path")

    if args.mode == "webcam":
        try:
            int(args.input)
        except ValueError:
            parser.error("webcam mode expects a numeric camera index, for example: 0")
    elif args.mode == "image" and not input_path.exists():
        parser.error(f"image input does not exist: {input_path}")
    elif args.mode == "video" and not input_path.is_file():
        parser.error(f"video input does not exist or is not a file: {input_path}")


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.mode == "image":
        process_images(args)
    else:
        process_video(args)
