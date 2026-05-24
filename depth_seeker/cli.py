"""Command-line interface for Depth Seeker."""

import argparse
from pathlib import Path

from .processing import process_images, process_video


def build_parser():
    parser = argparse.ArgumentParser(description="Depth Seeker: depth + object detection")

    parser.add_argument("input", help="Image, folder, video path, or webcam index like 0")
    parser.add_argument("--mode", choices=["image", "video", "webcam"], default="image")
    parser.add_argument("--outdir", default="depth_seeker_outputs")

    parser.add_argument("--yolo-model", default=None)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA index such as 0")

    parser.add_argument("--seg", action="store_true", help="Use YOLO segmentation")
    parser.add_argument("--track", action="store_true", help="Enable tracking IDs")
    parser.add_argument("--blend", action="store_true", help="Blend heatmap over image")
    parser.add_argument("--metric", action="store_true", help="Use metric depth model")
    parser.add_argument("--pointcloud", action="store_true", help="Export approximate PLY point cloud for images")

    parser.add_argument("--max-frames", type=int, default=0, help="Maximum processed frames for video/webcam")
    parser.add_argument("--frame-stride", type=int, default=1, help="Process every Nth frame for video/webcam")
    parser.add_argument("--resize-width", type=int, default=0, help="Downscale inputs wider than this before inference")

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

    if args.mode == "image":
        process_images(args)
    else:
        process_video(args)
