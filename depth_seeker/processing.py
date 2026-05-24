"""Frame, image, and video processing."""

from dataclasses import dataclass
import logging
from pathlib import Path

from . import dependencies as deps
from .export import export_pointcloud
from .models import describe_device, load_depth_pipeline, load_yolo

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LOGGER = logging.getLogger(__name__)


@dataclass
class ImageRunStats:
    discovered: int = 0
    processed: int = 0
    skipped: int = 0


@dataclass
class VideoRunStats:
    read: int = 0
    processed: int = 0
    skipped: int = 0
    output_path: Path | None = None


def find_image_files(input_path):
    input_path = Path(input_path)

    if input_path.is_file():
        return [input_path]

    return sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def make_video_output_path(input_value, outdir, mode, output_video_name=None):
    outdir = Path(outdir)
    if output_video_name:
        return outdir / output_video_name

    if mode == "webcam":
        return outdir / f"webcam_{input_value}_depth_seeker.mp4"

    stem = Path(input_value).stem or "video"
    return outdir / f"{stem}_depth_seeker.mp4"


def resize_frame(frame, resize_width):
    if not resize_width:
        return frame

    height, width = frame.shape[:2]
    if width <= resize_width:
        return frame

    scale = resize_width / width
    target_size = (resize_width, max(1, int(height * scale)))
    return deps.cv2.resize(frame, target_size)


def colorize_depth(depth):
    deps.ensure_runtime_dependencies()
    depth = deps.np.array(depth)

    depth_norm = deps.cv2.normalize(depth, None, 0, 255, deps.cv2.NORM_MINMAX)
    depth_norm = depth_norm.astype(deps.np.uint8)

    return deps.cv2.applyColorMap(depth_norm, deps.cv2.COLORMAP_INFERNO), depth


def estimate_object_distance(depth_raw, box=None, mask=None):
    if mask is not None:
        values = depth_raw[mask > 0]
    elif box is not None:
        x1, y1, x2, y2 = box
        values = depth_raw[y1:y2, x1:x2].flatten()
    else:
        return None

    values = values[deps.np.isfinite(values)]

    if len(values) == 0:
        return None

    return float(deps.np.median(values))


def draw_results(frame, depth_color, depth_raw, results, yolo, conf_thresh, use_seg):
    detected = []

    if results.boxes is None:
        return detected

    masks = None
    if use_seg and results.masks is not None:
        masks = results.masks.data.cpu().numpy()

    for i, box in enumerate(results.boxes):
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue

        cls_id = int(box.cls[0])
        label = yolo.names[cls_id]

        track_id = None
        if box.id is not None:
            track_id = int(box.id[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

        mask = None
        if masks is not None and i < len(masks):
            mask = deps.cv2.resize(masks[i], (frame.shape[1], frame.shape[0]))
            mask = (mask > 0.5).astype(deps.np.uint8)

        distance = estimate_object_distance(depth_raw, box=(x1, y1, x2, y2), mask=mask)

        name = f"{label}"
        if track_id is not None:
            name += f" #{track_id}"

        if distance is not None:
            name += f" | depth {distance:.2f}"

        detected.append(name)

        deps.cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if mask is not None:
            overlay = frame.copy()
            overlay[mask > 0] = (0, 255, 0)
            frame[:] = deps.cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)

        deps.cv2.putText(
            frame,
            f"{name} {conf:.2f}",
            (x1, max(y1 - 8, 22)),
            deps.cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    for idx, obj in enumerate(detected[:14]):
        deps.cv2.putText(
            depth_color,
            obj,
            (18, 36 + idx * 28),
            deps.cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    return detected


def add_title(image, title):
    height = 48
    canvas = deps.np.ones((image.shape[0] + height, image.shape[1], 3), dtype=deps.np.uint8) * 255
    canvas[height:] = image

    deps.cv2.putText(
        canvas,
        title,
        (18, 32),
        deps.cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
    )

    return canvas


def make_side_by_side(left, right):
    left = add_title(left, "YOLO Detection")
    right = add_title(right, "Depth Seeker Heatmap")

    gap = deps.np.ones((left.shape[0], 28, 3), dtype=deps.np.uint8) * 255
    return deps.cv2.hconcat([left, gap, right])


def process_frame(frame, depth_pipe, yolo, args):
    deps.ensure_runtime_dependencies()
    frame = resize_frame(frame, args.resize_width)
    pil = deps.Image.fromarray(deps.cv2.cvtColor(frame, deps.cv2.COLOR_BGR2RGB))

    depth_result = depth_pipe(pil)
    depth_color, depth_raw = colorize_depth(depth_result["depth"])

    depth_color = deps.cv2.resize(depth_color, (frame.shape[1], frame.shape[0]))
    depth_raw = deps.cv2.resize(depth_raw, (frame.shape[1], frame.shape[0]))

    if args.track:
        results = yolo.track(frame, persist=True, verbose=False)[0]
    else:
        results = yolo(frame, verbose=False)[0]

    detected_frame = frame.copy()

    draw_results(
        detected_frame,
        depth_color,
        depth_raw,
        results,
        yolo,
        args.conf,
        args.seg,
    )

    if args.blend:
        blended = deps.cv2.addWeighted(frame, 0.55, depth_color, 0.45, 0)
        return make_side_by_side(detected_frame, blended), depth_raw

    return make_side_by_side(detected_frame, depth_color), depth_raw


def load_models(args):
    depth_pipe, depth_model, pipeline_device = load_depth_pipeline(args.metric, args.device, args.depth_model)
    yolo, yolo_model = load_yolo(args.seg, args.yolo_model)
    LOGGER.info("Device: %s", describe_device(pipeline_device))
    LOGGER.info("Depth model: %s", depth_model)
    LOGGER.info("YOLO model: %s", yolo_model)
    return depth_pipe, yolo


def process_images(args):
    deps.ensure_runtime_dependencies()
    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    files = find_image_files(input_path)
    stats = ImageRunStats(discovered=len(files))

    if not files:
        raise RuntimeError(f"No supported images found in: {input_path}")

    depth_pipe, yolo = load_models(args)

    for file in deps.tqdm(files):
        frame = deps.cv2.imread(str(file))
        if frame is None:
            stats.skipped += 1
            LOGGER.warning("Skipped unreadable image: %s", file)
            continue

        output, depth_raw = process_frame(frame, depth_pipe, yolo, args)

        output_path = outdir / f"{file.stem}_depth_seeker.png"
        deps.cv2.imwrite(str(output_path), output)

        if args.pointcloud:
            ply_path = outdir / f"{file.stem}_pointcloud.ply"
            export_pointcloud(
                depth_raw,
                resize_frame(frame, args.resize_width),
                ply_path,
                sample_step=args.pointcloud_step,
                fx=args.fx,
                fy=args.fy,
                cx=args.cx,
                cy=args.cy,
            )
            LOGGER.info("Saved point cloud: %s", ply_path)

        stats.processed += 1
        LOGGER.info("Saved image: %s", output_path)

    if stats.processed == 0:
        raise RuntimeError(f"No images were processed. Skipped {stats.skipped} unreadable image(s).")

    LOGGER.info(
        "Image run complete: %s processed, %s skipped, %s discovered.",
        stats.processed,
        stats.skipped,
        stats.discovered,
    )
    return stats


def process_video(args):
    deps.ensure_runtime_dependencies()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    depth_pipe, yolo = load_models(args)

    source = int(args.input) if args.mode == "webcam" else args.input
    cap = deps.cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError("Could not open video/webcam source.")

    fps = cap.get(deps.cv2.CAP_PROP_FPS) or 30
    writer = None
    output_path = make_video_output_path(args.input, outdir, args.mode, args.output_video_name)
    stats = VideoRunStats(output_path=output_path)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            stats.read += 1

            if args.frame_stride > 1 and (stats.read - 1) % args.frame_stride != 0:
                stats.skipped += 1
                continue

            output, _ = process_frame(frame, depth_pipe, yolo, args)
            stats.processed += 1

            if args.mode == "webcam" and not args.no_display:
                deps.cv2.imshow("Depth Seeker", output)
                if deps.cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.mode == "video" or args.no_display:
                if writer is None:
                    h, w = output.shape[:2]
                    writer = deps.cv2.VideoWriter(
                        str(output_path),
                        deps.cv2.VideoWriter_fourcc(*"mp4v"),
                        fps / args.frame_stride,
                        (w, h),
                    )

                writer.write(output)

            if args.max_frames and stats.processed >= args.max_frames:
                break
    finally:
        cap.release()

        if writer:
            writer.release()

        deps.cv2.destroyAllWindows()

    if stats.processed == 0:
        raise RuntimeError(f"No video frames were processed from source: {args.input}")

    if args.mode == "video":
        LOGGER.info("Saved video: %s", output_path)
    elif args.no_display:
        LOGGER.info("Saved webcam capture: %s", output_path)

    LOGGER.info(
        "Video run complete: %s processed, %s skipped, %s read.",
        stats.processed,
        stats.skipped,
        stats.read,
    )
    return stats
