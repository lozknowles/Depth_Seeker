# Depth_Seeker.py

import argparse
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

cv2 = None
np = None
Image = None
pipeline = None
torch = None
YOLO = None
tqdm = None


def ensure_runtime_dependencies():
    global cv2, Image, np, pipeline, torch, tqdm, YOLO

    if cv2 is not None:
        return

    import cv2 as cv2_module
    import numpy as np_module
    import torch as torch_module
    from PIL import Image as image_module
    from tqdm import tqdm as tqdm_module
    from transformers import pipeline as pipeline_module
    from ultralytics import YOLO as yolo_module

    cv2 = cv2_module
    Image = image_module
    np = np_module
    pipeline = pipeline_module
    torch = torch_module
    tqdm = tqdm_module
    YOLO = yolo_module


def get_device():
    ensure_runtime_dependencies()
    return 0 if torch.cuda.is_available() else -1


def load_depth_pipeline(metric=False):
    ensure_runtime_dependencies()
    model = (
        "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
        if metric
        else "depth-anything/Depth-Anything-V2-Large-hf"
    )

    return pipeline(
        task="depth-estimation",
        model=model,
        device=get_device(),
    )


def load_yolo(seg=False, model=None):
    ensure_runtime_dependencies()
    if model:
        return YOLO(model)

    return YOLO("yolo11n-seg.pt" if seg else "yolo11n.pt")


def colorize_depth(depth):
    ensure_runtime_dependencies()
    depth = np.array(depth)

    depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    depth_norm = depth_norm.astype(np.uint8)

    return cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO), depth


def estimate_object_distance(depth_raw, box=None, mask=None):
    if mask is not None:
        values = depth_raw[mask > 0]
    elif box is not None:
        x1, y1, x2, y2 = box
        values = depth_raw[y1:y2, x1:x2].flatten()
    else:
        return None

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return None

    return float(np.median(values))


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
            mask = cv2.resize(masks[i], (frame.shape[1], frame.shape[0]))
            mask = (mask > 0.5).astype(np.uint8)

        distance = estimate_object_distance(depth_raw, box=(x1, y1, x2, y2), mask=mask)

        name = f"{label}"
        if track_id is not None:
            name += f" #{track_id}"

        if distance is not None:
            name += f" | depth {distance:.2f}"

        detected.append(name)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if mask is not None:
            overlay = frame.copy()
            overlay[mask > 0] = (0, 255, 0)
            frame[:] = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)

        cv2.putText(
            frame,
            f"{name} {conf:.2f}",
            (x1, max(y1 - 8, 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    for idx, obj in enumerate(detected[:14]):
        cv2.putText(
            depth_color,
            obj,
            (18, 36 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    return detected


def add_title(image, title):
    h = 48
    canvas = np.ones((image.shape[0] + h, image.shape[1], 3), dtype=np.uint8) * 255
    canvas[h:] = image

    cv2.putText(
        canvas,
        title,
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
    )

    return canvas


def make_side_by_side(left, right):
    left = add_title(left, "YOLO Detection")
    right = add_title(right, "Depth Seeker Heatmap")

    gap = np.ones((left.shape[0], 28, 3), dtype=np.uint8) * 255
    return cv2.hconcat([left, gap, right])


def export_pointcloud(depth_raw, image_bgr, output_path):
    h, w = depth_raw.shape
    fx = fy = max(h, w)
    cx, cy = w / 2, h / 2

    points = []

    for y in range(0, h, 2):
        for x in range(0, w, 2):
            z = float(depth_raw[y, x])
            if not np.isfinite(z) or z <= 0:
                continue

            X = (x - cx) * z / fx
            Y = (y - cy) * z / fy
            b, g, r = image_bgr[y, x]

            points.append((X, Y, z, int(r), int(g), int(b)))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")

        for p in points:
            f.write("{} {} {} {} {} {}\n".format(*p))


def process_frame(frame, depth_pipe, yolo, args):
    ensure_runtime_dependencies()
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    depth_result = depth_pipe(pil)
    depth_color, depth_raw = colorize_depth(depth_result["depth"])

    depth_color = cv2.resize(depth_color, (frame.shape[1], frame.shape[0]))
    depth_raw = cv2.resize(depth_raw, (frame.shape[1], frame.shape[0]))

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
        blended = cv2.addWeighted(frame, 0.55, depth_color, 0.45, 0)
        return make_side_by_side(detected_frame, blended), depth_raw

    return make_side_by_side(detected_frame, depth_color), depth_raw


def process_images(args):
    ensure_runtime_dependencies()
    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    depth_pipe = load_depth_pipeline(args.metric)
    yolo = load_yolo(args.seg, args.yolo_model)

    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    if not files:
        raise RuntimeError(f"No supported images found in: {input_path}")

    for file in tqdm(files):
        frame = cv2.imread(str(file))
        if frame is None:
            continue

        output, depth_raw = process_frame(frame, depth_pipe, yolo, args)

        output_path = outdir / f"{file.stem}_depth_seeker.png"
        cv2.imwrite(str(output_path), output)

        if args.pointcloud:
            ply_path = outdir / f"{file.stem}_pointcloud.ply"
            export_pointcloud(depth_raw, frame, ply_path)

        print(f"Saved: {output_path}")


def process_video(args):
    ensure_runtime_dependencies()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    depth_pipe = load_depth_pipeline(args.metric)
    yolo = load_yolo(args.seg, args.yolo_model)

    source = int(args.input) if args.mode == "webcam" else args.input
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError("Could not open video/webcam source.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        output, _ = process_frame(frame, depth_pipe, yolo, args)

        if args.mode == "webcam":
            cv2.imshow("Depth Seeker", output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            if writer is None:
                h, w = output.shape[:2]
                output_path = outdir / "depth_seeker_video.mp4"
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (w, h),
                )

            writer.write(output)

    cap.release()

    if writer:
        writer.release()

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Depth Seeker: depth + object detection")

    parser.add_argument("input", help="Image, folder, video path, or webcam index like 0")
    parser.add_argument("--mode", choices=["image", "video", "webcam"], default="image")
    parser.add_argument("--outdir", default="depth_seeker_outputs")

    parser.add_argument("--yolo-model", default=None)
    parser.add_argument("--conf", type=float, default=0.35)

    parser.add_argument("--seg", action="store_true", help="Use YOLO segmentation")
    parser.add_argument("--track", action="store_true", help="Enable tracking IDs")
    parser.add_argument("--blend", action="store_true", help="Blend heatmap over image")
    parser.add_argument("--metric", action="store_true", help="Use metric depth model")
    parser.add_argument("--pointcloud", action="store_true", help="Export PLY point cloud for images")

    args = parser.parse_args()

    input_path = Path(args.input)
    if args.mode == "webcam":
        try:
            int(args.input)
        except ValueError:
            parser.error("webcam mode expects a numeric camera index, for example: 0")
    elif args.mode == "image" and not input_path.exists():
        parser.error(f"image input does not exist: {input_path}")
    elif args.mode == "video" and not input_path.is_file():
        parser.error(f"video input does not exist or is not a file: {input_path}")

    if args.mode == "image":
        process_images(args)
    else:
        process_video(args)


if __name__ == "__main__":
    main()
