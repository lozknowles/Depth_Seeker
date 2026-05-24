"""Model loading and device selection."""

from . import dependencies as deps

DEPTH_MODEL_RELATIVE = "depth-anything/Depth-Anything-V2-Large-hf"
DEPTH_MODEL_METRIC = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
YOLO_DETECT_MODEL = "yolo11n.pt"
YOLO_SEG_MODEL = "yolo11n-seg.pt"


def resolve_device(device="auto"):
    deps.ensure_runtime_dependencies()

    if device == "auto":
        return 0 if deps.torch.cuda.is_available() else -1
    if device == "cpu":
        return -1
    if device == "cuda":
        if not deps.torch.cuda.is_available():
            raise RuntimeError("CUDA was requested with --device cuda, but torch cannot access CUDA.")
        return 0

    try:
        numeric_device = int(device)
    except ValueError as exc:
        raise RuntimeError(f"Unsupported device value: {device}") from exc

    if numeric_device >= 0 and not deps.torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {numeric_device} was requested, but torch cannot access CUDA.")

    return numeric_device


def describe_device(pipeline_device):
    if pipeline_device == -1:
        return "cpu"
    return f"cuda:{pipeline_device}"


def load_depth_pipeline(metric=False, device="auto", model=None):
    deps.ensure_runtime_dependencies()
    model = model or (DEPTH_MODEL_METRIC if metric else DEPTH_MODEL_RELATIVE)
    pipeline_device = resolve_device(device)

    return deps.pipeline(
        task="depth-estimation",
        model=model,
        device=pipeline_device,
    ), model, pipeline_device


def load_yolo(seg=False, model=None):
    deps.ensure_runtime_dependencies()

    if model:
        return deps.YOLO(model), model

    selected_model = YOLO_SEG_MODEL if seg else YOLO_DETECT_MODEL
    return deps.YOLO(selected_model), selected_model
