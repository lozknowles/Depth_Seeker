"""Lazy runtime dependency loading for the Depth Seeker CLI."""

cv2 = None
Image = None
np = None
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
