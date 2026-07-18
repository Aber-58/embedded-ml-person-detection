import time
from typing import Callable, List, Optional

import cv2
import numpy as np
import torch

from utils.viz import num_to_class
from utils.yolo import filter_boxes, nms


def preprocess_frame(frame_bgr: np.ndarray) -> torch.Tensor:
    """Convert a BGR8 HxWx3 numpy frame (already sized to the model's input, e.g. 320x320)
    into a normalized (1,3,H,W) tensor."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).float().div(255.0).permute(2, 0, 1).unsqueeze(0)


def letterbox_frame(frame_bgr: np.ndarray, size: int = 320):
    """Resize frame_bgr to fit within a size x size square, preserving aspect ratio, and pad
    the remainder with black bars - unlike a naive top-left crop (frame_bgr[0:size, 0:size]),
    this keeps the camera's whole field of view for the *model*. A 640x360 capture cropped to
    its top-left 320x320 corner throws away everything right of x=320 and below y=360, so a
    person has to stand in that corner to be detected at all.

    Returns (canvas, transform); pass transform to unletterbox_boxes() to map the model's box
    coordinates (normalized against this padded canvas) back onto the original frame - so the
    *displayed* video can stay the original, unpadded frame instead of showing the black bars."""
    h, w = frame_bgr.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, (pad_x, pad_y, new_w, new_h)


def unletterbox_boxes(boxes: torch.Tensor, transform, size: int = 320) -> torch.Tensor:
    """Map box coordinates (rows [cx,cy,w,h,score,class], normalized 0..1 against the size x
    size letterboxed canvas letterbox_frame() produced) back to coordinates normalized against
    the original pre-letterbox frame - undoes exactly the scale+pad letterbox_frame applied, so
    the boxes can be drawn on the original camera frame instead of the padded canvas."""
    if boxes.numel() == 0:
        return boxes
    pad_x, pad_y, new_w, new_h = transform
    out = boxes.clone()
    out[:, 0] = (boxes[:, 0] * size - pad_x) / new_w
    out[:, 1] = (boxes[:, 1] * size - pad_y) / new_h
    out[:, 2] = boxes[:, 2] * size / new_w
    out[:, 3] = boxes[:, 3] * size / new_h
    return out


_BOX_COLOR = (12, 163, 12)  # BGR - matches the dashboard's "good" status green, high-contrast
                            # against skin tones/indoor backgrounds where plain red disappears
_TEXT_COLOR = (255, 255, 255)


def draw_boxes(frame_bgr: np.ndarray, boxes: torch.Tensor) -> np.ndarray:
    """Draw detection boxes (rows [cx,cy,w,h,score,class], normalized 0..1 against frame_bgr's
    own size) onto frame_bgr in place, and return it."""
    h, w = frame_bgr.shape[:2]
    for cx, cy, bw, bh, score, cls in boxes.tolist():
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), _BOX_COLOR, 3)

        label = f"{num_to_class(int(cls))} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_y = y1 if y1 - th - baseline - 6 >= 0 else y2 + th + baseline + 6
        # filled background chip behind the text - a bare stroke gets lost against busy/dark
        # frames, a solid chip stays legible regardless of what's behind it
        cv2.rectangle(frame_bgr, (x1, label_y - th - baseline - 4), (x1 + tw + 6, label_y),
                       _BOX_COLOR, cv2.FILLED)
        cv2.putText(frame_bgr, label, (x1 + 3, label_y - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, _TEXT_COLOR, 2, cv2.LINE_AA)
    return frame_bgr


class FPSMeter:
    def __init__(self):
        self._last = time.time()

    def tick(self) -> float:
        now = time.time()
        dt = now - self._last
        self._last = now
        return 1.0 / dt if dt > 0 else 0.0


def _model_device(model_or_wrapper) -> Optional[torch.device]:
    """The device a torch model's parameters live on, or None for a non-torch wrapper
    (e.g. ONNXYoloDetector, which stays CPU-side in Python - its GPU acceleration happens
    inside the onnxruntime session via its `providers`, not via moving Python tensors)."""
    if isinstance(model_or_wrapper, torch.nn.Module):
        return next(model_or_wrapper.parameters()).device
    return None


def run_detection_profiled(model_or_wrapper, frame_tensor: torch.Tensor, conf_threshold: float = 0.1,
                            nms_threshold: float = 0.25, class_filter: Optional[int] = None):
    """Same behavior as run_detection, but also returns a dict of per-stage wall-clock times
    in milliseconds: h2d_ms, inference_ms, d2h_ms, nms_ms.

    torch.cuda.synchronize() is called at each CUDA stage boundary so these numbers reflect
    actual GPU completion, not just kernel-launch (dispatch) time - CUDA calls return to Python
    as soon as the work is *queued*, so without an explicit sync, an early stage looks
    artificially fast and all of its real GPU time gets silently folded into whichever later
    stage happens to block on the result first (typically the .cpu() copy)."""
    timings = {}
    device = _model_device(model_or_wrapper)

    t0 = time.perf_counter()
    if device is not None:
        frame_tensor = frame_tensor.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
    timings["h2d_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    with torch.no_grad():
        output = model_or_wrapper(frame_tensor, yolo=True)
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize()
    timings["inference_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    if isinstance(output, torch.Tensor) and output.is_cuda:
        output = output.cpu()
    timings["d2h_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    boxes = nms(filter_boxes(output, conf_threshold), nms_threshold)
    if class_filter is not None:
        boxes = [b[b[:, 5] == class_filter] for b in boxes]
    timings["nms_ms"] = (time.perf_counter() - t0) * 1000

    return boxes, timings


def run_detection(model_or_wrapper, frame_tensor: torch.Tensor, conf_threshold: float = 0.1,
                   nms_threshold: float = 0.25, class_filter: Optional[int] = None) -> List[torch.Tensor]:
    """Run a torch TinyYoloV2(Fused) model or an ONNXYoloDetector on a preprocessed frame and
    return the post-NMS boxes - identical code path regardless of backend.

    Moves the input to the model's device automatically (e.g. `load_any_model(path,
    device="cuda")`) and brings the output back to the CPU before NMS/drawing - callers never
    need to know or pass a device themselves.

    `class_filter`: if given, only keep boxes of that class index (e.g. `class_to_num("person")`
    from utils/viz.py) - a stopgap for a "person-only" demo on the original 20-class checkpoint,
    without waiting for a retrained/pruned one from Track A.

    Thin wrapper around run_detection_profiled() that drops the timing breakdown - the two
    can't drift apart since this is the only caller-facing difference between them."""
    boxes, _ = run_detection_profiled(model_or_wrapper, frame_tensor, conf_threshold,
                                       nms_threshold, class_filter)
    return boxes


def make_camera_callback(model_or_wrapper, conf_threshold: float = 0.1, nms_threshold: float = 0.25,
                          size: int = 320, class_filter: Optional[int] = None) -> Callable[[np.ndarray], np.ndarray]:
    """Build the callback(image) -> image function CameraDisplay requires: crop to the model's
    input size, run detection, draw boxes, overlay FPS."""
    fps_meter = FPSMeter()

    def callback(frame_bgr: np.ndarray) -> np.ndarray:
        canvas, transform = letterbox_frame(frame_bgr, size)

        tensor = preprocess_frame(canvas)
        boxes = run_detection(model_or_wrapper, tensor, conf_threshold, nms_threshold, class_filter)[0]
        boxes = unletterbox_boxes(boxes, transform, size)
        frame = draw_boxes(frame_bgr.copy(), boxes)

        fps = fps_meter.tick()
        cv2.putText(frame, f"fps={fps:.1f}", (2, 25), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (100, 255, 0), 2, cv2.LINE_AA)
        return frame

    return callback
