import time
from typing import Callable, List, Optional

import cv2
import numpy as np
import torch

from utils.viz import num_to_class
from utils.yolo import filter_boxes, nms


def preprocess_frame(frame_bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 image to a normalized (1, 3, H, W) RGB tensor."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).float().div(255.0).permute(2, 0, 1).unsqueeze(0)


def letterbox_frame(frame_bgr: np.ndarray, size: int = 320):
    """Scale the frame to fit size x size and pad with black.

    Returns (canvas, transform). unletterbox_boxes() uses transform to map boxes back.
    """
    h, w = frame_bgr.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, (pad_x, pad_y, new_w, new_h)


def letterbox_and_preprocess_gpu(frame_bgr: np.ndarray, size: int, device) -> tuple:
    """letterbox_frame() and preprocess_frame() in one step on `device`.

    Bilinear resizing in torch differs slightly from cv2. The effect on AP was not measured.
    """
    h, w = frame_bgr.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2

    x = torch.from_numpy(frame_bgr).to(device)
    x = x.permute(2, 0, 1).unsqueeze(0).float()
    x = x[:, [2, 1, 0], :, :]  # BGR -> RGB
    x = torch.nn.functional.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)

    canvas = torch.zeros((1, 3, size, size), device=device, dtype=x.dtype)
    canvas[:, :, pad_y:pad_y + new_h, pad_x:pad_x + new_w] = x
    canvas = canvas.div(255.0)
    return canvas, (pad_x, pad_y, new_w, new_h)


def unletterbox_boxes(boxes: torch.Tensor, transform, size: int = 320) -> torch.Tensor:
    """Map normalized boxes from the padded canvas back to the original frame."""
    if boxes.numel() == 0:
        return boxes
    pad_x, pad_y, new_w, new_h = transform
    out = boxes.clone()
    out[:, 0] = (boxes[:, 0] * size - pad_x) / new_w
    out[:, 1] = (boxes[:, 1] * size - pad_y) / new_h
    out[:, 2] = boxes[:, 2] * size / new_w
    out[:, 3] = boxes[:, 3] * size / new_h
    return out


_BOX_COLOR = (12, 163, 12)  # BGR
_TEXT_COLOR = (255, 255, 255)


def draw_boxes(frame_bgr: np.ndarray, boxes: torch.Tensor, label_fn=num_to_class) -> np.ndarray:
    """Draw boxes [cx, cy, w, h, score, class] (normalized) onto the frame, in place.

    Pass a label_fn for one-class models: their class 0 is "aeroplane" in the VOC list.
    """
    h, w = frame_bgr.shape[:2]
    for cx, cy, bw, bh, score, cls in boxes.tolist():
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), _BOX_COLOR, 3)

        label = f"{label_fn(int(cls))} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_y = y1 if y1 - th - baseline - 6 >= 0 else y2 + th + baseline + 6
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
    """Device of a torch model, None for ONNXYoloDetector."""
    if isinstance(model_or_wrapper, torch.nn.Module):
        return next(model_or_wrapper.parameters()).device
    return None


def run_detection_profiled(model_or_wrapper, frame_tensor: torch.Tensor, conf_threshold: float = 0.1,
                            nms_threshold: float = 0.25, class_filter: Optional[int] = None):
    """run_detection() that also returns the time per stage in ms.

    CUDA calls return before the work is done, so every stage ends with a synchronize().
    """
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
    """Run the model on a preprocessed frame and return the boxes after NMS.

    class_filter keeps only one class index.
    """
    boxes, _ = run_detection_profiled(model_or_wrapper, frame_tensor, conf_threshold,
                                       nms_threshold, class_filter)
    return boxes


def make_camera_callback(model_or_wrapper, conf_threshold: float = 0.1, nms_threshold: float = 0.25,
                          size: int = 320, class_filter: Optional[int] = None) -> Callable[[np.ndarray], np.ndarray]:
    """Callback for CameraDisplay in the notebook: detect, draw boxes and FPS."""
    fps_meter = FPSMeter()
    label_fn = (lambda cls: "person") if getattr(model_or_wrapper, "num_classes", 20) == 1 else num_to_class

    def callback(frame_bgr: np.ndarray) -> np.ndarray:
        canvas, transform = letterbox_frame(frame_bgr, size)

        tensor = preprocess_frame(canvas)
        boxes = run_detection(model_or_wrapper, tensor, conf_threshold, nms_threshold, class_filter)[0]
        boxes = unletterbox_boxes(boxes, transform, size)
        frame = draw_boxes(frame_bgr.copy(), boxes, label_fn=label_fn)

        fps = fps_meter.tick()
        cv2.putText(frame, f"fps={fps:.1f}", (2, 25), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (100, 255, 0), 2, cv2.LINE_AA)
        return frame

    return callback
