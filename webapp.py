"""Standalone live-detection dashboard for a demo-quality UI.

Serves an MJPEG video stream + a stats JSON endpoint over Python's stdlib http.server (no
Flask/FastAPI - keeps the deployment container's pinned package set untouched).

    python3 webapp.py --backend fused --person-only --port 8000

Then open http://<device-ip>:8000 in a browser. Backend (bn/fused/onnx) and the confidence
threshold can both be switched live from the dashboard - no restart needed.

Only one process can hold the camera at a time - don't run this while a Jupyter notebook cell
also has CameraDisplay/Camera open.
"""
import argparse
import gc
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import torch

from utils.camera import Camera
from utils.live_pipeline import (preprocess_frame, run_detection, draw_boxes, letterbox_frame,
                                  unletterbox_boxes, letterbox_and_preprocess_gpu)
from utils.model_utils import load_any_model
from utils.onnx_export import ONNXYoloDetector
from utils.viz import class_to_num, num_to_class

BACKENDS = ("bn", "fused", "onnx")


class DetectionState:
    """Thread-safe holder for the latest annotated frame + stats + the live-tunable
    confidence threshold."""

    def __init__(self, conf_threshold: float):
        self._lock = threading.Lock()
        self._jpeg = None
        self._fps = 0.0
        self._num_detections = 0
        self._top_score = 0.0
        self._backend = ""
        self._switching = False
        self._conf_threshold = conf_threshold

    def update(self, jpeg: bytes, fps: float, num_detections: int, top_score: float) -> None:
        with self._lock:
            self._jpeg = jpeg
            self._fps = fps
            self._num_detections = num_detections
            self._top_score = top_score

    def snapshot(self):
        with self._lock:
            return self._jpeg, self._fps, self._num_detections, self._top_score

    def set_status(self, backend: str = None, switching: bool = None) -> None:
        with self._lock:
            if backend is not None:
                self._backend = backend
            if switching is not None:
                self._switching = switching

    def status(self):
        with self._lock:
            return self._backend, self._switching

    def set_conf_threshold(self, value: float) -> None:
        with self._lock:
            self._conf_threshold = value

    def get_conf_threshold(self) -> float:
        with self._lock:
            return self._conf_threshold


def load_backend(backend: str, args, device: str):
    if backend == "bn":
        return load_any_model(args.checkpoint, device=device).eval()
    if backend == "fused":
        return load_any_model(args.fused_pt, device=device).eval()
    return ONNXYoloDetector(args.fused_onnx)  # picks the best available onnxruntime provider itself


def capture_loop(state: DetectionState, stop_event: threading.Event, model, class_filter,
                  size: int = 320, nms_threshold: float = 0.25, gpu_preprocess: bool = False,
                  device: str = "cpu") -> None:
    # A checkpoint already retrained down to a single class has no other class to filter *out*,
    # and num_to_class(0) is "aeroplane" in the 20-class VOC table - not "person" - so a
    # single-class checkpoint needs its own label function too.
    label_fn = (lambda cls: "person") if getattr(model, "num_classes", 20) == 1 else num_to_class

    cam = Camera(width=640, height=360, capture_width=1280, capture_height=720, capture_fps=30)
    last = time.time()
    try:
        while not stop_event.is_set():
            frame_bgr = cam.read()
            if gpu_preprocess:
                tensor, transform = letterbox_and_preprocess_gpu(frame_bgr, size, device)
            else:
                canvas, transform = letterbox_frame(frame_bgr, size)
                tensor = preprocess_frame(canvas)

            # read live each frame (not a fixed closure value) so the dashboard's confidence
            # slider takes effect immediately, without tearing down/reloading the model
            conf_threshold = state.get_conf_threshold()
            boxes = run_detection(model, tensor, conf_threshold, nms_threshold, class_filter)[0]
            boxes = unletterbox_boxes(boxes, transform, size)
            frame = draw_boxes(frame_bgr.copy(), boxes, label_fn=label_fn)

            now = time.time()
            fps = 1.0 / (now - last) if now > last else 0.0
            last = now

            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue

            top_score = float(boxes[:, 4].max()) if boxes.numel() else 0.0
            state.update(jpeg.tobytes(), fps, boxes.shape[0], top_score)
    finally:
        cam.cap.release()


class PipelineController:
    """Owns the currently-running (model, capture thread) pair and can swap the backend at
    runtime. Only one model is ever held in memory at a time - a memory-constrained device
    won't tolerate two - so switching always fully tears down the old model (del + gc.collect +
    empty_cache) before loading the new one."""

    def __init__(self, state: DetectionState, args):
        self.state = state
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._lock = threading.Lock()
        self.thread = None
        self.stop_event = None
        self.model = None
        self.backend = None

    def start(self, backend: str) -> None:
        with self._lock:
            self._stop_locked()

            self.model = load_backend(backend, self.args, self.device)
            self.backend = backend
            self.state.set_status(backend=backend)

            class_filter = class_to_num("person") if (self.args.person_only and self.model.num_classes > 1) else None
            self.stop_event = threading.Event()
            self.thread = threading.Thread(
                target=capture_loop,
                args=(self.state, self.stop_event, self.model, class_filter),
                kwargs={"nms_threshold": self.args.nms_threshold,
                        "gpu_preprocess": self.args.gpu_preprocess, "device": self.device},
                daemon=True,
            )
            self.thread.start()

    def switch(self, backend: str) -> None:
        if backend == self.backend:
            return
        self.state.set_status(switching=True)
        try:
            self.start(backend)
        finally:
            self.state.set_status(switching=False)

    def _stop_locked(self) -> None:
        if self.thread is not None:
            self.stop_event.set()
            self.thread.join(timeout=5)
            self.thread = None
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class DashboardHandler(BaseHTTPRequestHandler):
    # set on the class before the server starts (see main())
    state: DetectionState = None
    controller: PipelineController = None
    person_only: bool = False
    dashboard_html: str = ""

    def log_message(self, format, *args):
        pass  # keep the console quiet during a demo

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._serve_html()
        elif path == "/stream.mjpg":
            self._serve_stream()
        elif path == "/stats.json":
            self._serve_stats()
        elif path == "/switch":
            self._serve_switch()
        elif path == "/set_threshold":
            self._serve_set_threshold()
        else:
            self.send_error(404)

    def _serve_html(self):
        body = self.dashboard_html.encode("utf-8")
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_stream(self):
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
        self.end_headers()
        try:
            while True:
                jpeg, _, _, _ = self.state.snapshot()
                if jpeg is None:
                    time.sleep(0.05)
                    continue
                self.wfile.write(b"--FRAME\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                time.sleep(0.01)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_stats(self):
        _, fps, num_detections, top_score = self.state.snapshot()
        backend, switching = self.state.status()
        payload = json.dumps({
            "fps": round(fps, 1),
            "backend": backend,
            "switching": switching,
            "person_only": self.person_only,
            "num_detections": num_detections,
            "top_score": round(top_score, 2),
            "conf_threshold": round(self.state.get_conf_threshold(), 2),
        }).encode("utf-8")
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-cache, private")
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_switch(self):
        query = parse_qs(urlparse(self.path).query)
        backend = (query.get("backend") or [None])[0]
        if backend not in BACKENDS:
            self.send_error(400, f"backend must be one of {BACKENDS}")
            return
        # runs in the background - loading a model (and, on a cold GPU context, JIT-compiling
        # its first CUDA/cuDNN kernels) can take seconds, and the HTTP response shouldn't block
        # on that. The dashboard polls /stats.json (switching=true) to show progress meanwhile.
        threading.Thread(target=self.controller.switch, args=(backend,), daemon=True).start()

        payload = json.dumps({"status": "switching", "backend": backend}).encode("utf-8")
        try:
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_set_threshold(self):
        query = parse_qs(urlparse(self.path).query)
        raw = (query.get("value") or [None])[0]
        try:
            value = float(raw)
        except (TypeError, ValueError):
            self.send_error(400, "value must be a float")
            return
        value = max(0.0, min(1.0, value))
        self.state.set_conf_threshold(value)  # capture_loop picks this up on its next frame

        payload = json.dumps({"conf_threshold": value}).encode("utf-8")
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=list(BACKENDS), default="fused")
    parser.add_argument("--person-only", dest="person_only", action="store_true", default=True)
    parser.add_argument("--no-person-only", dest="person_only", action="store_false")
    parser.add_argument("--checkpoint", default="voc_pretrained.pt")
    parser.add_argument("--fused-pt", default="voc_pretrained_fused.pt")
    parser.add_argument("--fused-onnx", default="voc_pretrained_fused.onnx")
    parser.add_argument("--conf-threshold", type=float, default=0.35)
    parser.add_argument("--nms-threshold", type=float, default=0.25)
    # opt-in: moves letterbox-resize + BGR->RGB + normalize onto the GPU (Torch ops) instead of
    # cv2 on the CPU - see live_pipeline.py's letterbox_and_preprocess_gpu() docstring.
    parser.add_argument("--gpu-preprocess", action="store_true", default=False)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    state = DetectionState(conf_threshold=args.conf_threshold)
    controller = PipelineController(state, args)
    print(f"using device={controller.device}")
    controller.start(args.backend)

    DashboardHandler.state = state
    DashboardHandler.controller = controller
    DashboardHandler.person_only = args.person_only
    DashboardHandler.dashboard_html = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")

    server = ThreadingHTTPServer(("0.0.0.0", args.port), DashboardHandler)
    print(f"Dashboard running at http://0.0.0.0:{args.port}  "
          f"(backend={args.backend}, person_only={args.person_only}, conf_threshold={args.conf_threshold})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
