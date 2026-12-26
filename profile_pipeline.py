"""Per-stage pipeline profiler: capture / preprocess / H2D / inference / D2H / NMS / draw,
averaged over real camera frames. Plain FPS numbers can't say *where* the time goes - this
fills in that breakdown so "why is fused-cuda stuck near 10fps despite jetson_clocks" has an
actual answer instead of a guess.

Run inside the target container (needs torch/cv2/the real camera; only one process may hold
the camera at a time - close any Jupyter cell with Camera/CameraDisplay open first):
    python3 profile_pipeline.py --backend bn
    python3 profile_pipeline.py --backend fused
    python3 profile_pipeline.py --backend onnx
    python3 profile_pipeline.py --backend onnx --gpu-preprocess   # see live_pipeline.py
"""
import argparse
import time

import cv2  # noqa: F401  (import before torch - avoids a glibc static-TLS crash on this board)
import torch

from utils.camera import Camera
from utils.live_pipeline import (preprocess_frame, run_detection_profiled, draw_boxes,
                                  letterbox_frame, unletterbox_boxes, letterbox_and_preprocess_gpu)
from utils.model_utils import load_any_model
from utils.onnx_export import ONNXYoloDetector
from utils.viz import class_to_num, num_to_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["bn", "fused", "onnx"], default="fused")
    parser.add_argument("--checkpoint", default="voc_pretrained.pt")
    parser.add_argument("--fused-pt", default="voc_pretrained_fused.pt")
    parser.add_argument("--fused-onnx", default="voc_pretrained_fused.onnx")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--person-only", dest="person_only", action="store_true", default=True)
    parser.add_argument("--no-person-only", dest="person_only", action="store_false")
    parser.add_argument("--conf-threshold", type=float, default=0.1)
    parser.add_argument("--nms-threshold", type=float, default=0.25)
    parser.add_argument("--gpu-preprocess", action="store_true", default=False)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.backend == "bn":
        model = load_any_model(args.checkpoint, device=device).eval()
    elif args.backend == "fused":
        model = load_any_model(args.fused_pt, device=device).eval()
    else:
        model = ONNXYoloDetector(args.fused_onnx)  # picks its own onnxruntime provider

    # A checkpoint already retrained down to a single class has no other class to filter *out*,
    # and its one output class is index 0 - not the 20-class VOC "person" index class_to_num()
    # returns. Applying the filter unconditionally would silently drop every detection for any
    # single-class checkpoint.
    class_filter = class_to_num("person") if (args.person_only and model.num_classes > 1) else None
    # Same reasoning for the label: num_to_class(0) is "aeroplane" in the 20-class VOC table,
    # which would mislabel a correctly detected person on a single-class checkpoint.
    label_fn = (lambda cls: "person") if getattr(model, "num_classes", 20) == 1 else num_to_class

    cam = Camera(width=640, height=360, capture_width=1280, capture_height=720, capture_fps=30)
    stage_totals = {"capture_ms": 0.0, "preprocess_ms": 0.0, "h2d_ms": 0.0, "inference_ms": 0.0,
                     "d2h_ms": 0.0, "nms_ms": 0.0, "draw_ms": 0.0}
    n = 0
    try:
        for i in range(args.warmup + args.frames):
            t0 = time.perf_counter()
            frame_bgr = cam.read()
            t_capture = time.perf_counter()

            if args.gpu_preprocess:
                tensor, transform = letterbox_and_preprocess_gpu(frame_bgr, args.size, device)
                if device == "cuda":
                    # CUDA calls return before the work is done. Without this, the rest of the
                    # preprocessing is counted as inference (see README, "Timing").
                    torch.cuda.synchronize()
            else:
                canvas, transform = letterbox_frame(frame_bgr, args.size)
                tensor = preprocess_frame(canvas)
            t_preprocess = time.perf_counter()

            boxes, timings = run_detection_profiled(model, tensor, args.conf_threshold,
                                                      args.nms_threshold, class_filter)
            boxes = unletterbox_boxes(boxes[0], transform, args.size)
            t_detect = time.perf_counter()

            frame = draw_boxes(frame_bgr.copy(), boxes, label_fn=label_fn)
            t_draw = time.perf_counter()

            if i >= args.warmup:
                stage_totals["capture_ms"] += (t_capture - t0) * 1000
                stage_totals["preprocess_ms"] += (t_preprocess - t_capture) * 1000
                stage_totals["h2d_ms"] += timings["h2d_ms"]
                stage_totals["inference_ms"] += timings["inference_ms"]
                stage_totals["d2h_ms"] += timings["d2h_ms"]
                stage_totals["nms_ms"] += timings["nms_ms"]
                stage_totals["draw_ms"] += (t_draw - t_detect) * 1000
                n += 1
    finally:
        cam.cap.release()

    pipeline_ms = sum(v for k, v in stage_totals.items() if k != "capture_ms") / n
    capture_ms = stage_totals["capture_ms"] / n

    print(f"\nbackend={args.backend} device={device} person_only={args.person_only} "
          f"gpu_preprocess={args.gpu_preprocess} ({n} frames after {args.warmup} warmup)\n")
    for stage, total in stage_totals.items():
        avg = total / n
        share = f"  ({100 * avg / pipeline_ms:.0f}% of pipeline)" if stage != "capture_ms" else "  (excluded from pipeline total below)"
        print(f"  {stage:16s} {avg:7.2f} ms{share}")
    print(f"\n  pipeline total   {pipeline_ms:7.2f} ms  -> {1000 / pipeline_ms:.2f} fps "
          f"(preprocess..draw, matches earlier benchmark methodology)")
    print(f"  incl. capture    {pipeline_ms + capture_ms:7.2f} ms  -> "
          f"{1000 / (pipeline_ms + capture_ms):.2f} fps (real end-to-end, capture included)")


if __name__ == "__main__":
    main()
