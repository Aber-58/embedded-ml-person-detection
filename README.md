# TinyYOLOv2 Deployment Pipeline for NVIDIA Jetson Nano

Deployment and optimization pipeline that takes a TinyYOLOv2 object detector from "trained
checkpoint" to "runs live off a CSI camera on a Jetson Nano at real-time-ish FPS." Built as my
contribution to a team project for the *Embedded Machine Learning Lab* at KIT: the team split
into person-only retraining/pruning (a teammate's part) and this deployment side, designed so
it can load **any** checkpoint the training side produces — original, finetuned, or pruned to
an arbitrary width — without hardcoding channel counts anywhere.

This repo contains my part of that project, extracted and cleaned up for portfolio purposes
(the full team repo also has the training notebooks, the dataset loader, and course material
that isn't mine to showcase).

## What it does

- **Loads any TinyYOLOv2 checkpoint** by deriving channel widths, class count, anchors, and
  BatchNorm presence directly from the state dict's tensor shapes — a checkpoint pruned to an
  arbitrary width loads exactly like the original, no code changes required.
- **Fuses BatchNorm into the preceding Conv layers** for faster inference (mathematically
  identical output, fewer ops at runtime).
- **Exports to ONNX** and runs it through `onnxruntime`, auto-selecting the best available
  execution provider (TensorRT > CUDA > CPU).
- **Runs a live camera pipeline**: letterboxed preprocessing (keeps the full field of view
  instead of naively cropping), detection, NMS, box drawing, either through a Jupyter widget or
  a small self-contained web dashboard.
- **Profiles itself**: per-stage timing (preprocess / host↔device transfer / inference / NMS)
  with proper CUDA synchronization, so "why is this slow" has a real, measured answer instead
  of a guess.
- **Structurally prunes** the network (removes whole channels, not just zeroes out weights) so
  results actually get faster, not just sparser.

## Why this exists / the constraints that shaped it

The target is a 2GB Jetson Nano running a shared, version-pinned Docker container. That
constrained several decisions:

- The web dashboard (`webapp.py` + `dashboard.html`) uses only Python's stdlib `http.server` —
  no Flask/FastAPI — because installing new packages into the container risked breaking other
  finely-matched package versions the rest of the team depended on.
- `utils/model_utils.py`'s shape-driven architecture parsing exists specifically so this code
  never needs touching again once the training side prunes the network to a different width.
- The ONNX export deliberately excludes the YOLO decode step (anchor/meshgrid math) from the
  exported graph — it's fragile across ONNX opsets — and instead calls the exact same
  `decode_yolo()` function from both the PyTorch and ONNXRuntime code paths, so the two
  inference backends can never numerically diverge from each other.

## Debugging notes worth mentioning

A few real bugs surfaced while getting this running on the actual board, each with a
counter-intuitive root cause:

- **"Could not read image from camera"** turned out to be two unrelated bugs stacked on top of
  each other: the container's 500MB memory limit being exceeded by holding multiple model
  variants in memory at once, and — after fixing that — a glibc static-TLS exhaustion error
  (`cannot allocate memory in static TLS block`) when the GStreamer camera plugin tried to
  `dlopen` after PyTorch had already claimed the available TLS slots. Fixed with a targeted
  `LD_PRELOAD`.
- **GPU running at a fraction of its rated clock** despite the power mode already being set to
  max performance — the DVFS governor doesn't ramp up for short, bursty inference workloads.
  Fixed with `jetson_clocks` (has to be re-applied after every reboot).
- **A cold-start measurement artifact**: an early benchmark comparing BatchNorm-fusion showed a
  ~4x speedup, which turned out to be mostly wrong — the *first* backend benchmarked in a
  process always absorbs CUDA/cuDNN's one-time kernel JIT-compilation cost, which got folded
  into its throughput average. Re-measuring with an explicit warmup period showed BN-fusion's
  real steady-state benefit is much smaller; the earlier comparison was mostly measuring which
  backend happened to run first, not which one was actually faster.

## Performance (Jetson Nano, after `jetson_clocks`, 320×320 input, warmed up)

| Backend | Preprocess | Inference | Total | FPS |
|---|---|---|---|---|
| PyTorch, BatchNorm (unfused) | 19.8 ms | 51.4 ms | 76.0 ms | 13.2 |
| PyTorch, BN fused into Conv | 18.4 ms | 51.7 ms | 75.0 ms | 13.3 |
| ONNXRuntime (CUDA/TensorRT EP) | 18.3 ms | 34.6 ms | 56.0 ms | 17.9 |

Preprocessing (color conversion + tensor normalization) is consistently the second-largest cost
across every backend — a clear next optimization target if more FPS is needed.

## Repository layout

```
tinyyolov2.py           TinyYoloV2(num_classes, channels=None, batch_norm=True) - generalized
                        to arbitrary channel widths; decode_yolo() as a standalone function
                        shared by both inference backends; TinyYoloV2Fused for post-fusion use.
utils/
  model_utils.py        Shape-driven architecture parsing + safe state dict loading.
  bn_fusion.py          Conv+BatchNorm fusion (weight math + orchestration).
  onnx_export.py         ONNX export + an onnxruntime-backed drop-in replacement model.
  live_pipeline.py       Letterbox preprocessing, detection, box drawing, per-stage profiling.
  pruning.py             Structured (whole-channel) pruning with importance-ranked weight reuse.
  viz.py, yolo.py,       Provided by the course (VOC class names, NMS/box filtering, camera
  camera.py              capture wrapper) - included only so imports resolve; not my work.
webapp.py               Live MJPEG dashboard: stdlib-only HTTP server, hot-swaps the running
                        detection backend without a process restart.
dashboard.html          The dashboard's frontend.
profile_pipeline.py     Standalone CLI tool: per-stage latency breakdown against a real camera.
```

## Running it

Needs PyTorch, torchvision, OpenCV, ONNX, and onnxruntime (see `requirements.txt`). The camera
pipeline additionally needs `jetcam` and a Jetson-style CSI camera setup — `utils/camera.py` is
Jetson-specific and won't run on a regular PC, but everything else (model code, BN fusion, ONNX
export, pruning) works anywhere PyTorch does.

```bash
pip install -r requirements.txt

# Live dashboard (on the Jetson, with a camera attached)
python3 webapp.py --backend fused --person-only --port 8000

# Per-stage latency breakdown against the real camera
python3 profile_pipeline.py --backend fused --frames 100
```

Pretrained weights aren't included in this repo (binary checkpoint, not mine to redistribute).

## Note on tooling

Built with AI-assisted pair-programming (Claude Code) as part of my normal workflow - I directed
the architecture, debugged the on-device issues over SSH, made the design tradeoffs, and
verified everything against the real hardware.
