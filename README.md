# TinyYOLOv2 Deployment Pipeline for NVIDIA Jetson Nano

Deployment and optimization pipeline that takes a TinyYOLOv2 object detector from "trained
checkpoint" to "runs live off a CSI camera on a Jetson Nano at real-time-ish FPS." Built as my
contribution to a team project for the *Embedded Machine Learning Lab* at KIT: the team split
into person-only retraining/pruning (a teammate's part, included under
`context/track-a-teammate-contribution/` for context — see the note there) and this deployment
side, designed so it can load **any** checkpoint the training side produces — original,
finetuned, or pruned to an arbitrary width — without hardcoding channel counts anywhere.

## What it does

- **Loads any TinyYOLOv2 checkpoint** by deriving channel widths, class count, anchors, and
  BatchNorm presence directly from the state dict's tensor shapes — a checkpoint pruned to an
  arbitrary width loads exactly like the original, no code changes required.
- **Fuses BatchNorm into the preceding Conv layers** for faster inference (mathematically
  identical output — verified to a max deviation of <3e-5 against the unfused model, on real,
  differently-pruned checkpoints).
- **Exports to ONNX** and runs it through `onnxruntime`, auto-selecting the best available
  execution provider (TensorRT > CUDA > CPU).
- **Runs a live camera pipeline**: letterboxed preprocessing (keeps the full field of view
  instead of naively cropping), detection, NMS, box drawing, either through a Jupyter widget or
  a small self-contained web dashboard with a live backend switch and confidence-threshold slider.
- **Profiles itself**: per-stage timing (preprocess / host↔device transfer / inference / NMS)
  with proper CUDA synchronization, so "why is this slow" has a real, measured answer instead
  of a guess — and an optimization that acts directly on that answer (see below).
- **Structurally prunes** the network (removes whole channels, not just zeroes out weights) so
  results actually get faster, not just sparser — a self-contained utility used to synthesize
  test checkpoints for pipeline development independent of the training side's schedule.
- **Independently re-measures AP** for every checkpoint the training side delivers, with one
  consistent methodology — see the rigor note below for why that turned out to matter.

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

Real bugs found while getting this running against actual hardware and actual (not synthetic)
checkpoints, each with a counter-intuitive root cause:

- **Detections silently dropped to zero for every retrained checkpoint.** The `--person-only`
  filter always looked for the 20-class VOC "person" index (14) — correct for the raw
  20-class checkpoint, but a checkpoint already retrained down to a single class only ever
  outputs class index 0. The filter matched nothing, and every detection vanished with no
  error — the pipeline looked broken, but every intermediate stage was working correctly. Fixed
  by only applying the class filter when the loaded model actually has more than one output
  class.
- **A correctly detected person, labeled "aeroplane."** Box coordinates were right, confidence
  was right, only the text label was wrong — the label lookup used the same 20-class table,
  where index 0 happens to be "aeroplane" (alphabetically first). Same root cause as the bug
  above, different symptom, since it only shows up once detections are actually flowing again.
- **"Could not read image from camera"** turned out to be two unrelated bugs stacked on top of
  each other: the container's 500MB memory limit being exceeded by holding multiple model
  variants in memory at once, and — after fixing that — a glibc static-TLS exhaustion error
  (`cannot allocate memory in static TLS block`) when the GStreamer camera plugin tried to
  `dlopen` after PyTorch had already claimed the available TLS slots. Fixed with a targeted
  `LD_PRELOAD`. Later resurfaced in a third, unrelated form: a leftover background process (or a
  camera daemon that hadn't fully re-initialized after a restart) silently holding the device,
  fixed by confirming no other process held `/dev/video0` and giving the camera daemon a few
  seconds to settle after a restart before the next open attempt.
- **GPU running at a fraction of its rated clock** despite the power mode already being set to
  max performance — the DVFS governor doesn't ramp up for short, bursty inference workloads.
  Fixed with `jetson_clocks` (has to be re-applied after every reboot).
- **A cold-start measurement artifact**: an early benchmark comparing BatchNorm-fusion showed a
  ~4x speedup, which turned out to be mostly wrong — the *first* backend benchmarked in a
  process always absorbs CUDA/cuDNN's one-time kernel JIT-compilation cost, which got folded
  into its throughput average. Re-measuring with an explicit warmup period showed BN-fusion's
  real steady-state benefit is much smaller; the earlier comparison was mostly measuring which
  backend happened to run first, not which one was actually faster.

**A rigor note, not a bug:** the training side's own log file for one of its pruning runs
described a gentler pruning schedule than the checkpoint files actually delivered — the log
simply hadn't been updated after a later, more aggressive run overwrote the same filenames.
Trusting it would have meant reporting the wrong numbers. The fix was procedural, not code: every
checkpoint gets independently re-measured for AP with one consistent methodology
(`eval_checkpoints.py`) instead of trusting whatever log or changelog shipped with it.

## Performance

**Full camera pipeline** (capture → preprocess → inference → NMS → draw, real end-to-end FPS,
Jetson Nano, `jetson_clocks` active):

| Checkpoint | BN | Fused | ONNXRuntime |
|---|---:|---:|---:|
| Original, unpruned (15.76M params) | 13.2 fps | 13.3 fps | 17.9 fps |
| Pruned to 8.58M params (best accuracy of the pruning run) | 17.9 fps | 17.4 fps | 19.8 fps |
| Pruned to 7.09M params (fastest, ~1% less accurate) | 17.8 fps | 18.6 fps | 21.1 fps |

BN fusion is mathematically identical to the unfused model (verified to <3e-5 max deviation) —
its own FPS contribution is close to noise here; the clear win is ONNXRuntime's execution
provider, +30-38% over native PyTorch across all three checkpoints.

**Model-only inference** (no camera/preprocessing/NMS overhead, isolates the actual pruning
effect) tells a clearer story about *why* the pruned checkpoints above are faster:

| Params | Torch (fused) | ONNXRuntime |
|---:|---:|---:|
| 13.74M | 23.0 fps | 34.1 fps |
| 11.89M | 25.6 fps | 37.5 fps |
| 10.17M | 28.5 fps | 40.5 fps |
| 8.58M | 32.1 fps | 44.4 fps |
| 7.09M | 35.4 fps | 48.7 fps |

Fewer parameters translates close to linearly into inference time here, since the pruning
method removes whole channels (actual FLOPs reduction), not just individual weights. Full
breakdown across every step: `plots/fps_backend_comparison.png`.

**Preprocessing optimization**, found via the per-stage profiler (`plots/pipeline_profiling.png`):
letterbox-resize + color conversion + normalization were consistently the second-largest cost in
the pipeline (18-21ms, 33-43% of total frame time) — moving that work from `cv2` on the CPU to
Torch/CUDA ops on the GPU (`--gpu-preprocess`) cuts it to a fraction of that and lifts the full
pipeline well past its previous ceiling:

| | Preprocess | Full pipeline | FPS |
|---|---:|---:|---:|
| CPU (`cv2`) | 18.3 ms | 46.2 ms | 21.6 |
| **GPU (Torch/CUDA)** | **2.5 ms** (−86%) | **33.0 ms** | **30.3** (+40%) |

**Pruning tradeoff** (structured, importance-ranked channel pruning + retraining on the training
side, independently re-measured here): accuracy stays essentially flat from 13.74M down to
7.09M parameters (a 48% reduction) while inference time drops proportionally — see
`plots/pruning_tradeoff.png`.

## Repository layout

```
tinyyolov2.py           TinyYoloV2(num_classes, channels=None, batch_norm=True) - generalized
                        to arbitrary channel widths; decode_yolo() as a standalone function
                        shared by both inference backends; TinyYoloV2Fused for post-fusion use.
utils/
  model_utils.py        Shape-driven architecture parsing + safe state dict loading.
  bn_fusion.py          Conv+BatchNorm fusion (weight math + orchestration).
  onnx_export.py         ONNX export + an onnxruntime-backed drop-in replacement model.
  live_pipeline.py       Letterbox preprocessing (CPU/cv2 or GPU/Torch), detection, box drawing,
                        per-stage profiling.
  pruning.py             Structured (whole-channel) pruning with importance-ranked weight reuse.
  viz.py, yolo.py,       Provided by the course (VOC class names, NMS/box filtering, camera
  camera.py, ap.py,      capture wrapper, dataset loader, 11-point interpolated AP) - included
  loss.py, dataloader.py only so imports resolve; not my work.
webapp.py               Live MJPEG dashboard: stdlib-only HTTP server, hot-swaps the running
                        detection backend and confidence threshold without a process restart.
dashboard.html          The dashboard's frontend.
profile_pipeline.py     Standalone CLI tool: per-stage latency breakdown against a real camera.
eval_checkpoints.py     Independent AP re-measurement across all delivered checkpoints, one
                        consistent methodology - see the rigor note above.
plots/                  Result plots referenced in this README.
context/
  track-a-teammate-contribution/   A teammate's training/pruning code, included for full-system
                        context. Not my work - see the README inside that folder.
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

# ...with the GPU-accelerated preprocessing path
python3 webapp.py --backend onnx --person-only --gpu-preprocess --port 8000

# Per-stage latency breakdown against the real camera
python3 profile_pipeline.py --backend fused --frames 100
```

Pretrained weights aren't included in this repo (binary checkpoints, not mine to redistribute).
