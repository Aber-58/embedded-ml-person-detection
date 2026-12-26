# TinyYOLOv2 on a Jetson Nano

[![CI](https://github.com/Aber-58/embedded-ml-person-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Aber-58/embedded-ml-person-detection/actions/workflows/ci.yml)

Runs a TinyYOLOv2 person detector live from a CSI camera on a 2 GB Jetson Nano. Built for the *Embedded Machine
Learning Lab* at KIT.

**This was a team project.** A teammate did the person-only retraining and the pruning
([`context/track-a-teammate-contribution/`](context/track-a-teammate-contribution/)). The deployment is my part:
loading, BatchNorm fusion, ONNX export, the camera pipeline, profiling and the accuracy measurements. Some helper
files come from the course (see [Repository layout](#repository-layout)).

## Results

Profiling showed that the model was not the only bottleneck. Resizing and normalizing the image on the CPU took 18 to
21 ms per frame, 33 to 43% of the processing time:

![Time per frame by stage](plots/pipeline_profiling.png)

I moved these steps to the GPU. The time per frame fell from 46.2 to 33.0 ms (-29%):

| Preprocessing | Time per frame | Frames per second |
|---|---:|---:|
| CPU (`cv2`) | 46.2 ms | 21.6 |
| GPU (Torch/CUDA, `--gpu-preprocess`) | 33.0 ms | 30.3 |

Both rows exclude camera capture and use the 8.58M checkpoint with ONNX Runtime. I did not check whether the
slightly different resizing on the GPU changes the accuracy.

**Camera pipeline by backend** (capture, preprocess, inference, NMS, drawing; before the GPU preprocessing;
`jetson_clocks` active):

![Frames per second by backend](plots/fps_backend_comparison.png)

| Checkpoint | BN | Fused | ONNX Runtime |
|---|---:|---:|---:|
| Original, unpruned (15.76M params) | 13.2 fps | 13.3 fps | 17.9 fps |
| Pruned to 8.58M params (best accuracy of the pruning run) | 17.9 fps | 17.4 fps | 19.8 fps |
| Pruned to 7.09M params (fastest, ~1% less accurate) | 17.8 fps | 18.6 fps | 21.1 fps |

ONNX Runtime was 35%, 14% and 13% faster than the fused PyTorch model. BatchNorm fusion alone made no clear
difference.

**Model only** (no camera, preprocessing or NMS):

| Params | Torch (fused) | ONNX Runtime |
|---:|---:|---:|
| 13.74M | 23.0 fps | 34.1 fps |
| 11.89M | 25.6 fps | 37.5 fps |
| 10.17M | 28.5 fps | 40.5 fps |
| 8.58M | 32.1 fps | 44.4 fps |
| 7.09M | 35.4 fps | 48.7 fps |

From 13.74M to 7.09M parameters (-48%) the accuracy stays almost flat, and the inference time falls by 35% in
PyTorch and 30% in ONNX Runtime. Average precision was measured on 300 images of the VOC test split.

![Inference time and accuracy of the pruned models](plots/pruning_tradeoff.png)

## How it works

- **Loads any checkpoint width.** Channel widths, class count, anchors and BatchNorm are read from the tensor shapes
  in the state dict, so pruned checkpoints load without code changes.
- **BatchNorm fusion** into the preceding convolutions. The output differs from the unfused model by less than 3e-5,
  checked on several pruned checkpoints.
- **ONNX export** with `onnxruntime`, which picks TensorRT, CUDA or CPU, whichever is available first. The YOLO decode
  step stays outside the graph, and both backends call the same `decode_yolo()`.
- **Live view** in a Jupyter widget or a web dashboard with a switch for the backend and a confidence slider. The
  dashboard uses only `http.server` from the standard library, because new packages could have broken the shared,
  version-pinned container.
- **Profiling** per stage (preprocess, transfer, inference, NMS) with CUDA synchronization.
- **Structured pruning utility** that removes whole channels. I used it to create test checkpoints before the trained
  ones were ready.

## Problems along the way

- **Retrained checkpoints detected nothing.** The person filter looked for VOC class index 14, but a model retrained to
  one class only outputs index 0. The filter now applies only to models with more than one class.
- **A person was labeled "aeroplane".** Same cause: index 0 of the VOC list is "aeroplane".
- **"Could not read image from camera"** had several causes: the 500 MB memory limit of the container with several
  models loaded; a static TLS error when GStreamer loaded after PyTorch, fixed with `LD_PRELOAD`; and later a leftover
  process that still held `/dev/video0`.
- **The GPU ran below its rated clock** although the power mode was set to maximum. `jetson_clocks` fixes it and has to be
  run after every reboot.
- **A wrong 4x speedup.** My first comparison showed BatchNorm fusion as about 4x faster. The backend measured first in a
  process pays CUDA's one-time startup cost. With a warmup the difference almost disappeared.
- **Timing.** An earlier version of this README said that GPU preprocessing takes 2.5 ms. The timer stopped before
  the GPU had finished, so part of that work was counted as inference. The total per frame is not affected.
  `profile_pipeline.py` now waits for the GPU. I have not repeated the measurement on the board yet.
- **A training log did not match the delivered checkpoints**, because a later run had overwritten the files. Since then
  I measured the accuracy of every checkpoint myself with `eval_checkpoints.py`.

## Repository layout

| Path | Content |
|---|---|
| `tinyyolov2.py` | the course model, extended to arbitrary channel widths, `decode_yolo()`, fused variant |
| `utils/model_utils.py` | reads the architecture from the state dict |
| `utils/bn_fusion.py`, `utils/onnx_export.py` | fusion and ONNX export |
| `utils/live_pipeline.py` | preprocessing, detection, drawing, timing per stage |
| `utils/pruning.py` | structured pruning |
| `webapp.py`, `dashboard.html` | web dashboard |
| `profile_pipeline.py` | latency per stage with a real camera |
| `eval_checkpoints.py` | accuracy of all checkpoints with one method |
| `tests/` | tests that run on a CPU with random weights |
| `utils/viz.py`, `yolo.py`, `camera.py`, `ap.py`, `loss.py`, `dataloader.py` | **provided by the course, not my work** |
| `context/track-a-teammate-contribution/` | **a teammate's training and pruning code, not my work** |

## Tests

```bash
pip install pytest onnxscript
pytest -q
```

They check BatchNorm fusion, ONNX export, loading of pruned models, the mapping of boxes back to the camera frame, and
the class filter bug described above. They do not measure speed and do not need a Jetson.

## Running it

Needs PyTorch, torchvision, OpenCV, ONNX and onnxruntime (`requirements.txt`). The camera parts also need `jetcam` and a
CSI camera on a Jetson. The rest runs wherever PyTorch does. Trained weights are not included.

```bash
pip install -r requirements.txt

# Live dashboard (on the Jetson, with a camera)
python3 webapp.py --backend fused --person-only --port 8000

# With GPU preprocessing
python3 webapp.py --backend onnx --person-only --gpu-preprocess --port 8000

# Latency per stage
python3 profile_pipeline.py --backend fused --frames 100
```

## License

My own files are under the MIT license. The course files, `tinyyolov2.py` and the teammate's code are not. The list is
in [LICENSE](LICENSE).
