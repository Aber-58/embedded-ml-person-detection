# TinyYOLOv2 on a Jetson Nano

[![CI](https://github.com/Aber-58/embedded-ml-person-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Aber-58/embedded-ml-person-detection/actions/workflows/ci.yml)

Live person detection from a CSI camera on a 2 GB Jetson Nano, built for the Embedded Machine Learning Lab at KIT.

This was a team project. A teammate retrained the network for persons and pruned it; that code is not in this repo.
I did the deployment: BatchNorm fusion, ONNX export, camera pipeline, web dashboard, profiling and the accuracy
measurements.

## Results

At first about 40% of the time per frame went into resizing and normalizing the image on the CPU:

![Time per frame by stage](plots/pipeline_profiling.png)

I moved that to the GPU, which cut the time per frame from 46.2 to 33.0 ms:

| Preprocessing | Time per frame | Frames per second |
|---|---:|---:|
| CPU (OpenCV) | 46.2 ms | 21.6 |
| GPU (PyTorch) | 33.0 ms | 30.3 |

Without camera capture, 8.58M parameters, ONNX Runtime. I did not check whether the slightly different resizing on the
GPU changes the accuracy.

ONNX Runtime was 13 to 35% faster than PyTorch with fused BatchNorm. Fusion alone made no clear difference:

![Frames per second by backend](plots/fps_backend_comparison.png)

Pruning from 13.74M to 7.09M parameters cut the inference time by 30% in ONNX Runtime at nearly the same average
precision (300 images of the VOC test split):

![Inference time and accuracy of the pruned models](plots/pruning_tradeoff.png)

## What went wrong

- **The retrained model detected nothing.** The person filter looked for VOC class 14, but a model with one class only
  outputs class 0.
- **BatchNorm fusion looked 4x faster.** The backend measured first also paid for starting CUDA. With a warmup the
  difference almost disappeared.
- **GPU preprocessing looked too fast.** The timer stopped before the GPU was done. This is fixed in
  `profile_pipeline.py`, but not measured again on the board, so only the total per frame is listed above.
- **The GPU ran below its rated clock** even in the highest power mode, until I ran `jetson_clocks`. The
  backend comparison above was measured with it.

## Code

| Path | Content |
|---|---|
| `webapp.py`, `dashboard.html` | live dashboard with backend switch and confidence slider |
| `profile_pipeline.py` | time per stage with the camera |
| `eval_checkpoints.py` | average precision of checkpoints |
| `utils/live_pipeline.py` | preprocessing, detection, drawing |
| `utils/bn_fusion.py`, `utils/onnx_export.py` | BatchNorm fusion, ONNX export |
| `utils/model_utils.py` | loads pruned checkpoints by reading the layer widths from the file |
| `utils/pruning.py` | simple channel pruning, used to test the pipeline before the trained models were ready |
| `tinyyolov2.py` | course model, extended to other layer widths |
| `utils/{ap,camera,dataloader,loss,viz,yolo}.py` | from the course |

## Running it

The dashboard needs a Jetson with a CSI camera and `jetcam`. Trained weights are not included.

```bash
pip install -r requirements.txt
python3 webapp.py --backend onnx --gpu-preprocess --port 8000
```

The tests run on any computer, with random weights:

```bash
pip install pytest onnxscript
pytest -q
```

## License

MIT for my own files. The course files and `tinyyolov2.py` are excluded, see [LICENSE](LICENSE).
