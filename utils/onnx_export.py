import json
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import onnxruntime

from tinyyolov2 import decode_yolo


class ONNXExportWrapper(nn.Module):
    """Wraps a TinyYoloV2/TinyYoloV2Fused model to trace a fixed no-kwargs forward
    (raw conv9 output, yolo=False) for torch.onnx.export."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x, yolo=False)


def export_to_onnx(
    model: nn.Module,
    onnx_path: str,
    input_size=(1, 3, 320, 320),
    opset_version: int = 12,
) -> None:
    """Export the raw (undecoded) conv backbone of `model` to ONNX, plus a sidecar
    '<onnx_path>.meta.json' with anchors/num_classes/channels, since the yolo-decode step
    (meshgrid-based) is intentionally NOT part of the exported graph - it's redone by
    ONNXYoloDetector via the shared `decode_yolo` function, so the ONNX and torch paths can
    never numerically diverge."""

    model.eval()
    dummy = torch.randn(*input_size)

    torch.onnx.export(
        ONNXExportWrapper(model),
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["raw_output"],
        dynamic_axes={"input": {0: "batch"}, "raw_output": {0: "batch"}},
        opset_version=opset_version,
    )

    meta = {
        "anchors": model.anchors.tolist(),
        "num_classes": model.num_classes,
    }
    with open(onnx_path + ".meta.json", "w") as fd:
        json.dump(meta, fd)


# Preference order when the caller doesn't pin a provider: TensorRT (fastest on Jetson,
# fuses/quantizes the graph for the GPU) > plain CUDA > CPU fallback. Only providers actually
# built into this onnxruntime install are used - on a CPU-only onnxruntime build (e.g. a dev
# machine without onnxruntime-gpu) this silently reduces to ["CPUExecutionProvider"], same as
# before.
_PREFERRED_PROVIDERS = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]


class ONNXYoloDetector:
    """onnxruntime-based drop-in replacement for a TinyYoloV2 torch model.

    ONNXYoloDetector(x) and TinyYoloV2Fused(x) (default yolo=True) return the same shape/
    semantics, so filter_boxes/nms work unchanged regardless of which backend is used.
    """

    def __init__(self, onnx_path: str, providers: Optional[list] = None):
        meta_path = onnx_path + ".meta.json"
        with open(meta_path, "r") as fd:
            meta = json.load(fd)

        self.anchors = torch.tensor(meta["anchors"])
        self.num_classes = meta["num_classes"]

        if providers is None:
            available = onnxruntime.get_available_providers()
            providers = [p for p in _PREFERRED_PROVIDERS if p in available] or ["CPUExecutionProvider"]

        self.session = onnxruntime.InferenceSession(onnx_path, providers=providers)
        self.providers = providers
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, x: torch.Tensor, yolo: bool = True) -> torch.Tensor:
        # onnxruntime's Python API only accepts host (numpy) arrays - x may already be a CUDA
        # tensor (e.g. when the caller used letterbox_and_preprocess_gpu()), so bring it back
        # first; a no-op .cpu() if x was already on the host, as before this change.
        raw = self.session.run(None, {self.input_name: x.cpu().numpy()})[0]
        raw = torch.from_numpy(raw)
        if yolo:
            return decode_yolo(raw, self.anchors)
        return raw
