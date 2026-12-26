import json
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import onnxruntime

from tinyyolov2 import decode_yolo


class ONNXExportWrapper(nn.Module):
    """Fixes yolo=False, so that only the raw network output is exported."""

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
    """Export the network without the YOLO decode step.

    Anchors and class count go to <onnx_path>.meta.json. ONNXYoloDetector decodes with the
    same decode_yolo() as the torch model.
    """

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


# In order of preference. Providers missing from the onnxruntime build are skipped.
_PREFERRED_PROVIDERS = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]


class ONNXYoloDetector:
    """Runs an exported model. Called like TinyYoloV2 and returns the same format."""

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
        # session.run() takes numpy arrays, so a CUDA tensor is copied to the CPU here.
        raw = self.session.run(None, {self.input_name: x.cpu().numpy()})[0]
        raw = torch.from_numpy(raw)
        if yolo:
            return decode_yolo(raw, self.anchors)
        return raw
