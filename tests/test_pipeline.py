"""CPU tests with random weights. They need neither a Jetson nor trained checkpoints."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tinyyolov2 import TinyYoloV2
from utils.bn_fusion import fuse_model
from utils.live_pipeline import (letterbox_and_preprocess_gpu, letterbox_frame, preprocess_frame,
                                 run_detection, unletterbox_boxes)
from utils.model_utils import load_any_model
from utils.onnx_export import ONNXYoloDetector, export_to_onnx
from utils.pruning import prune_tinyyolov2

CHANNELS = (4, 6, 8, 10, 12, 14, 16, 18)


@pytest.fixture
def model():
    torch.manual_seed(0)
    net = TinyYoloV2(num_classes=1, channels=CHANNELS)
    net.train()
    with torch.no_grad():
        for _ in range(3):  # gives BatchNorm running statistics other than 0 and 1
            net(torch.rand(2, 3, 64, 64))
    return net.eval()


@pytest.fixture
def image():
    return torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(1))


def test_fusion_keeps_the_output(model, image):
    fused = fuse_model(model)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.modules())
    with torch.no_grad():
        torch.testing.assert_close(fused(image), model(image), atol=3e-5, rtol=1e-4)


def test_onnx_matches_torch(model, image, tmp_path):
    fused = fuse_model(model)
    path = str(tmp_path / "model.onnx")
    export_to_onnx(fused, path, input_size=(1, 3, 64, 64))
    with torch.no_grad():
        torch.testing.assert_close(ONNXYoloDetector(path)(image), fused(image), atol=1e-4, rtol=1e-3)


def test_pruned_checkpoint_loads_without_code_changes(model, image):
    pruned = prune_tinyyolov2(model, 0.5)
    loaded = load_any_model(pruned.state_dict())
    assert [getattr(loaded, f"conv{i}").out_channels for i in range(1, 9)] == [c // 2 for c in CHANNELS]
    assert loaded.num_classes == 1
    with torch.no_grad():
        torch.testing.assert_close(loaded(image), pruned.eval()(image))


@pytest.mark.parametrize("height,width", [(360, 640), (640, 360), (320, 320)])
def test_boxes_map_back_to_the_camera_frame(height, width):
    _, transform = letterbox_frame(np.zeros((height, width, 3), dtype=np.uint8), 320)
    pad_x, pad_y, new_w, new_h = transform
    original = torch.tensor([[0.25, 0.60, 0.10, 0.30, 0.9, 0.0]])
    boxed = original.clone()
    boxed[:, 0] = (original[:, 0] * new_w + pad_x) / 320
    boxed[:, 1] = (original[:, 1] * new_h + pad_y) / 320
    boxed[:, 2] = original[:, 2] * new_w / 320
    boxed[:, 3] = original[:, 3] * new_h / 320
    torch.testing.assert_close(unletterbox_boxes(boxed, transform), original)


def test_torch_preprocessing_is_close_to_opencv():
    y, x = np.mgrid[0:360, 0:640]
    frame = np.stack([x * 255 / 639, y * 255 / 359, (x + y) * 255 / 998], axis=-1).astype(np.uint8)
    canvas, transform_cv = letterbox_frame(frame, 320)
    tensor, transform_torch = letterbox_and_preprocess_gpu(frame, 320, "cpu")
    assert transform_cv == transform_torch
    assert (tensor - preprocess_frame(canvas)).abs().max() < 0.02


def test_class_filter_drops_every_box_of_a_one_class_model():
    """The bug from the README: such a model only outputs class 0, VOC "person" is 14."""

    def one_person(_, yolo=True):
        return torch.tensor([0.5, 0.5, 0.2, 0.4, 0.9, 1.0]).view(1, 1, 1, 1, 6)

    assert len(run_detection(one_person, torch.zeros(1), class_filter=None)[0]) == 1
    assert len(run_detection(one_person, torch.zeros(1), class_filter=14)[0]) == 0
