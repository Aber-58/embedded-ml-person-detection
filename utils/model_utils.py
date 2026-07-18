from dataclasses import dataclass
from typing import List, Union
import os

import torch

from tinyyolov2 import TinyYoloV2, TinyYoloV2Fused


@dataclass
class ArchInfo:
    channels: List[int]
    num_classes: int
    num_anchors: int
    has_bn: bool


def parse_state_dict_architecture(state_dict: dict) -> ArchInfo:
    """Derive the TinyYoloV2 architecture (channel widths, num_classes, ...) purely from the
    tensor shapes/keys present in a state_dict, so it works regardless of pruning."""

    channels = []
    for n in range(1, 9):
        key = f"conv{n}.weight"
        if key not in state_dict:
            raise ValueError(f"state_dict is missing required key '{key}'")
        channels.append(state_dict[key].shape[0])

    has_bn = "bn1.weight" in state_dict

    if "anchors" in state_dict:
        num_anchors = state_dict["anchors"].shape[0]
    else:
        print("Warning: state_dict has no 'anchors' key, falling back to num_anchors=5")
        num_anchors = 5

    conv9_out = state_dict["conv9.weight"].shape[0]
    conv9_in = state_dict["conv9.weight"].shape[1]
    if conv9_in != channels[7]:
        raise ValueError(
            f"conv9.weight in_channels ({conv9_in}) does not match conv8 out_channels "
            f"({channels[7]}) - state_dict looks inconsistent/corrupt"
        )
    if conv9_out % num_anchors != 0:
        raise ValueError(
            f"conv9.weight out_channels ({conv9_out}) is not divisible by num_anchors "
            f"({num_anchors})"
        )
    num_classes = conv9_out // num_anchors - 5

    return ArchInfo(channels=channels, num_classes=num_classes, num_anchors=num_anchors, has_bn=has_bn)


def safe_load_state_dict(model: torch.nn.Module, state_dict: dict) -> None:
    """load_state_dict wrapper that only tolerates a missing 'num_batches_tracked' buffer and
    raises a descriptive error for any other missing/unexpected key."""

    result = model.load_state_dict(state_dict, strict=False)

    unexpected = list(result.unexpected_keys)
    missing = [k for k in result.missing_keys if not k.endswith("num_batches_tracked")]

    if missing or unexpected:
        raise RuntimeError(
            "state_dict does not match the constructed model.\n"
            f"  missing keys:    {missing}\n"
            f"  unexpected keys: {unexpected}"
        )


def load_any_model(source: Union[str, "os.PathLike[str]", dict], device: str = "cpu") -> torch.nn.Module:
    """Load a TinyYoloV2/TinyYoloV2Fused model from any compatible state_dict (original,
    person-only finetuned, pruned, or BN-fused), inferring the architecture from the checkpoint
    itself instead of hardcoding channel widths."""

    if isinstance(source, dict):
        state_dict = source
    else:
        state_dict = torch.load(source, map_location=device)

    if "state_dict" in state_dict and "conv1.weight" not in state_dict:
        state_dict = state_dict["state_dict"]

    arch = parse_state_dict_architecture(state_dict)

    if arch.has_bn:
        model = TinyYoloV2(num_classes=arch.num_classes, channels=arch.channels)
    else:
        model = TinyYoloV2Fused(num_classes=arch.num_classes, channels=arch.channels)

    safe_load_state_dict(model, state_dict)
    model.to(device)
    model.eval()
    return model
