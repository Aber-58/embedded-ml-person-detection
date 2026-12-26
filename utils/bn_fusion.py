import re
from collections import OrderedDict
from typing import Tuple

import torch

from tinyyolov2 import TinyYoloV2Fused
from utils.model_utils import parse_state_dict_architecture, safe_load_state_dict


def fuse_conv_bn_weights(
    conv_w: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_var: torch.Tensor,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold a BatchNorm layer (running statistics) into the convolution before it.

    scale  = bn_w / sqrt(bn_var + eps)
    weight = conv_w * scale
    bias   = bn_b - bn_mean * scale
    """
    scale = bn_w / torch.sqrt(bn_var + eps)
    fused_weight = conv_w * scale.view(-1, 1, 1, 1)
    fused_bias = bn_b - bn_mean * scale
    return fused_weight, fused_bias


def fuse_state_dict(state_dict: dict, eps: float = 1e-5) -> "OrderedDict[str, torch.Tensor]":
    """Fuse every conv/bn pair in a state dict. Works for pruned checkpoints too."""
    bn_layers = sorted(
        int(m.group(1)) for k in state_dict for m in [re.match(r"^bn(\d+)\.weight$", k)] if m
    )

    fused = OrderedDict()
    if "anchors" in state_dict:
        fused["anchors"] = state_dict["anchors"].clone()

    conv_indices = sorted(
        int(m.group(1)) for k in state_dict for m in [re.match(r"^conv(\d+)\.weight$", k)] if m
    )

    for n in conv_indices:
        conv_w = state_dict[f"conv{n}.weight"]

        if n in bn_layers:
            fused_w, fused_b = fuse_conv_bn_weights(
                conv_w,
                state_dict[f"bn{n}.weight"],
                state_dict[f"bn{n}.bias"],
                state_dict[f"bn{n}.running_mean"],
                state_dict[f"bn{n}.running_var"],
                eps=eps,
            )
        else:
            fused_w = conv_w.clone()
            fused_b = state_dict[f"conv{n}.bias"].clone()

        fused[f"conv{n}.weight"] = fused_w
        fused[f"conv{n}.bias"] = fused_b

    return fused


def fuse_model(model: torch.nn.Module, eps: float = 1e-5) -> TinyYoloV2Fused:
    """Return a TinyYoloV2Fused with the fused weights. `model` has to be in eval mode."""
    fused_state_dict = fuse_state_dict(model.state_dict(), eps=eps)
    arch = parse_state_dict_architecture(fused_state_dict)

    fused_model = TinyYoloV2Fused(num_classes=arch.num_classes, channels=arch.channels)
    safe_load_state_dict(fused_model, fused_state_dict)
    fused_model.eval()
    return fused_model
