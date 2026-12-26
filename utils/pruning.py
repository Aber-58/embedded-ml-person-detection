"""Structured pruning for TinyYoloV2: removes whole channels.

The network has no skip connections, so each conv only depends on the channels kept in the one
before. Setting single weights to zero would not make a dense convolution faster.
"""
import torch

from tinyyolov2 import TinyYoloV2


def _channel_importance(conv_weight: torch.Tensor) -> torch.Tensor:
    """L1 norm of each output channel (Li et al., Pruning Filters for Efficient ConvNets)."""
    return conv_weight.detach().abs().sum(dim=(1, 2, 3))


def _keep_indices(importance: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """Indices of the most important channels, in their original order."""
    num_keep = max(1, int(round(len(importance) * keep_ratio)))
    keep = torch.topk(importance, num_keep).indices
    return keep.sort().values


def prune_tinyyolov2(model: TinyYoloV2, keep_ratios) -> TinyYoloV2:
    """Return a smaller model. `keep_ratios` is one value for conv1 to conv8, or eight values.

    Prune before BatchNorm fusion. conv9 keeps its outputs, they are fixed by the YOLO head.
    """
    if isinstance(keep_ratios, (int, float)):
        keep_ratios = [keep_ratios] * 8
    assert len(keep_ratios) == 8, "need one keep_ratio per conv1..conv8"

    keep_idx = []
    new_channels = []
    for i in range(1, 9):
        conv = getattr(model, f"conv{i}")
        importance = _channel_importance(conv.weight)
        idx = _keep_indices(importance, keep_ratios[i - 1])
        keep_idx.append(idx)
        new_channels.append(len(idx))

    pruned = TinyYoloV2(num_classes=model.num_classes, channels=new_channels,
                         batch_norm=model.batch_norm)

    in_idx = None  # conv1 keeps its 3 input channels
    for i in range(1, 9):
        old_conv = getattr(model, f"conv{i}")
        new_conv = getattr(pruned, f"conv{i}")
        out_idx = keep_idx[i - 1]

        w = old_conv.weight.detach()[out_idx]
        if in_idx is not None:
            w = w[:, in_idx]
        new_conv.weight.data.copy_(w)
        if old_conv.bias is not None:
            new_conv.bias.data.copy_(old_conv.bias.detach()[out_idx])

        if model.batch_norm:
            old_bn = getattr(model, f"bn{i}")
            new_bn = getattr(pruned, f"bn{i}")
            new_bn.weight.data.copy_(old_bn.weight.detach()[out_idx])
            new_bn.bias.data.copy_(old_bn.bias.detach()[out_idx])
            new_bn.running_mean.data.copy_(old_bn.running_mean.detach()[out_idx])
            new_bn.running_var.data.copy_(old_bn.running_var.detach()[out_idx])

        in_idx = out_idx

    pruned.conv9.weight.data.copy_(model.conv9.weight.detach()[:, in_idx])
    pruned.conv9.bias.data.copy_(model.conv9.bias.detach())

    return pruned
