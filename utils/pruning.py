"""Structured channel pruning for TinyYoloV2.

TinyYoloV2 is a plain sequential stack (conv1..conv8, each optionally followed by its own
BatchNorm, then conv9 as the fixed-size YOLO head) with no skip connections - every conv's
input channels are exactly the previous conv's output channels. That makes structured pruning
(removing whole output channels, not just zeroing individual weights) straightforward: build a
smaller TinyYoloV2 via its existing `channels=` constructor argument, then copy over the
highest-importance channel slices from the original model so the smaller network starts from
good (not random) weights - finetuning afterwards only has to compensate for the removed
capacity, not relearn from scratch.

Unstructured pruning (zeroing individual weights while keeping tensor shapes the same) is
deliberately not used here: without specialized sparse-tensor kernels (which neither plain
PyTorch eager mode nor onnxruntime's CPU/CUDA providers have for this use case), a sparse
weight tensor runs through the exact same dense matmul/conv kernels at the exact same speed -
zeroing weights alone would not gain any FPS at all, only actual channel removal reduces FLOPs.
"""
import torch

from tinyyolov2 import TinyYoloV2


def _channel_importance(conv_weight: torch.Tensor) -> torch.Tensor:
    """L1-norm of each output channel's filter weights - the standard 'small magnitude = least
    important' criterion for structured filter pruning (Li et al., 'Pruning Filters for
    Efficient ConvNets')."""
    return conv_weight.detach().abs().sum(dim=(1, 2, 3))


def _keep_indices(importance: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """Indices of the top `keep_ratio` fraction of channels by importance, sorted ascending so
    the pruned model's channel order matches the original's relative order (not required for
    correctness, just keeps things easier to reason about/debug)."""
    num_keep = max(1, int(round(len(importance) * keep_ratio)))
    keep = torch.topk(importance, num_keep).indices
    return keep.sort().values


def prune_tinyyolov2(model: TinyYoloV2, keep_ratios) -> TinyYoloV2:
    """Return a new, smaller TinyYoloV2 with conv1..conv8's output channels pruned down to
    `keep_ratios` (a single float applied to all 8 layers, or a list of 8 per-layer floats -
    later layers often tolerate more aggressive pruning than early ones, which mostly still
    need to encode general low-level features used throughout the network).

    conv9 (the YOLO head) keeps its output channel count fixed - num_anchors*(5+num_classes)
    is an architectural constant, not something to prune - only its input channels shrink to
    match conv8's new width.

    Works on either a `batch_norm=True` or a fused (`batch_norm=False`) model; prune BEFORE
    BN-fusion though - Track B's bn_fusion.py is meant to run on whatever the final pruned
    architecture ends up being, not the other way around."""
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

    in_idx = None  # None => keep all input channels (conv1's input is the fixed 3-channel image)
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
