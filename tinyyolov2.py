import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CHANNELS = (16, 32, 64, 128, 256, 512, 1024, 1024)


def decode_yolo(raw: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Decode raw conv9 output (B, nA*(5+C), H, W) into yolo-mode boxes (B, nA, H, W, 5+C)."""
    nB, _, nH, nW = raw.shape
    nA = anchors.shape[0]

    x = raw.view(nB, nA, -1, nH, nW).permute(0, 1, 3, 4, 2)

    anchors = anchors.to(dtype=x.dtype, device=x.device)
    range_y, range_x, = torch.meshgrid(
            torch.arange(nH, dtype=x.dtype, device=x.device),
            torch.arange(nW, dtype=x.dtype, device=x.device)
    )
    anchor_x, anchor_y = anchors[:, 0], anchors[:, 1]

    return torch.cat([
        (x[:, :, :, :, 0:1].sigmoid() + range_x[None, None, :, :, None]) / nW, #x center
        (x[:, :, :, :, 1:2].sigmoid() + range_y[None, None, :, :, None]) / nH, #y center
        (x[:, :, :, :, 2:3].exp() * anchor_x[None, :, None, None, None])/ nW, # Width
        (x[:, :, :, :, 3:4].exp() * anchor_y[None, :, None, None, None]) /nH, # Height
        x[:, :, :, :, 4:5].sigmoid(), #confidence
        x[:, :, :, :, 5:].softmax(-1),], -1)


class TinyYoloV2(nn.Module):

    def __init__(self, num_classes=20, channels=None, batch_norm=True):
        super().__init__()

        anchors = ((1.08, 1.19),
            (3.42, 4.41),
            (6.63, 11.38),
            (9.42, 5.11),
            (16.62, 10.52),)

        channels = list(channels) if channels is not None else list(DEFAULT_CHANNELS)
        assert len(channels) == 8, "TinyYoloV2 expects exactly 8 conv channel widths (conv1..conv8)"

        self.register_buffer("anchors", torch.tensor(anchors))
        self.num_classes = num_classes
        self.batch_norm = batch_norm

        self.pad = nn.ReflectionPad2d((0, 1, 0, 1))

        in_channels = [3] + channels[:-1]
        for i, (c_in, c_out) in enumerate(zip(in_channels, channels), start=1):
            setattr(self, f"conv{i}", nn.Conv2d(c_in, c_out, 3, 1, 1, bias=not batch_norm))
            if batch_norm:
                setattr(self, f"bn{i}", nn.BatchNorm2d(c_out))

        self.conv9 = nn.Conv2d(channels[7], len(anchors) * (5 + num_classes), 1, 1, 0)

    def forward(self, x, yolo=True):

        x = self.conv1(x)
        if self.batch_norm: x = self.bn1(x)
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = F.leaky_relu(x, negative_slope=0.1, inplace=True)

        x = self.conv2(x)
        if self.batch_norm: x = self.bn2(x)
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = F.leaky_relu(x, negative_slope=0.1, inplace=True)

        x = self.conv3(x)
        if self.batch_norm: x = self.bn3(x)
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = F.leaky_relu(x, negative_slope=0.1, inplace=True)

        x = self.conv4(x)
        if self.batch_norm: x = self.bn4(x)
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = F.leaky_relu(x, negative_slope=0.1, inplace=True)

        x = self.conv5(x)
        if self.batch_norm: x = self.bn5(x)
        x = F.max_pool2d(x, kernel_size=2, stride=2)
        x = F.leaky_relu(x, negative_slope=0.1, inplace=True)

        x = self.conv6(x)
        if self.batch_norm: x = self.bn6(x)
        x = self.pad(x)
        x = F.max_pool2d(x, kernel_size=2, stride=1)
        x = F.leaky_relu(x, negative_slope=0.1, inplace=True)

        x = self.conv7(x)
        if self.batch_norm: x = self.bn7(x)
        x = F.leaky_relu(x, negative_slope=0.1, inplace=True)

        x = self.conv8(x)
        if self.batch_norm: x = self.bn8(x)
        x = F.leaky_relu(x, negative_slope=0.1, inplace=True)

        x = self.conv9(x)
        if yolo:
            x = decode_yolo(x, self.anchors)

        return x


class TinyYoloV2Fused(TinyYoloV2):
    """TinyYoloV2 variant without BatchNorm layers, for use with fused conv+bn weights."""

    def __init__(self, num_classes=20, channels=None):
        super().__init__(num_classes=num_classes, channels=channels, batch_norm=False)
