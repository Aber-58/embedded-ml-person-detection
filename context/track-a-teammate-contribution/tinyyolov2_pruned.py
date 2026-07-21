"""TinyYoloV2 with configurable channel counts for conv1..conv8."""
import torch, torch.nn as nn, torch.nn.functional as F

class TinyYoloV2Pruned(nn.Module):
    def __init__(self,
                 channels=(16, 32, 64, 128, 256, 512, 1024, 1024),
                 num_classes=1):
        super().__init__()
        anchors = ((1.08, 1.19), (3.42, 4.41), (6.63, 11.38),
                   (9.42, 5.11), (16.62, 10.52))
        self.register_buffer("anchors", torch.tensor(anchors))
        self.num_classes = num_classes
        self.channels = tuple(channels)
        self.pad = nn.ReflectionPad2d((0, 1, 0, 1))
        prev = 3
        for i, c in enumerate(channels, start=1):
            setattr(self, f"conv{i}", nn.Conv2d(prev, c, 3, 1, 1, bias=False))
            setattr(self, f"bn{i}",   nn.BatchNorm2d(c))
            prev = c
        self.conv9 = nn.Conv2d(prev, len(anchors) * (5 + num_classes), 1, 1, 0)

    def _block(self, x, i, pool_kind):
        x = getattr(self, f"conv{i}")(x)
        x = getattr(self, f"bn{i}")(x)
        if pool_kind == "pool2":
            x = F.max_pool2d(x, 2, 2)
        elif pool_kind == "pool_pad":
            x = self.pad(x)
            x = F.max_pool2d(x, 2, 1)
        return F.leaky_relu(x, 0.1, inplace=True)

    def forward(self, x, yolo=True):
        x = self._block(x, 1, "pool2")
        x = self._block(x, 2, "pool2")
        x = self._block(x, 3, "pool2")
        x = self._block(x, 4, "pool2")
        x = self._block(x, 5, "pool2")
        x = self._block(x, 6, "pool_pad")
        x = self._block(x, 7, None)
        x = self._block(x, 8, None)
        x = self.conv9(x)
        if yolo:
            nB, _, nH, nW = x.shape
            x = x.view(nB, self.anchors.shape[0], -1, nH, nW).permute(0, 1, 3, 4, 2)
            a = self.anchors.to(dtype=x.dtype, device=x.device)
            ry, rx = torch.meshgrid(
                torch.arange(nH, dtype=x.dtype, device=x.device),
                torch.arange(nW, dtype=x.dtype, device=x.device))
            ax, ay = a[:, 0], a[:, 1]
            x = torch.cat([
                (x[..., 0:1].sigmoid() + rx[None, None, :, :, None]) / nW,
                (x[..., 1:2].sigmoid() + ry[None, None, :, :, None]) / nH,
                (x[..., 2:3].exp() * ax[None, :, None, None, None]) / nW,
                (x[..., 3:4].exp() * ay[None, :, None, None, None]) / nH,
                 x[..., 4:5].sigmoid(),
                 x[..., 5:].softmax(-1)], -1)
        return x