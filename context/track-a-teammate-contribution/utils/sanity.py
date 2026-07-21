import torch
from utils.loss import YoloLoss
from utils.viz import display_result

def overfit_one_batch(net, loader, device, steps=200, lr=1e-3, verbose=True):
    """Should drive the loss near zero if the pipeline is correct."""
    net = net.to(device).train()
    criterion = YoloLoss(anchors=net.anchors, coord_prefill=0).to(device)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, net.parameters()), lr=lr)
    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)
    losses = []
    for step in range(steps):
        optimizer.zero_grad()
        out = net(x, yolo=False)
        loss, _ = criterion(out, y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        if verbose and step % 20 == 0:
            print(f"step {step:03d}  loss={losses[-1]:.4f}")
    return losses

def visualize_batch(loader, num_images=4, prefix="aug"):
    """Draw ground-truth boxes on a few images from the loader."""
    x, y = next(iter(loader))
    for i in range(min(num_images, x.size(0))):
        display_result(x[i:i+1].cpu(), [], y[i:i+1].cpu(),
                       file_path=f"{prefix}_{i}.png")