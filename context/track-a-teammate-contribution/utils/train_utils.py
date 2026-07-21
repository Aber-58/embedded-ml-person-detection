"""Training loop and AP evaluation for TinyYoloV2 (person-only)."""
import torch
import tqdm
from utils.loss import YoloLoss
from utils.yolo import nms, filter_boxes
from utils.ap import precision_recall_levels, ap

@torch.no_grad()
def evaluate_ap(net, loader_test, device, num_samples=None,
                conf_threshold=0.0, nms_threshold=0.5):
    """Return AP (float) and (precision_list, recall_list)."""
    was_training = net.training
    net.eval()
    ps, rs = [], []
    for idx, (x, target) in enumerate(loader_test):
        if num_samples is not None and idx >= num_samples:
            break
        x = x.to(device, non_blocking=True)
        out = net(x, yolo=True)
        out = filter_boxes(out, conf_threshold)
        out = nms(out, nms_threshold)
        precision, recall = precision_recall_levels(target[0], out[0].cpu())
        ps.append(precision)
        rs.append(recall)
    if was_training:
        net.train()
    return ap(ps, rs), ps, rs

def freeze_layers(net, layer_ids):
    """Freeze conv{i}/bn{i} for i in layer_ids."""
    for i in layer_ids:
        for name in (f"conv{i}", f"bn{i}"):
            mod = getattr(net, name, None)
            if mod is None:
                continue
            for p in mod.parameters():
                p.requires_grad = False

def unfreeze_all(net):
    for p in net.parameters():
        p.requires_grad = True

def bn_l1_penalty(net):
    return sum(
        getattr(net, f"bn{i}").weight.abs().sum()
        for i in list(range(1, 9)) 
    )

def train_yolo(net, loader_train, loader_test, device,
               num_epochs=15, lr=1e-3, weight_decay=0.0,
               save_path="person_best.pt", eval_every=1,
               num_eval_samples=200, coord_prefill=0,
               use_cosine=False, verbose=True,
               bn_l1=0.0):
    """Standard training loop with per-epoch AP eval and best-checkpoint saving."""
    net = net.to(device)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, net.parameters()),
        lr=lr, weight_decay=weight_decay
    )
    scheduler = None
    if use_cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    criterion = YoloLoss(anchors=net.anchors, coord_prefill=coord_prefill).to(device)
    best_ap = -1.0
    history = {"loss": [], "ap": [], "lr": []}

    for epoch in range(num_epochs):
        net.train()
        total, n = 0.0, 0
        for x, y in tqdm.tqdm(loader_train, desc=f"epoch {epoch}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = net(x, yolo=False)
            loss, _ = criterion(out, y)
            if bn_l1 > 0:
                loss = loss + bn_l1 * bn_l1_penalty(net)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * x.size(0)
            n += x.size(0)
        if scheduler is not None:
            scheduler.step()
        avg_loss = total / max(1, n)
        history["loss"].append(avg_loss)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if (epoch + 1) % eval_every == 0:
            cur_ap, _, _ = evaluate_ap(net, loader_test, device, num_samples=num_eval_samples)
            history["ap"].append(cur_ap)
            if verbose:
                print(f"[ep {epoch:02d}] loss={avg_loss:.4f}  AP={cur_ap:.4f}  lr={history['lr'][-1]:.1e}")
            if cur_ap > best_ap:
                best_ap = cur_ap
                torch.save(net.state_dict(), save_path)
                if verbose:
                    print(f"  ↳ saved to {save_path} (best AP={best_ap:.4f})")
    return history, best_ap