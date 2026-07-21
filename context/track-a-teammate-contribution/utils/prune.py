"""Structured channel pruning by BN gamma magnitude."""
import os, torch
from tinyyolov2_pruned import TinyYoloV2Pruned

LAYERS = list(range(1, 9))     # conv1..conv8
MIN_CHANNELS = 8               # per-layer floor

def bn_gamma_scores(net):
    return {i: getattr(net, f"bn{i}").weight.detach().abs().cpu()
            for i in LAYERS}

def select_channels_uniform(net, prune_ratio):
    """Prune the same fraction from each layer."""
    scores = bn_gamma_scores(net)
    keep = {}
    for i in LAYERS:
        s = scores[i]; n = s.numel()
        n_keep = max(MIN_CHANNELS, int(round(n * (1 - prune_ratio))))
        _, idx = torch.topk(s, n_keep, largest=True)
        keep[i] = torch.sort(idx).values
    return keep

def select_channels_global(net, prune_ratio):
    """Global threshold across all conv1..conv8 gammas."""
    scores = bn_gamma_scores(net)
    all_s = torch.cat([scores[i] for i in LAYERS])
    n_total = all_s.numel()
    n_prune = int(round(n_total * prune_ratio))
    if n_prune <= 0:
        return {i: torch.arange(scores[i].numel()) for i in LAYERS}
    thr, _ = torch.kthvalue(all_s, n_prune)
    keep = {}
    for i in LAYERS:
        s = scores[i]
        idx = torch.nonzero(s > thr).flatten()
        if idx.numel() < MIN_CHANNELS:
            _, top = torch.topk(s, MIN_CHANNELS, largest=True)
            idx = torch.sort(top).values
        keep[i] = idx
    return keep

def build_pruned_model(net_orig, keep, num_classes=None):
    """Rebuild a pruned model and copy weights along the channel dependency chain."""
    if num_classes is None:
        num_classes = getattr(net_orig, "num_classes", 1)
    channels = tuple(keep[i].numel() for i in LAYERS)
    pruned = TinyYoloV2Pruned(channels=channels, num_classes=num_classes)

    prev = torch.arange(3)  # RGB input
    for i in LAYERS:
        cs = getattr(net_orig, f"conv{i}"); bs = getattr(net_orig, f"bn{i}")
        cd = getattr(pruned,   f"conv{i}"); bd = getattr(pruned,   f"bn{i}")
        cur = keep[i]
        cd.weight.data.copy_(cs.weight.data[cur][:, prev, :, :])
        if cs.bias is not None:
            cd.bias.data.copy_(cs.bias.data[cur])
        bd.weight.data.copy_(bs.weight.data[cur])
        bd.bias.data.copy_(bs.bias.data[cur])
        bd.running_mean.data.copy_(bs.running_mean.data[cur])
        bd.running_var.data.copy_(bs.running_var.data[cur])
        bd.num_batches_tracked.data.copy_(bs.num_batches_tracked.data)
        prev = cur

    pruned.conv9.weight.data.copy_(net_orig.conv9.weight.data[:, prev, :, :])
    if net_orig.conv9.bias is not None:
        pruned.conv9.bias.data.copy_(net_orig.conv9.bias.data)
    return pruned

def prune_once(net_orig, prune_ratio, mode="global", num_classes=None):
    """Score → select → rebuild in one call."""
    if mode == "global":
        keep = select_channels_global(net_orig, prune_ratio)
    else:
        keep = select_channels_uniform(net_orig, prune_ratio)
    return build_pruned_model(net_orig, keep, num_classes=num_classes)

# ---- save / load with channel config ----
def save_pruned(model, path):
    torch.save({"channels": model.channels,
                "num_classes": model.num_classes,
                "state_dict": model.state_dict()}, path)

def load_pruned(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    m = TinyYoloV2Pruned(channels=ck["channels"], num_classes=ck["num_classes"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device)

# ---- iterative workflow ----
def iterative_prune(net, loader_train, loader_test, device,
                    step_ratios=(0.15, 0.15, 0.15, 0.15, 0.15),
                    retrain_epochs=4, retrain_lr=1e-4,
                    save_dir="checkpoints/pruned", mode="global"):
    """Iterative structured pruning + retraining. Returns list of result dicts."""
    from utils.train_utils import train_yolo, evaluate_ap
    from utils.bench import benchmark_fps, count_params
    os.makedirs(save_dir, exist_ok=True)

    results = []
    cur = net.to(device)
    ap0, _, _ = evaluate_ap(cur, loader_test, device)
    fps0 = benchmark_fps(cur, device)
    results.append({"stage": "baseline",
                    "channels": tuple(getattr(cur, "channels",
                                              (16,32,64,128,256,512,1024,1024))),
                    "ap": ap0, **fps0, "params": count_params(cur)})
    print(f"[baseline] AP={ap0:.4f}  {fps0['ms_per_frame']:.2f} ms  "
          f"{results[-1]['params']/1e6:.2f} M")

    for k, r in enumerate(step_ratios):
        pr = prune_once(cur, r, mode=mode).to(device)
        ap_bft, _, _ = evaluate_ap(pr, loader_test, device)
        print(f"\n[step {k+1}] pruned r={r:.2f}  channels={pr.channels}  "
              f"AP-before-FT={ap_bft:.4f}")

        sd_path  = f"{save_dir}/pruned_step{k+1}_sd.pt"
        pkg_path = f"{save_dir}/pruned_step{k+1}.pt"
        train_yolo(pr, loader_train, loader_test, device,
                   num_epochs=retrain_epochs, lr=retrain_lr,
                   save_path=sd_path, coord_prefill=0, verbose=True, bn_l1=1e-5)
        pr.load_state_dict(torch.load(sd_path))
        save_pruned(pr, pkg_path)

        ap_aft, _, _ = evaluate_ap(pr, loader_test, device)
        fps = benchmark_fps(pr, device)
        results.append({"stage": f"step{k+1}",
                        "channels": pr.channels,
                        "ap_before_ft": ap_bft,
                        "ap": ap_aft, **fps,
                        "params": count_params(pr),
                        "path": pkg_path})
        print(f"[step {k+1}] AP-after-FT={ap_aft:.4f}  "
              f"{fps['ms_per_frame']:.2f} ms  "
              f"{results[-1]['params']/1e6:.2f} M")
        cur = pr
    return results