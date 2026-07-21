import time, torch

@torch.no_grad()
def benchmark_fps(net, device="cuda", input_size=(1, 3, 320, 320),
                  warmup=20, runs=100, yolo=True):
    net = net.to(device).eval()
    x = torch.randn(*input_size, device=device)
    for _ in range(warmup):
        _ = net(x, yolo=yolo)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = net(x, yolo=yolo)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"ms_per_frame": 1000 * dt / runs,
            "fps": runs / dt,
            "runs": runs}

def count_params(net):
    return sum(p.numel() for p in net.parameters())

def count_trainable_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)