#!/usr/bin/env python3
"""Draws the README charts in plots/ from the numbers measured on the Jetson Nano."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "plots"
BLUE, ORANGE, GRAY, TEXT, MUTED = "#2a6fb0", "#d9822b", "#a3abb3", "#1f2328", "#59636e"

plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False})


def stages():
    """One frame, ONNX Runtime, 8.58M parameters, CPU preprocessing."""
    parts = [("Preprocessing", 20.7, ORANGE), ("Inference", 26.4, BLUE), ("NMS and drawing", 2.6, GRAY)]
    fig, ax = plt.subplots(figsize=(8, 1.7), dpi=170)
    left = 0.0
    for name, ms, color in parts:
        ax.barh(0, ms, left=left, color=color)
        if ms > 10:
            ax.text(left + ms / 2, 0, f"{name}\n{ms} ms", ha="center", va="center", color="white")
        else:
            ax.text(left + ms + 0.6, 0, f"{name}\n{ms} ms", va="center")
        left += ms
    ax.set_xlim(0, 62)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("ms per frame, without camera capture")
    save(fig, "pipeline_profiling.png")


def backends():
    models = ["Original\n15.76M parameters", "Pruned\n8.58M", "Pruned\n7.09M"]
    series = [("PyTorch", [13.2, 17.9, 17.8], GRAY), ("PyTorch, BatchNorm fused", [13.3, 17.4, 18.6], BLUE),
              ("ONNX Runtime", [17.9, 19.8, 21.1], ORANGE)]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=170)
    for i, (name, fps, color) in enumerate(series):
        xs = [x + (i - 1) * 0.27 for x in range(len(models))]
        ax.bar(xs, fps, 0.25, color=color, label=name)
        for x, value in zip(xs, fps):
            ax.text(x, value + 0.3, value, ha="center")
    ax.set_xticks(range(len(models)), models)
    ax.set_ylim(0, 26)
    ax.set_ylabel("frames per second, with camera")
    ax.legend(frameon=False, ncols=3, loc="upper left")
    save(fig, "fps_backend_comparison.png")


def pruning():
    params = [13.74, 11.89, 10.17, 8.58, 7.09]
    torch_ms = [43.52, 38.99, 35.11, 31.18, 28.22]
    onnx_ms = [29.34, 26.69, 24.69, 22.51, 20.55]
    ap = [0.6774, 0.6766, 0.6778, 0.6811, 0.6754]
    fig, (top, bottom) = plt.subplots(1, 2, figsize=(8, 3.2), dpi=170)
    top.plot(params, torch_ms, "o-", color=BLUE)
    top.plot(params, onnx_ms, "o-", color=ORANGE)
    top.text(13.6, 40, "PyTorch, fused", ha="right", color=BLUE)
    top.text(13.6, 24.5, "ONNX Runtime", ha="right", color=ORANGE)
    top.set_ylim(0, 48)
    top.set_ylabel("inference, ms")
    bottom.plot(params, ap, "o-", color=TEXT)
    bottom.set_ylim(0, 1)
    bottom.set_ylabel("average precision (person)")
    for ax in (top, bottom):
        ax.set_xlabel("parameters, millions")
    save(fig, "pruning_tradeoff.png")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


stages()
backends()
pruning()
