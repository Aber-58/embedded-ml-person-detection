import matplotlib.pyplot as plt

def print_results_table(results):
    print(f"{'stage':<14} {'AP':>7} {'ms/f':>7} {'FPS':>7} {'params(M)':>10}")
    print("-" * 50)
    for r in results:
        p = r.get("params", 0) / 1e6
        print(f"{r.get('stage',''):<14} "
              f"{r.get('ap', float('nan')):>7.4f} "
              f"{r.get('ms_per_frame', float('nan')):>7.2f} "
              f"{r.get('fps', float('nan')):>7.2f} "
              f"{p:>10.2f}")

def plot_pruning_curve(results, save_path="pruning_curve.png",
                       baseline_ap=None, target_fps=None):
    ms  = [r["ms_per_frame"] for r in results]
    aps = [r["ap"] for r in results]
    lbl = [r["stage"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ms, aps, marker="o", color="C0")
    for x, y, l in zip(ms, aps, lbl):
        ax.annotate(l, (x, y), fontsize=8,
                    xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("inference time [ms / frame]")
    ax.set_ylabel("AP (person)")
    ax.set_title("Pruning: AP vs. inference time")
    if baseline_ap is not None:
        ax.axhline(baseline_ap, ls="--", color="gray", alpha=0.6,
                   label=f"baseline AP={baseline_ap:.3f}")
    if target_fps is not None:
        ax.axvline(1000.0 / target_fps, ls="--", color="r", alpha=0.6,
                   label=f"target {target_fps} FPS")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot → {save_path}")