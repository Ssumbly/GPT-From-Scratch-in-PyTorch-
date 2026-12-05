"""Plot train/val loss curves from the metrics JSONs in results/.

Usage: python src/plot_loss.py   ->  results/loss_curve.png
"""

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "results", "metrics_*.json")))
    if not files:
        raise SystemExit("no metrics files found — run src/train.py first")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for f in files:
        m = json.load(open(f))
        hist = m["history"]
        iters = [h["iter"] for h in hist]
        axes[0].plot(iters, [h["train_loss"] for h in hist], marker="o", label=m["run_name"])
        axes[1].plot(iters, [h["val_loss"] for h in hist], marker="o", label=m["run_name"])
    axes[0].set_title("Train loss")
    axes[1].set_title("Validation loss")
    for ax in axes:
        ax.set_xlabel("iteration")
        ax.set_ylabel("cross-entropy loss")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "loss_curve.png")
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
