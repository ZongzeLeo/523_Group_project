"""Training curves from train.py's log.csv: loss (train vs val) and validation LV Dice.

Usage (from sayeh_training/):
    python plot_training.py --log runs/unet_e80/log.csv --out runs/unet_e80/eval/training_curves.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID = "#14213D", "#6B7280", "#E4E1D8"
BLUE, ORANGE = "#2F5F9E", "#C2571C"


def style(ax, ylabel):
    ax.set_xlabel("Epoch", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="runs/unet_e80/log.csv")
    ap.add_argument("--out", default="runs/unet_e80/eval/training_curves.png")
    args = ap.parse_args()

    d = pd.read_csv(args.log)
    best = d.loc[d.val_dice_lv.idxmax()]
    ep = d.epoch + 1  # 1-based epochs for the figure
    best_ep = int(best.epoch) + 1

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))

    a1.plot(ep, d.train_loss, color=BLUE, lw=2, label="Training")
    a1.plot(ep, d.val_loss, color=ORANGE, lw=2, label="Validation")
    a1.axvline(best_ep, color=MUTED, lw=1, ls="--")
    a1.set_title("Loss (cross-entropy + soft Dice)", color=INK, loc="center", fontsize=14, fontweight="bold")
    a1.legend(frameon=False)
    style(a1, "Loss")

    a2.plot(ep, d.val_dice_lv, color=BLUE, lw=2)
    a2.axvline(best_ep, color=MUTED, lw=1, ls="--")
    a2.scatter([best_ep], [best.val_dice_lv], color=ORANGE, zorder=3, s=40)
    a2.annotate(f"best: {best.val_dice_lv:.3f} (epoch {best_ep})", (best_ep, best.val_dice_lv),
                xytext=(8, -18), textcoords="offset points", color=INK, fontsize=10)
    a2.set_title("Validation LV Dice", color=INK, loc="center", fontsize=14, fontweight="bold")
    style(a2, "Dice")

    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}; best val LV Dice {best.val_dice_lv:.4f} at epoch {best_ep}")


if __name__ == "__main__":
    main()