"""Overlay predicted vs expert LV contours on CAMUS test frames.

Picks frames by LV Dice (post-processed masks): by default the best, the median and the
worst test frame, and draws the expert contour and the U-Net contour on the echo image.

Usage (from sayeh_training/):
    python make_overlays.py --data-root /data/scratch/users/sayeh/CAMUS/database_nifti \
        --pred-dir runs/unet_e80/predictions --out runs/unet_e80/eval/overlays.png
Pick specific frames instead:
    --frames patient0401_2CH_ES patient0420_4CH_ED
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import LV_LABEL, PHASES, VIEWS, image_path, load_nifti

EXPERT, PRED, INK = "#4FC3F7", "#F28C38", "#14213D"


def dice(p, t):
    d = p.sum() + t.sum()
    return 1.0 if d == 0 else 2 * (p & t).sum() / d


def load_frame(data_root, pred_dir, pid, view, phase):
    img, _, sp = load_nifti(image_path(data_root, pid, view, phase))
    gt, _, _ = load_nifti(image_path(data_root, pid, view, phase, gt=True))
    pr, _, _ = load_nifti(Path(pred_dir) / pid / f"{pid}_{view}_{phase}_pred.nii.gz")
    # nibabel gives (x, y); transpose to (rows = depth, cols = width) for display
    return img.T, (gt == LV_LABEL).T, (pr == LV_LABEL).T, (sp[1], sp[0])


def draw(ax, img, gt, pr, sp, title, margin_mm=15):
    rows, cols = np.where(gt | pr)
    r0, r1 = rows.min(), rows.max()
    c0, c1 = cols.min(), cols.max()
    mr, mc = int(margin_mm / sp[0]), int(margin_mm / sp[1])
    r0, c0 = max(r0 - mr, 0), max(c0 - mc, 0)
    r1, c1 = min(r1 + mr, img.shape[0] - 1), min(c1 + mc, img.shape[1] - 1)
    crop = lambda a: a[r0:r1 + 1, c0:c1 + 1]
    h, w = r1 - r0 + 1, c1 - c0 + 1
    extent = [0, w * sp[1], h * sp[0], 0]  # physical mm, so the aspect ratio is true
    ax.imshow(crop(img), cmap="gray", extent=extent)
    yy = np.linspace(0, h * sp[0], h)
    xx = np.linspace(0, w * sp[1], w)
    ax.contour(xx, yy, crop(gt).astype(float), levels=[0.5], colors=EXPERT, linewidths=2.2)
    ax.contour(xx, yy, crop(pr).astype(float), levels=[0.5], colors=PRED, linewidths=2.2,
               linestyles="--")
    ax.set_title(title, color=INK, fontsize=13, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pred-dir", default="runs/unet_e80/predictions")
    ap.add_argument("--splits", default="splits/splits.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", nargs="*", help="e.g. patient0401_2CH_ES (default: best, median, worst)")
    ap.add_argument("--out", default="runs/unet_e80/eval/overlays.png")
    args = ap.parse_args()

    if args.frames:
        picks = []
        for f in args.frames:
            pid, view, phase = f.split("_")
            picks.append((None, pid, view, phase))
        labels = [""] * len(picks)
    else:
        scores = []
        for pid in json.loads(Path(args.splits).read_text())[args.split]:
            for view in VIEWS:
                for phase in PHASES:
                    _, gt, pr, _ = load_frame(args.data_root, args.pred_dir, pid, view, phase)
                    scores.append((dice(pr, gt), pid, view, phase))
        scores.sort()
        picks = [scores[-1], scores[len(scores) // 2], scores[0]]
        labels = ["Best", "Median", "Worst"]

    fig, axes = plt.subplots(1, len(picks), figsize=(4.6 * len(picks), 5.2))
    axes = np.atleast_1d(axes)
    for ax, lab, (_, pid, view, phase) in zip(axes, labels, picks):
        img, gt, pr, sp = load_frame(args.data_root, args.pred_dir, pid, view, phase)
        d = dice(pr, gt)
        head = f"{lab}: " if lab else ""
        draw(ax, img, gt, pr, sp, f"{head}{view} {phase}, Dice {d:.3f}")
        ax.text(0.5, -0.04, pid, transform=ax.transAxes, ha="center", va="top",
                fontsize=10, color="#6B7280")
    handles = [Line2D([0], [0], color=EXPERT, lw=2.2, label="Expert (CAMUS)"),
               Line2D([0], [0], color=PRED, lw=2.2, ls="--", label="U-Net prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"wrote {args.out}")
    for lab, (_, pid, view, phase) in zip(labels, picks):
        print(f"  {lab or 'frame'}: {pid} {view} {phase}")


if __name__ == "__main__":
    main()