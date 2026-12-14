"""Схема U-Net для презентации."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE = "#005CA8"
PURPLE = "#7B2FBE"
RED = "#C0392B"
GRAY = "#7F8C8D"
DARK = "#222222"


def box(ax, x, y, w, h, text, color, fontsize=10):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
        linewidth=0, facecolor=color, alpha=0.95, zorder=3,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color="white", fontsize=fontsize, fontweight="bold", zorder=4)


def arrow(ax, p1, p2, color=DARK, style="-|>", lw=1.6, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=12, linewidth=lw,
        color=color, linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=2,
    ))


def main():
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.975, "U-Net: encoder → bottleneck → decoder",
            ha="center", va="top", fontsize=15, fontweight="bold", color=DARK)
    ax.text(0.5, 0.925, "depth=3, base=64 · вход RGB 128×128 · выход 3 класса",
            ha="center", va="top", fontsize=9.5, color="#555555")

    box(ax, 0.04, 0.77, 0.26, 0.095, "64 × 128²", BLUE)
    box(ax, 0.04, 0.58, 0.26, 0.095, "128 × 64²", BLUE)
    box(ax, 0.04, 0.39, 0.26, 0.095, "256 × 32²", BLUE)
    box(ax, 0.37, 0.10, 0.26, 0.13, "256 × 16²\nbottleneck", PURPLE, fontsize=9.5)
    box(ax, 0.70, 0.39, 0.26, 0.095, "128 × 32²", RED)
    box(ax, 0.70, 0.58, 0.26, 0.095, "64 × 64²", RED)
    box(ax, 0.70, 0.77, 0.26, 0.095, "3 × 128²", RED)

    arrow(ax, (0.00, 0.817), (0.04, 0.817), color=BLUE, lw=2)
    ax.text(0.045, 0.842, "вход", fontsize=7.5, color=BLUE, fontweight="bold", ha="left")
    arrow(ax, (0.96, 0.817), (1.00, 0.817), color=RED, lw=2)
    ax.text(0.955, 0.842, "выход", fontsize=7.5, color=RED, fontweight="bold", ha="right")

    arrow(ax, (0.17, 0.77), (0.17, 0.675))
    ax.text(0.19, 0.72, "MaxPool 2×2", fontsize=7.5, color="#444444")
    arrow(ax, (0.17, 0.58), (0.17, 0.485))
    arrow(ax, (0.17, 0.39), (0.31, 0.235), rad=-0.15)
    ax.text(0.18, 0.31, "16²", fontsize=7.5, color="#444444")

    arrow(ax, (0.69, 0.235), (0.83, 0.39), rad=-0.15)
    arrow(ax, (0.83, 0.485), (0.83, 0.58))
    ax.text(0.85, 0.52, "ConvTranspose / Upsample", fontsize=7.5, color="#444444")
    arrow(ax, (0.83, 0.675), (0.83, 0.77))

    for y, txt in [(0.817, "concat"), (0.627, "concat"), (0.437, "concat")]:
        arrow(ax, (0.30, y), (0.70, y), color=GRAY, lw=1.2, ls=(0, (4, 3)), style="<|-|>")
        ax.text(0.50, y + 0.022, f"skip: {txt}", ha="center", fontsize=7.5, color=GRAY)

    ax.text(0.02, 0.02,
            "Блок: Conv 3×3 → BN → ReLU (×2)\nDown: MaxPool 2×2 · Up: ConvTranspose 2×2",
            ha="left", va="bottom", fontsize=8, color="#444444")
    ax.text(0.98, 0.02, "skip-connections\nсохраняют детали",
            ha="right", va="bottom", fontsize=8, color=GRAY)

    fig.tight_layout(pad=0.2)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "..", "out", "unet_arch.png")
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("сохранено:", out)


if __name__ == "__main__":
    main()