"""Схемы DiT / U-DiT / UDT для слайда 7 (results/figs/architectures.png).

Запуск: .venv/bin/python make_architectures.py
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE = "#005CA8"
PURPLE = "#7B2FBE"
RED = "#C0392B"
GRAY = "#7F8C8D"
DARK = "#222222"


def box(ax, x, y, w, h, text, color=BLUE, fontsize=8.5):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.010",
        linewidth=0, facecolor=color, alpha=0.95, zorder=3,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color="white", fontsize=fontsize, fontweight="bold", zorder=4)


def arrow(ax, p1, p2, color=DARK, lw=1.4, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=10, linewidth=lw,
        color=color, linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=2,
    ))


def note(ax, x, y, text, color=GRAY, fontsize=7.5):
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color=color, zorder=5,
            bbox=dict(facecolor="white", edgecolor=color,
                      boxstyle="round,pad=0.14", alpha=0.95))


def header(ax, x0, title, subtitle):
    cx = x0 + 0.145
    ax.text(cx, 0.985, title, ha="center", va="top",
            fontsize=14.5, fontweight="bold", color=DARK)
    ax.text(cx, 0.910, subtitle, ha="center", va="top",
            fontsize=8.6, color=GRAY)


def panel_dit(ax, x0):
    header(ax, x0, "DiT", "плоский · один масштаб")
    cx = x0 + 0.145
    w = 0.27
    box(ax, x0, 0.790, w, 0.065, "Вход: латент 32×32×4", DARK, 8)
    box(ax, x0, 0.675, w, 0.075, "PatchEmbed + pos\n256 токенов", BLUE, 8.5)
    box(ax, x0, 0.430, w, 0.155,
        "28 × DiTBlock\nadaLN-Zero(t, y)\nN = 256 на всех блоках", PURPLE, 8.4)
    box(ax, x0, 0.255, w, 0.090, "Final Layer\n→ Unpatchify", RED, 8.2)
    arrow(ax, (cx, 0.790), (cx, 0.750))
    arrow(ax, (cx, 0.675), (cx, 0.585))
    arrow(ax, (cx, 0.430), (cx, 0.345))
    note(ax, cx, 0.135, "нет skip / нет down-up")


def panel_udit(ax, x0):
    header(ax, x0, "U-DiT", "U-образный · 3 уровня")
    # левая колонка — энкодер, правая — декодер, внизу — латент
    lw = 0.115
    rw = 0.115
    lx = x0 + 0.005
    rx = x0 + 0.170
    lcx, rcx = lx + lw / 2, rx + rw / 2

    ax.text(lcx, 0.850, "OverlapPatchEmbed", ha="center", va="center",
            fontsize=6.2, color=DARK)
    arrow(ax, (lcx, 0.835), (lcx, 0.820), lw=1.0)

    box(ax, lx, 0.690, lw, 0.135,
        "Enc L1\nU-DiTBlock\nN · H", BLUE, 7.2)
    box(ax, lx, 0.440, lw, 0.135,
        "Enc L2\nU-DiTBlock\nN/2 · 2H", BLUE, 7.2)
    box(ax, x0 + 0.088, 0.190, 0.115, 0.135,
        "Latent\nU-DiTBlock\nN/4 · 4H", PURPLE, 7.0)
    box(ax, rx, 0.440, rw, 0.135,
        "Dec L2\nU-DiTBlock\nN/2 · 2H", RED, 7.2)
    box(ax, rx, 0.690, rw, 0.135,
        "Dec L1\nU-DiTBlock\nN · 2H", RED, 7.2)

    # down: encoder
    arrow(ax, (lcx, 0.690), (lcx, 0.575))
    ax.text(x0 + 0.060, 0.633, "Downsample", ha="center", va="center",
            fontsize=6.6, color=GRAY, zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.03))
    arrow(ax, (lcx, 0.440), (x0 + 0.130, 0.325), rad=0.15)
    ax.text(x0 + 0.060, 0.365, "Downsample", ha="center", va="center",
            fontsize=6.6, color=GRAY, zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.03))
    # up: decoder
    arrow(ax, (x0 + 0.160, 0.325), (rcx, 0.440), rad=0.15)
    ax.text(x0 + 0.245, 0.365, "Upsample", ha="center", va="center",
            fontsize=6.6, color=GRAY, zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.03))
    arrow(ax, (rcx, 0.575), (rcx, 0.690))
    ax.text(x0 + 0.245, 0.633, "Upsample", ha="center", va="center",
            fontsize=6.6, color=GRAY, zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.03))

    # skip-connections через concat
    arrow(ax, (lx + lw, 0.750), (rx, 0.750), color=GRAY,
          lw=1.2, style="<|-|>", ls=(0, (3, 2)))
    arrow(ax, (lx + lw, 0.500), (rx, 0.500), color=GRAY,
          lw=1.2, style="<|-|>", ls=(0, (3, 2)))
    ax.text(x0 + 0.145, 0.585, "skip\nconcat", ha="center", va="center",
            fontsize=6.0, color=GRAY, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.04))
    note(ax, x0 + 0.145, 0.095,
         "Down: Conv 3×3 + PixelUnshuffle(2)\nUp: Conv 3×3 + PixelShuffle(2)",
         fontsize=6.0)


def panel_udt(ax, x0):
    header(ax, x0, "UDT", "U-образный + ToMe")
    cx = x0 + 0.145
    w = 0.27
    box(ax, x0, 0.785, w, 0.070, "PatchEmbed\n256 токенов · сетка 16×16", BLUE, 8)
    box(ax, x0, 0.470, w, 0.155,
        "Энкодер · 14 × UDTBlock\nToMe r = 12 на слое\n256 → 112", BLUE, 8.0)
    box(ax, x0, 0.230, w, 0.155,
        "Декодер · 14 × UDTBlock\nunmerge\n112 → 256", RED, 8.0)
    box(ax, x0, 0.075, w, 0.075, "Final Layer\n→ Unpatchify", RED, 8)

    arrow(ax, (cx, 0.785), (cx, 0.625))
    arrow(ax, (cx, 0.470), (cx, 0.385))
    arrow(ax, (cx, 0.230), (cx, 0.150))

    arrow(ax, (x0 + w, 0.548), (x0 + w, 0.308),
          color=GRAY, lw=1.2, ls=(0, (3, 2)), rad=-0.45)
    note(ax, x0 + w + 0.035, 0.425, "skip\nconcat\n+ Linear")


def main():
    fig, ax = plt.subplots(figsize=(9.4, 3.6), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    panel_dit(ax, 0.010)
    panel_udit(ax, 0.340)
    panel_udt(ax, 0.690)

    fig.tight_layout(pad=0.12)
    out = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "results", "figs", "architectures.png"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("сохранено:", out)


if __name__ == "__main__":
    main()
