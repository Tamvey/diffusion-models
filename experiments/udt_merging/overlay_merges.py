"""Overlay слияний src -> dst на реальные изображения."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

import udt_env
from data import default_parquet, load_parquet_images

SIZE = 256
GRID = 16
CELL = SIZE // GRID


def load_images(meta):
    imgs, _ = load_parquet_images(
        default_parquet(), int(meta["n_images"]), seed=int(meta.get("seed", 0))
    )
    imgs = imgs.clamp(-1, 1)
    return ((imgs + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()


def draw_panel(ax, img, sy, sx, dy, dx, title):
    ax.imshow(img, extent=[0, SIZE, SIZE, 0], interpolation="nearest")
    for k in range(1, GRID):
        ax.axvline(k * CELL, color="white", alpha=0.18, lw=0.45)
        ax.axhline(k * CELL, color="white", alpha=0.18, lw=0.45)

    for y, x in zip(sy, sx):
        ax.add_patch(Rectangle(
            (x * CELL, y * CELL), CELL, CELL,
            facecolor="#ff3b30", edgecolor="#ff3b30", alpha=0.32, lw=0.7,
        ))
    for y, x in zip(dy, dx):
        ax.add_patch(Rectangle(
            (x * CELL, y * CELL), CELL, CELL,
            facecolor="#2f80ed", edgecolor="#2f80ed", alpha=0.32, lw=0.7,
        ))

    for syi, sxi, dyi, dxi in zip(sy, sx, dy, dx):
        arrow = FancyArrowPatch(
            (sxi * CELL + CELL / 2, syi * CELL + CELL / 2),
            (dxi * CELL + CELL / 2, dyi * CELL + CELL / 2),
            arrowstyle="-|>", mutation_scale=8, lw=1.5,
            color="#ffe600", shrinkA=0, shrinkB=0, zorder=5,
        )
        arrow.set_path_effects([pe.withStroke(linewidth=2.8, foreground="black")])
        ax.add_patch(arrow)

    ax.set_xlim(0, SIZE)
    ax.set_ylim(SIZE, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(Path(udt_env.RESULTS_DIR) / "run01.npz"))
    p.add_argument("--images", default="0,1,2")
    p.add_argument("--t", type=float, default=0.5)
    p.add_argument("--layer", type=int, default=1)
    p.add_argument("--out", default=str(Path(udt_env.RESULTS_DIR) / "figs" / "h2_overlay.png"))
    args = p.parse_args()

    d = np.load(args.data, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    images = [int(x) for x in args.images.split(",")]

    p_img = d["p_img"].astype(int)
    p_t = d["p_t"].astype(float)
    p_layer = d["p_layer"].astype(int)
    mask_base = np.isclose(p_t, args.t) & (p_layer == args.layer)

    need = [int(i) for i in images if int(((p_img == i) & mask_base).sum()) > 0]
    if not need:
        raise SystemExit("Нет пар для выбранных параметров")

    imgs = load_images(meta)
    n = len(need)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4.1))
    if n == 1:
        axes = [axes]

    for ax, i in zip(axes, need):
        m = (p_img == i) & mask_base
        sy = d["p_sy"][m].astype(int)
        sx = d["p_sx"][m].astype(int)
        dy = d["p_dy"][m].astype(int)
        dx = d["p_dx"][m].astype(int)
        draw_panel(
            ax, imgs[i], sy, sx, dy, dx,
            f"изобр. {i} · t={args.t:g} · слой {args.layer} ({len(sy)} пар)",
        )

    handles = [
        Patch(facecolor="#ff3b30", alpha=0.35, label="src — поглощён"),
        Patch(facecolor="#2f80ed", alpha=0.35, label="dst — принимает"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               frameon=False, fontsize=10)
    fig.suptitle("H2: слияния токенов на реальных изображениях", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print("сохранено:", out)


if __name__ == "__main__":
    main()
