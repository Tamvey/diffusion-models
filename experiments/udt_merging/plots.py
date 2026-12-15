"""Графики H1/H2 в results/figs/."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import stats_utils as su  # noqa: E402
import udt_env  # noqa: E402

plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True})


def boot_ci(values_by_image: list[np.ndarray], n_boot=600, seed=0):
    rng = np.random.default_rng(seed)
    n = len(values_by_image)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        arr = np.concatenate([values_by_image[i] for i in pick])
        out.append(arr.mean())
    return np.percentile(out, [2.5, 97.5])


def h1_by_t_series(D, key):
    ts = sorted(set(np.round(D["t"], 4).tolist()))
    vals, los, his, used = [], [], [], []
    for tv in ts:
        m = np.isclose(D["t"], tv)
        per_img = []
        for i in np.unique(D["img"]):
            sel = m & (D["img"] == i)
            a = D[key][sel & D["absorbed"]]
            b = D[key][sel & ~D["absorbed"]]
            if len(a) and len(b):
                per_img.append(a.mean() - b.mean())
        if not per_img:
            continue
        used.append(tv)
        vals.append(float(np.mean(per_img)))
        lo, hi = boot_ci([np.array([v]) for v in per_img])
        los.append(float(lo))
        his.append(float(hi))
    return used, vals, los, his


def fig_h1_by_t(D, outdir):
    ts, vals, los, his = h1_by_t_series(D, "sharp_z")
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.errorbar(ts, vals,
                yerr=[np.array(vals) - los, np.array(his) - np.array(vals)],
                fmt="o-", capsize=3, color="#c0392b", label="наблюдение")
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("t (уровень шума: 1 — чистый шум, 0 — данные)")
    ax.set_ylabel("Δ z-резкости (поглощённые − прочие)")
    ax.set_title("H1: эффект по шагам диффузии")
    ax.invert_xaxis()
    fig.tight_layout()
    path = os.path.join(outdir, "h1_by_t.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_h1_metric_compare(D, outdir):
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for key, label, color in (
        ("sharp_z", "лапласиан", "#2c7fb8"),
        ("sharp_grad_z", "градиент", "#c0392b"),
    ):
        ts, vals, los, his = h1_by_t_series(D, key)
        ax.errorbar(ts, vals,
                    yerr=[np.array(vals) - los, np.array(his) - np.array(vals)],
                    fmt="o-", capsize=3, label=label, color=color)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("t (уровень шума: 1 — чистый шум, 0 — данные)")
    ax.set_ylabel("Δ z-резкости (поглощённые − прочие)")
    ax.set_title("H1: две метрики резкости")
    ax.invert_xaxis()
    ax.legend()
    fig.tight_layout()
    path = os.path.join(outdir, "h1_metric_compare.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_h1_quintiles(D, outdir):
    nq = 5
    g = D["grp"]
    order = np.argsort(g, kind="stable")
    gs = g[order]
    bounds = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
    q = np.empty(len(g), dtype=np.int8)
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = order[a:b]
        r = np.argsort(np.argsort(D["sharp_z"][seg]))
        q[seg] = (r * nq // len(seg)).astype(np.int8)

    rates = np.array([D["absorbed"][q == k].mean() for k in range(nq)])
    per_img = []
    for k in range(nq):
        per_img.append(np.array([D["absorbed"][(q == k) & (D["img"] == i)].mean()
                                 for i in np.unique(D["img"])]))
    lo, hi = zip(*[boot_ci([np.array([v]) for v in arr if np.isfinite(v)]) for arr in per_img])

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.bar(range(1, nq + 1), rates, color="#2c7fb8",
           yerr=[rates - np.array(lo), np.array(hi) - rates], capsize=3)
    ax.set_xlabel("квинтиль резкости\n(1 — гладкие, 5 — текстурные)")
    ax.set_ylabel("доля поглощённых токенов")
    ax.set_title("H1: слияние по квинтилям резкости")
    fig.tight_layout()
    path = os.path.join(outdir, "h1_quintiles.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_h2_hist(h2, outdir):
    dist = h2["dist"]
    null = h2["null_means"]
    dist_null = h2["dist_null"] if "dist_null" in h2.files else None
    bins = np.arange(0, 12.5, 0.5)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.hist(dist, bins=bins, density=True, alpha=0.7, label="наблюдение", color="#c0392b")
    if dist_null is not None:
        ax.hist(dist_null, bins=bins, density=True, alpha=0.35,
                label="нуль (перестановка dst)", color="#7f8c8d")
    ax.axvline(dist.mean(), color="#c0392b", ls="--", lw=1)
    ax.axvline(float(null.mean()), color="#7f8c8d", ls="--", lw=1)
    ax.set_xlabel("расстояние src → dst в сетке 16×16 (клетки)")
    ax.set_ylabel("плотность")
    ax.set_title("H2: распределение расстояний слияния")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(outdir, "h2_hist.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_h2_layers(h2, outdir):
    dist, layer, null = h2["dist"], h2["layer"].astype(int), h2["null_means"]
    layers = sorted(set(layer.tolist()))
    means, los, his = [], [], []
    for lv in layers:
        sub = dist[layer == lv]
        means.append(float(sub.mean()))
        rng = np.random.default_rng(lv)
        bs = [sub[rng.integers(0, len(sub), len(sub))].mean() for _ in range(300)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        los.append(lo)
        his.append(hi)
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.bar(range(len(layers)), means, color="#2c7fb8",
           yerr=[np.array(means) - los, np.array(his) - means], capsize=2)
    ax.axhline(float(null.mean()), color="#c0392b", ls="--", lw=1, label="нуль")
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([str(l) for l in layers])
    ax.set_xlabel("слой энкодера")
    ax.set_ylabel("среднее расстояние, клетки")
    ax.set_title("H2: локальность по слоям")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(outdir, "h2_layers.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_arrows(d, meta, outdir, layer=1, t=None, image=0):
    p_img = d["p_img"].astype(int)
    p_layer = d["p_layer"].astype(int)
    p_t = d["p_t"].astype(float)
    t = float(meta["t_grid"][0]) if t is None else t
    m = (p_img == image) & (p_layer == layer) & np.isclose(p_t, t)
    if m.sum() == 0:
        return None
    sy, sx = d["p_sy"][m], d["p_sx"][m]
    dy, dx = d["p_dy"][m], d["p_dx"][m]

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(15.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(16))
    ax.set_yticks(range(16))
    ax.grid(alpha=0.2)
    ax.quiver(sx, sy, dx - sx, dy - sy, angles="xy", scale_units="xy", scale=1,
              color="#c0392b", width=0.006)
    ax.set_title(f"H2: пары src → dst (слой {layer}, t={t:g})")
    fig.tight_layout()
    path = os.path.join(outdir, "h2_arrows.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    args = p.parse_args()

    outdir = os.path.join(udt_env.RESULTS_DIR, "figs")
    os.makedirs(outdir, exist_ok=True)

    d = np.load(args.data, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    img = d["img"].astype(int)
    t = d["t"].astype(float)
    grp = su.group_ids(img, np.round(t, 4), d["layer"])
    D = dict(
        img=img,
        t=t,
        sharp_z=su.zscore_by_group(d["sharp"].astype(float), grp),
        absorbed=d["absorbed"].astype(bool),
        grp=grp,
    )
    if "sharp_grad" in d.files:
        D["sharp_grad_z"] = su.zscore_by_group(d["sharp_grad"].astype(float), grp)

    h2_path = args.data.replace(".npz", "_h2.npz")
    h2 = np.load(h2_path) if os.path.exists(h2_path) else None

    made = [fig_h1_by_t(D, outdir), fig_h1_quintiles(D, outdir)]
    if "sharp_grad_z" in D:
        made.append(fig_h1_metric_compare(D, outdir))
    if h2 is not None:
        made += [fig_h2_hist(h2, outdir), fig_h2_layers(h2, outdir)]
    arr = fig_arrows(d, meta, outdir)
    if arr:
        made.append(arr)
    for m in made:
        print("сохранено:", m)


if __name__ == "__main__":
    main()
