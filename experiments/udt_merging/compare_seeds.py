"""Сравнение seed=0 и seed=1 по H1/H2."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze_h1 as ah
import stats_utils as su
import udt_env
from plots import h1_by_t_series


def h1_summary(raw, sharp_key):
    D = ah.build(raw, sharp_key)
    x, flag, grp, img = D["sharp_z"], D["absorbed"], D["grp"], D["img"]

    point = ah.weighted_d(x, flag, grp)
    order, segs = ah.group_bounds(grp)
    dvals, ns = su.effect_by_group(x, flag, grp)
    ok = np.isfinite(dvals) & (ns >= 8)
    gimg = np.array([img[order[a]] for a, b in segs])[ok]
    lo, hi = ah.boot_by_image(dvals[ok], ns[ok], img, gimg, 800, 0)

    rng = np.random.default_rng(1)
    null = np.array([
        ah.weighted_d(x, su.permute_within_group(flag, grp, rng), grp)
        for _ in range(300)
    ])
    p = float((np.sum(null <= point) + 1) / (len(null) + 1))

    import pandas as pd
    import statsmodels.api as sm

    n = len(x)
    take = np.arange(n)
    if n > 600_000:
        take = np.random.default_rng(0).choice(n, 600_000, replace=False)
    df = pd.DataFrame({
        "y": flag[take].astype(int),
        "sharp": x[take],
        "layer": D["layer"][take],
        "img": img[take],
    })
    X = sm.add_constant(pd.get_dummies(
        df[["sharp", "layer"]], columns=["layer"], drop_first=True
    ).astype(float))
    res = sm.GLM(df["y"], X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["img"]}
    )
    b, ci = res.params["sharp"], res.conf_int().loc["sharp"]
    return {
        "d": point, "lo": lo, "hi": hi, "p": p,
        "or": float(np.exp(b)),
        "or_lo": float(np.exp(ci[0])),
        "or_hi": float(np.exp(ci[1])),
    }


def series_data(raw):
    grp = su.group_ids(
        raw["img"].astype(int),
        np.round(raw["t"].astype(float), 4),
        raw["layer"].astype(int),
    )
    D = {
        "img": raw["img"].astype(int),
        "t": raw["t"].astype(float),
        "grp": grp,
        "absorbed": raw["absorbed"].astype(bool),
        "sharp_z": su.zscore_by_group(raw["sharp"].astype(float), grp),
    }
    if "sharp_grad" in raw.files:
        D["sharp_grad_z"] = su.zscore_by_group(raw["sharp_grad"].astype(float), grp)
    return D


def h2_summary(path, seed=0, n_boot=1000):
    h = np.load(path, allow_pickle=False)
    dist = h["dist"].astype(float)
    img = h["img"].astype(int)
    uniq = np.unique(img)
    idx = {c: np.flatnonzero(img == c) for c in uniq}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        mask = np.concatenate([idx[c] for c in pick])
        boots.append(float(dist[mask].mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    null = h["null_means"].astype(float)
    return {
        "mean": float(dist.mean()), "lo": float(lo), "hi": float(hi),
        "null": float(null.mean()), "null_std": float(null.std()),
        "le15": float((dist <= 1.5).mean()),
        "le25": float((dist <= 2.5).mean()),
    }


def plot_h1(D0, D1, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    specs = [
        ("sharp_z", "Лапласиан", "#2c7fb8"),
        ("sharp_grad_z", "Градиент", "#c0392b"),
    ]
    for ax, (key, title, color) in zip(axes, specs):
        for D, label, ls in ((D0, "seed=0", "-"), (D1, "seed=1", "--")):
            if key not in D:
                continue
            ts, vals, los, his = h1_by_t_series(D, key)
            ax.errorbar(
                ts, vals,
                yerr=[np.array(vals) - los, np.array(his) - np.array(vals)],
                fmt="o" + ls, capsize=3, color=color, label=label,
            )
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.invert_xaxis()
        ax.set_title(title)
        ax.set_xlabel("t (1 — шум, 0 — данные)")
        ax.legend()
    axes[0].set_ylabel("Δ z-резкости")
    fig.suptitle("H1: репликация на двух выборках")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data0", default=str(Path(udt_env.RESULTS_DIR) / "run01_grad.npz"))
    p.add_argument("--data1", default=str(Path(udt_env.RESULTS_DIR) / "run02.npz"))
    p.add_argument("--h2-0", default=str(Path(udt_env.RESULTS_DIR) / "run01_h2.npz"))
    p.add_argument("--h2-1", default=str(Path(udt_env.RESULTS_DIR) / "run02_h2.npz"))
    p.add_argument("--out", default=str(Path(udt_env.RESULTS_DIR) / "replication.md"))
    p.add_argument("--fig", default=str(Path(udt_env.RESULTS_DIR) / "figs" / "h1_replication.png"))
    args = p.parse_args()

    r0 = np.load(args.data0, allow_pickle=False)
    r1 = np.load(args.data1, allow_pickle=False)

    rows = []
    for seed, raw in ((0, r0), (1, r1)):
        for key, name in (("sharp", "лапласиан"), ("sharp_grad", "градиент")):
            s = h1_summary(raw, key)
            rows.append((seed, name, s))

    h2_0 = h2_summary(args.h2_0)
    h2_1 = h2_summary(args.h2_1)

    D0, D1 = series_data(r0), series_data(r1)
    Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
    plot_h1(D0, D1, args.fig)

    lines = ["# Репликация: seed=0 vs seed=1", "", "## H1", "",
             "| seed | метрика | d | 95% CI | p | OR |",
             "|---|---|---|---|---|---|"]
    for seed, name, s in rows:
        lines.append(
            f"| {seed} | {name} | {s['d']:.3f} | "
            f"[{s['lo']:.3f}; {s['hi']:.3f}] | {s['p']:.4f} | "
            f"{s['or']:.3f} |"
        )
    lines += ["", "## H2", "",
              "| seed | среднее | 95% CI | нуль | ≤1.5 | ≤2.5 |",
              "|---|---|---|---|---|---|"]
    for seed, h in ((0, h2_0), (1, h2_1)):
        lines.append(
            f"| {seed} | {h['mean']:.3f} | [{h['lo']:.3f}; {h['hi']:.3f}] | "
            f"{h['null']:.3f} ± {h['null_std']:.3f} | "
            f"{100*h['le15']:.1f}% | {100*h['le25']:.1f}% |"
        )
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nсохранено: {args.out}")
    print(f"сохранено: {args.fig}")


if __name__ == "__main__":
    main()
