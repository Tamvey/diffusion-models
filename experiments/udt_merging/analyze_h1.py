"""H1: слияние предпочитает гладкие токены.

absorbed детерминированно равен top-r по sim, поэтому регрессия
absorbed ~ sharp + sim вырождена. Основной анализ: d/OR, Spearman и AUC.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import stats_utils as su


def load(path: str):
    d = np.load(path, allow_pickle=False)
    return d, json.loads(str(d["meta"]))


def build(d, sharp_key="sharp"):
    if sharp_key not in d:
        raise SystemExit(f"В файле нет ключа {sharp_key!r}")
    img = d["img"].astype(np.int64)
    t = d["t"].astype(np.float64)
    layer = d["layer"].astype(np.int64)
    sharp = d[sharp_key].astype(np.float64)
    sim = d["sim"].astype(np.float64)
    absorbed = d["absorbed"].astype(bool)

    grp = su.group_ids(img, np.round(t, 4), layer)
    return dict(
        img=img, t=t, layer=layer, absorbed=absorbed, grp=grp,
        sharp_z=su.zscore_by_group(sharp, grp),
        sim_z=su.zscore_by_group(sim, grp),
        sharp=sharp, sim=sim,
    )


def group_bounds(g):
    order = np.argsort(g, kind="stable")
    gs = g[order]
    bounds = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
    return order, list(zip(bounds[:-1], bounds[1:]))


def weighted_d(x, flag, grp, n_min=8):
    d, n = su.effect_by_group(x, flag, grp)
    ok = np.isfinite(d) & (n >= n_min)
    return su.weighted_mean(d[ok], n[ok]) if ok.any() else np.nan


def per_group_stat(x, y, grp, fn, n_min=8):
    order, segs = group_bounds(grp)
    vals, ns = [], []
    for a, b in segs:
        idx = order[a:b]
        if len(idx) < n_min:
            continue
        v = fn(x[idx], y[idx])
        if np.isfinite(v):
            vals.append(v)
            ns.append(len(idx))
    return np.asarray(vals), np.asarray(ns)


def boot_by_image(values, ns, img, per_group_img, n_boot=800, seed=0):
    """Бутстрэп по картинкам."""
    uniq = np.unique(img)
    idx = {c: np.flatnonzero(per_group_img == c) for c in uniq}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        out.append(su.weighted_mean(values[sel], ns[sel]))
    return np.percentile(out, [2.5, 97.5])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--sharp-key", default="sharp", choices=["sharp", "sharp_grad"])
    p.add_argument("--n_boot", type=int, default=800)
    p.add_argument("--n_perm", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    raw, meta = load(args.data)
    D = build(raw, args.sharp_key)
    x, flag, grp, img = D["sharp_z"], D["absorbed"], D["grp"], D["img"]

    print(f"=== H1: резкость ({args.sharp_key}) vs поглощение ===")
    print(f"строк: {len(x):,} | картинок: {len(np.unique(img))} | t: "
          f"{sorted(round(v, 2) for v in set(D['t'].tolist()))}")

    y = raw["p_img"], raw["p_layer"]
    order, segs = group_bounds(grp)
    match = []
    for a, b in segs:
        idx = order[a:b]
        k = int(D["absorbed"][idx].sum())
        top = np.argsort(-D["sim"][idx])[:k]
        pred = np.zeros(len(idx), dtype=bool)
        pred[top] = True
        match.append((pred == D["absorbed"][idx]).mean())
    print(f"отбор == top-r по sim: {np.mean(match):.4f} (1.0 = полностью совпадает)")

    point = weighted_d(x, flag, grp)
    dvals, ns = su.effect_by_group(x, flag, grp)
    ok = np.isfinite(dvals) & (ns >= 8)
    gvals, gimg = dvals[ok], np.array([img[order[a]] for a, b in segs])[ok]
    lo, hi = boot_by_image(gvals, ns[ok], img, gimg, args.n_boot, args.seed)

    rng = np.random.default_rng(args.seed + 1)
    null = np.array([weighted_d(x, su.permute_within_group(flag, grp, rng), grp)
                     for _ in range(args.n_perm)])
    pval = float((np.sum(null <= point) + 1) / (len(null) + 1))

    print(f"\nCohen's d (поглощённые vs прочие, z-резкость) = {point:+.3f}")
    print(f"95% CI (кластерный бутстрэп по картинкам)      = [{lo:+.3f}, {hi:+.3f}]")
    print(f"перестановочный нуль: {null.mean():+.4f} ± {null.std():.4f}, p = {pval:.4f}")
    print("d < 0  =>  поглощённые токены ГЛАЖЕ")

    print("\n-- по шагам t --")
    for tv in sorted(set(D["t"].tolist())):
        m = np.isclose(D["t"], tv)
        v = weighted_d(x[m], flag[m], grp[m])
        print(f"  t={tv:.2f}: d={v:+.3f}  (групп: {len(np.unique(grp[m]))})")

    from scipy.stats import spearmanr

    rhos, rns = per_group_stat(D["sharp"], D["sim"], grp, lambda a, b: spearmanr(a, b).statistic)
    rho = su.weighted_mean(rhos, rns)
    rimg = np.array([img[order[a]] for a, b in segs])
    keep = np.isfinite(rhos)
    rlo, rhi = boot_by_image(rhos[keep], rns[keep], img, rimg[keep], args.n_boot, args.seed + 2)
    print(f"\nSpearman(резкость, sim) внутри группы = {rho:+.3f}  "
          f"[95% CI {rlo:+.3f}, {rhi:+.3f}]")

    from sklearn.metrics import roc_auc_score

    def safe_auc(a, b):
        if b.all() or (~b).all():
            return np.nan
        return roc_auc_score(b, a)

    auc_s, ns_s = per_group_stat(D["sharp"], flag, grp, safe_auc)
    auc_f, _ = per_group_stat(D["sim"], flag, grp, safe_auc)
    print(f"AUC(резкость) = {su.weighted_mean(auc_s, ns_s):.3f} | "
          f"AUC(sim) = {su.weighted_mean(auc_f, ns_s):.3f}")

    print("\n-- логистическая регрессия: absorbed ~ sharp + C(layer) --")
    try:
        import pandas as pd
        import statsmodels.api as sm

        n = len(x)
        take = np.arange(n)
        if n > 600_000:
            take = np.random.default_rng(args.seed).choice(n, 600_000, replace=False)
        df = pd.DataFrame({"y": flag[take].astype(int), "sharp": x[take],
                           "layer": D["layer"][take], "img": img[take]})
        X = sm.add_constant(pd.get_dummies(df[["sharp", "layer"]], columns=["layer"],
                                           drop_first=True).astype(float))
        res = sm.GLM(df["y"], X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": df["img"]})
        b, ci = res.params["sharp"], res.conf_int().loc["sharp"]
        print(f"  OR на 1 SD резкости = {np.exp(b):.4f} "
              f"[{np.exp(ci[0]):.4f}, {np.exp(ci[1]):.4f}]  (n={len(df):,})")
    except Exception as e:  # pragma: no cover
        print(f"  пропущено: {e}")


if __name__ == "__main__":
    main()
