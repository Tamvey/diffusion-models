"""Общие функции статистики: группировка, z-нормировка, бутстрэп, перестановки."""
from __future__ import annotations

import numpy as np


def group_ids(*cols: np.ndarray) -> np.ndarray:
    """Плотные id по комбинации колонок."""
    key = np.zeros(len(cols[0]), dtype=np.int64)
    for c in cols:
        c = np.asarray(c)
        _, inv = np.unique(c, return_inverse=True)
        key = key * (inv.max() + 1) + inv
    return key


def zscore_by_group(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    """z-нормировка внутри группы."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    order = np.argsort(g, kind="stable")
    gs = g[order]
    xs = x[order]
    bounds = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = xs[a:b]
        sd = seg.std()
        out[order[a:b]] = (seg - seg.mean()) / (sd if sd > 1e-12 else 1.0)
    return out


def permute_within_group(x: np.ndarray, g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Перестановка значений внутри групп."""
    gorder = np.argsort(g, kind="stable")
    keys = rng.random(len(x))
    rorder = np.lexsort((keys, g))
    out = np.empty_like(x)
    out[rorder] = x[gorder]
    return out


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Стандартизованная разность средних."""
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if pooled < 1e-12:
        return 0.0
    return float((x.mean() - y.mean()) / pooled)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    return float((v[ok] * w[ok]).sum() / w[ok].sum())


def cluster_bootstrap(
    stat_fn, clusters: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Бутстрэп с ресемплингом кластеров; stat_fn(mask) -> число."""
    rng = np.random.default_rng(seed)
    point = stat_fn(np.ones(len(clusters), dtype=bool))
    uniq = np.unique(clusters)
    idx_by_cluster = {c: np.flatnonzero(clusters == c) for c in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        mask = np.zeros(len(clusters), dtype=bool)
        for c in pick:
            mask[idx_by_cluster[c]] = True
        v = stat_fn(mask)
        if np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def effect_by_group(
    value: np.ndarray, flag: np.ndarray, g: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Cohen's d по группам, (d, размер группы)."""
    order = np.argsort(g, kind="stable")
    gs, vs, fs = g[order], value[order], flag[order]
    bounds = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
    ds, ns = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        v, f = vs[a:b], fs[a:b]
        d = cohens_d(v[f], v[~f])
        ds.append(d)
        ns.append(b - a)
    return np.asarray(ds), np.asarray(ns)
