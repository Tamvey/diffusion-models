"""H2: проверяем, что пары src -> dst пространственно локальны."""
from __future__ import annotations

import argparse
import json

import numpy as np

import stats_utils as su

GRID = 16


def load(path: str):
    d = np.load(path, allow_pickle=False)
    return d, json.loads(str(d["meta"]))


def distances(sy, sx, dy, dx):
    return np.sqrt((sy - dy) ** 2 + (sx - dx) ** 2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--n_perm", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    d, meta = load(args.data)
    img = d["p_img"].astype(np.int64)
    t = d["p_t"].astype(np.float64)
    layer = d["p_layer"].astype(np.int64)
    sy = d["p_sy"].astype(np.float64)
    sx = d["p_sx"].astype(np.float64)
    dy = d["p_dy"].astype(np.float64)
    dx = d["p_dx"].astype(np.float64)
    dist = distances(sy, sx, dy, dx)

    grp = su.group_ids(img, np.round(t, 4), layer)
    uniq_img = np.unique(img)

    point = float(dist.mean())

    idx_by_img = {c: np.flatnonzero(img == c) for c in uniq_img}
    rng = np.random.default_rng(args.seed)
    boots = []
    for _ in range(args.n_boot):
        pick = rng.choice(uniq_img, size=len(uniq_img), replace=True)
        mask = np.concatenate([idx_by_img[c] for c in pick])
        boots.append(float(dist[mask].mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    # нуль: перемешиваем dst внутри группы
    rng = np.random.default_rng(args.seed + 1)
    null_means = []
    dist_null = None
    for i in range(args.n_perm):
        dy_p = su.permute_within_group(dy, grp, rng)
        dx_p = su.permute_within_group(dx, grp, rng)
        dn = distances(sy, sx, dy_p, dx_p)
        null_means.append(float(dn.mean()))
        if i == 0:
            dist_null = dn
    null_means = np.asarray(null_means)

    g = np.arange(GRID)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([yy.ravel(), xx.ravel()], -1)
    dm = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    random_expected = float(dm.mean())

    print("=== H2: пространственная локальность слияния ===")
    print(f"пар: {len(dist):,} | картинок: {len(uniq_img)}")
    print(f"среднее расстояние = {point:.3f} клетки  [95% CI {lo:.3f}, {hi:.3f}]")
    print(f"нуль (перестановка dst)        = {null_means.mean():.3f} ± {null_means.std():.3f}")
    print(f"равномерное случайное спаривание = {random_expected:.3f}")
    print(f"доля пар на расстоянии <= 1.5: {float((dist <= 1.5).mean()):.3f}")
    print(f"доля пар на расстоянии <= 2.5: {float((dist <= 2.5).mean()):.3f}")

    print("\n-- по слоям --")
    print(" layer  mean_d   CI_low  CI_high   null")
    for lv in sorted(set(layer.tolist())):
        m = layer == lv
        if m.sum() < 10:
            continue
        sub = dist[m]
        b = []
        imgs_l = np.unique(img[m])
        idx_by_img_l = {c: np.flatnonzero(img[m] == c) for c in imgs_l}
        r2 = np.random.default_rng(args.seed + 2)
        for _ in range(min(args.n_boot, 400)):
            pick = r2.choice(imgs_l, size=len(imgs_l), replace=True)
            mm = np.concatenate([idx_by_img_l[c] for c in pick])
            b.append(float(sub[mm].mean()))
        blo, bhi = np.percentile(b, [2.5, 97.5])
        print(f"  {lv:4d}  {sub.mean():6.2f}  {blo:6.2f}  {bhi:7.2f}   {null_means.mean():6.2f}")

    np.savez(
        args.data.replace(".npz", "_h2.npz"),
        dist=dist.astype(np.float32),
        dist_null=dist_null.astype(np.float32),
        layer=layer,
        img=img,
        null_means=null_means.astype(np.float32),
    )
    print(f"\nсохранено: {args.data.replace('.npz', '_h2.npz')}")


if __name__ == "__main__":
    main()
