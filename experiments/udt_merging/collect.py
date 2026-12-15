"""Сбор данных для H1 и H2 по сетке t.

Для каждого (image, t): x_t = (1-t)*x0 + t*eps, один forward UDT,
запись позиций, absorbed, резкости, sim и пар src -> dst.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

import udt_env

udt_env.add_udt_path()

from data import default_parquet, load_parquet_images  # noqa: E402
from hooks import MergeRecorder  # noqa: E402
from sharpness import grad_energy_map, laplacian_var_map, sharpness_at  # noqa: E402


def build_model(ckpt: str, device: str):
    from models.UDT import UDT_XL_2

    model = UDT_XL_2(
        input_size=32,
        num_classes=1000,
        num_seg=112,
        use_swiglu=False,
        use_partial_rope=False,
        use_rmsnorm=False,
        qk_norm=False,
        attn_drop=0.0,
        proj_drop=0.0,
    )
    loaded_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = loaded_ckpt["ema"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def encode_latents(images: torch.Tensor, device: str, batch: int = 8) -> torch.Tensor:
    from diffusers.models import AutoencoderKL

    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()
    out = []
    with torch.inference_mode():
        for chunk in images.split(batch):
            lat = vae.encode(chunk.to(device)).latent_dist.mean
            out.append((lat * 0.18215).cpu())
    del vae
    torch.cuda.empty_cache()
    return torch.cat(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=udt_env.CKPT_DEFAULT)
    p.add_argument("--n_images", type=int, default=200)
    p.add_argument("--t_grid", type=str, default="0.9,0.7,0.5,0.3,0.1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=1, help="пока поддерживается только 1")
    p.add_argument("--out", default=os.path.join(udt_env.RESULTS_DIR, "run01.npz"))
    p.add_argument("--parquet", default=default_parquet())
    p.add_argument("--no_vae", action="store_true", help="случайные латенты (smoke-тест)")
    args = p.parse_args()

    if args.batch != 1:
        raise SystemExit("batch=1: индексация событий рассчитана на одну картинку")

    udt_env.ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_grid = [float(x) for x in args.t_grid.split(",")]
    print(f"device={device} | images={args.n_images} | t={t_grid}")

    model = build_model(args.ckpt, device)
    rec = MergeRecorder(model)
    print(f"merge layers: {rec.merge_layers}")

    images, labels = load_parquet_images(args.parquet, args.n_images, seed=args.seed)
    if args.no_vae:
        g = torch.Generator().manual_seed(args.seed)
        latents = torch.randn(len(images), 4, 32, 32, generator=g)
    else:
        print("кодирую изображения в латенты (VAE)...")
        latents = encode_latents(images, device)

    sharp_maps = torch.stack([laplacian_var_map(im) for im in images])
    grad_maps = torch.stack([grad_energy_map(im) for im in images])

    rows = {k: [] for k in (
        "img", "t", "layer", "py", "px", "sharp", "sharp_grad", "sim", "absorbed"
    )}
    pairs = {k: [] for k in ("img", "t", "layer", "sy", "sx", "dy", "dx", "dist")}

    t_start = time.time()
    with rec, torch.inference_mode():
        for i in range(len(images)):
            g = torch.Generator().manual_seed(args.seed * 100_003 + i)
            eps = torch.randn(1, 4, 32, 32, generator=g)
            x0 = latents[i : i + 1]
            y = labels[i : i + 1].to(device)
            for t in t_grid:
                x_t = ((1.0 - t) * x0 + t * eps).to(device)
                rec.reset(batch=1)
                model(x_t, torch.tensor([t], device=device), y)

                for ev in rec.events:
                    pos = ev.eligible_pos[0].long().cpu()
                    sharp = sharpness_at(sharp_maps[i], pos).numpy()
                    sharp_grad = sharpness_at(grad_maps[i], pos).numpy()
                    rows["img"].append(np.full(len(pos), i, dtype=np.int32))
                    rows["t"].append(np.full(len(pos), t, dtype=np.float32))
                    rows["layer"].append(np.full(len(pos), ev.layer, dtype=np.int16))
                    rows["py"].append(pos[:, 0].numpy().astype(np.int8))
                    rows["px"].append(pos[:, 1].numpy().astype(np.int8))
                    rows["sharp"].append(sharp.astype(np.float32))
                    rows["sharp_grad"].append(sharp_grad.astype(np.float32))
                    rows["sim"].append(ev.eligible_sim[0].cpu().numpy().astype(np.float32))
                    rows["absorbed"].append(ev.absorbed[0].cpu().numpy())

                    sp = ev.src_pos[0].long().cpu().numpy()
                    dp = ev.dst_pos[0].long().cpu().numpy()
                    pairs["img"].append(np.full(len(sp), i, dtype=np.int32))
                    pairs["t"].append(np.full(len(sp), t, dtype=np.float32))
                    pairs["layer"].append(np.full(len(sp), ev.layer, dtype=np.int16))
                    pairs["sy"].append(sp[:, 0].astype(np.int8))
                    pairs["sx"].append(sp[:, 1].astype(np.int8))
                    pairs["dy"].append(dp[:, 0].astype(np.int8))
                    pairs["dx"].append(dp[:, 1].astype(np.int8))
                    pairs["dist"].append(np.linalg.norm(sp - dp, axis=1).astype(np.float32))

            if (i + 1) % 25 == 0 or i == len(images) - 1:
                el = time.time() - t_start
                print(f"  {i + 1}/{len(images)} | {el:.1f}s | {el / (i + 1):.2f}s/img")

    arrays = {k: np.concatenate(v) for k, v in rows.items()}
    p_arrays = {("p_" + k): np.concatenate(v) for k, v in pairs.items()}
    meta = {
        "ckpt": os.path.basename(args.ckpt),
        "n_images": args.n_images,
        "t_grid": t_grid,
        "seed": args.seed,
        "num_seg": model.num_seg,
        "merge_layers": rec.merge_layers,
        "sharpness": ["laplacian_var", "grad_energy"],
        "no_vae": args.no_vae,
    }
    arrays.update(p_arrays)
    arrays["meta"] = np.array(json.dumps(meta))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **arrays)
    print(f"сохранено: {args.out} | строк: {len(arrays['img'])} | пар: {len(arrays['p_img'])}")


if __name__ == "__main__":
    main()
