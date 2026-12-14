"""ImageNet val: локальный parquet и кэш тензоров."""
from __future__ import annotations

import io
import os

import torch
import torchvision.transforms as T
from PIL import Image

import udt_env

_MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)


def _to_pil(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        return Image.open(io.BytesIO(value["bytes"]))
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    raise TypeError(f"Неизвестный формат изображения: {type(value)}")


def load_parquet_images(
    parquet_path: str, n: int, seed: int = 0, size: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """(images, labels), images в [-1, 1]."""
    import pyarrow.parquet as pq

    cache = os.path.join(udt_env.CACHE_DIR, f"images_{n}_{seed}_{size}.pt")
    if os.path.exists(cache):
        blob = torch.load(cache, weights_only=False)
        return blob["images"], blob["labels"]

    pf = pq.ParquetFile(parquet_path)
    pool: list[tuple[Image.Image, int]] = []
    need = max(n * 2, n)
    for rg in range(pf.num_row_groups):
        table = pf.read_row_group(rg, columns=["image", "label"])
        imgs = table.column("image").to_pylist()
        labels = table.column("label").to_pylist()
        pool.extend(zip(imgs, labels))
        if len(pool) >= need:
            break
    if len(pool) < n:
        raise RuntimeError(f"В шарде только {len(pool)} изображений, нужно {n}")

    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(pool), generator=g)[:n].tolist()

    tf = T.Compose(
        [
            T.Resize(size, antialias=True),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )

    images, labels_out = [], []
    for i in idx:
        img, lab = pool[i]
        images.append(tf(_to_pil(img).convert("RGB")))
        labels_out.append(int(lab))

    images_t = torch.stack(images)
    labels_t = torch.tensor(labels_out, dtype=torch.long)

    os.makedirs(udt_env.CACHE_DIR, exist_ok=True)
    torch.save({"images": images_t, "labels": labels_t}, cache)
    return images_t, labels_t


def default_parquet() -> str:
    return os.path.join(
        udt_env.CACHE_DIR, "data", "val-00000-of-00002-b5248be478d25e41.parquet"
    )
