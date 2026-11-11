from .data import load_cifar10
from .model import Model
from ..utils import reflect_study_results

import argparse
import os

import torch
from dotenv import load_dotenv

load_dotenv()

DEFAULT_DATA_ROOT = os.getenv("CIFAR10_PATH", "data/cifar10")


def parse_args():
    p = argparse.ArgumentParser()

    # model params
    p.add_argument("--ckpt", default="checkpoints/ddpm_last.pt", type=str)
    p.add_argument("--in_ch", default=3, type=int)
    p.add_argument("--start_ch", default=64, type=int)
    p.add_argument("--depth", default=3, type=int)
    p.add_argument("--time_emb", default=128, type=int)
    p.add_argument("--transpose", action="store_true")
    p.add_argument("--steps", default=1000, type=int)

    # training
    p.add_argument("--batch_size", default=16, type=int)
    p.add_argument("--workers", default=4, type=int)
    p.add_argument("--epoches", default=20, type=int)
    p.add_argument("--lr", default=2e-4, type=float)
    p.add_argument("--stop_threshold", default=10, type=int)
    p.add_argument("--seed", default=42, type=int)

    # data
    p.add_argument("--data_root", default=DEFAULT_DATA_ROOT, type=str)
    p.add_argument("--limit", default=None, type=int)
    p.add_argument("--image_size", default=32, type=int)

    # output
    p.add_argument("--path", default="out")

    return p.parse_args()


def main():
    arg = parse_args()

    if arg.image_size != 32:
        raise ValueError("CIFAR-10 images are 32x32, so --image_size must be 32.")

    os.makedirs(arg.path, exist_ok=True)
    torch.manual_seed(arg.seed)

    dataset_train = load_cifar10(arg.data_root, train=True, limit=arg.limit)
    dataset_val = load_cifar10(arg.data_root, train=False, limit=arg.limit)

    dl_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=arg.batch_size,
        shuffle=True,
        num_workers=arg.workers,
        pin_memory=True,
    )
    dl_val = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=arg.batch_size,
        shuffle=False,
        num_workers=arg.workers,
        pin_memory=True,
    )

    ddpm = Model(arg=arg)
    ddpm.prepare_study()

    results = ddpm.train(dl_train, dl_val)
    reflect_study_results(results)


if __name__ == "__main__":
    main()
