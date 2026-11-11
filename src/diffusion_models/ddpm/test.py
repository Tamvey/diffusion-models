from .data import load_cifar10
from .model import Model
from ..utils import save_image_grid, save_reconstruction_grid

import argparse
import os

import torch


def preprocess(arg):
    os.makedirs(arg.path, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()

    # model params
    p.add_argument("--ckpt", default="checkpoints/ddpm_best.pt", type=str)
    p.add_argument("--in_ch", default=3, type=int)
    p.add_argument("--start_ch", default=64, type=int)
    p.add_argument("--depth", default=3, type=int)
    p.add_argument("--time_emb", default=128, type=int)
    p.add_argument("--transpose", action="store_true")
    p.add_argument("--steps", default=1000, type=int)
    p.add_argument("--lr", default=2e-4, type=float)
    p.add_argument("--image_size", default=32, type=int)

    # data
    p.add_argument("--data_root", default=os.getenv("CIFAR10_PATH", "data/cifar10"), type=str)
    p.add_argument("--train", action="store_true", help="брать train-сплит вместо test")

    # validate and test
    p.add_argument("--path", default="out")
    p.add_argument("--examples", default=16, type=int)
    p.add_argument("--recon_examples", default=6, type=int)
    p.add_argument("--timestep", default=250, type=int)
    p.add_argument("--seed", default=42, type=int)

    return p.parse_args()


def main():
    arg = parse_args()

    if not os.path.exists(arg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {arg.ckpt}")
    if not 0 <= arg.timestep < arg.steps:
        raise ValueError(f"--timestep must be in [0, {arg.steps - 1}]")

    preprocess(arg)
    torch.manual_seed(arg.seed)

    ddpm = Model(arg=arg)
    ddpm.prepare_study()

    start_epoch, _ = ddpm.try_load_prev_chkpt()
    if start_epoch == 0:
        raise RuntimeError(
            "Could not load a compatible checkpoint. Retrain the model or pass a valid --ckpt."
        )

    results = ddpm.test(arg.examples)
    save_image_grid(
        results.examples,
        results.path,
        filename="ddpm_samples.png",
        nrow=4,
        title="DDPM samples",
    )
    print(f"Saved samples to {os.path.join(arg.path, 'ddpm_samples.png')}")

    dataset = load_cifar10(arg.data_root, train=arg.train, limit=arg.recon_examples)
    x0 = torch.stack([dataset[i] for i in range(len(dataset))]).to(ddpm.device)

    x_t, x0_hat, recon = ddpm.reconstruct(x0, arg.timestep)

    mse = torch.nn.functional.mse_loss
    print(
        f"t={arg.timestep} | MSE(x_t, x0)={mse(x_t, x0):.4f} | "
        f"MSE(x0_hat, x0)={mse(x0_hat, x0):.4f} | "
        f"MSE(recon, x0)={mse(recon, x0):.4f}"
    )

    save_reconstruction_grid(
        x0,
        x_t,
        x0_hat,
        recon,
        arg.path,
        filename="ddpm_reconstruction.png",
        timestep=arg.timestep,
        epoch=start_epoch - 1,
    )
    print(f"Saved reconstruction to {os.path.join(arg.path, 'ddpm_reconstruction.png')}")


if __name__ == "__main__":
    main()
