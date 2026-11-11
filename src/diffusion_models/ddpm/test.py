from .model import Model
from ..utils import save_image_grid

import argparse
import os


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

    # validate and test
    p.add_argument("--path", default="out")
    p.add_argument("--examples", default=16, type=int)

    return p.parse_args()


def main():
    arg = parse_args()

    if not os.path.exists(arg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {arg.ckpt}")

    preprocess(arg)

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
        filename=results.filename,
        nrow=4,
        title="DDPM samples",
    )
    print(f"Saved samples to {os.path.join(arg.path, results.filename)}")


if __name__ == "__main__":
    main()
