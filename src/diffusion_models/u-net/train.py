from .architecture import UNet
from .oxford_loader import *

import os 
import torch 
import argparse


DATASET_PATH=os.getenv("OXFORD_DATASET_PATH")


def parse_args():
    p = argparse.ArgumentParser()

    # model params
    p.add_argument("--ckpt", default=None, type=str)
    p.add_argument("--in_ch", default=3, type=int)
    p.add_argument("--out_ch", default=3, type=int)
    p.add_argument("--start_ch", default=64, type=int)
    p.add_argument("--depth", default=3, type=int)
    p.add_argument("--transpose", default=False, type=bool)

    # labels
    p.add_argument("--label_filename", default="trainval.txt")

    # train
    p.add_argument("--batch_size", default=64, type=int)
    p.add_argument("--workers", default=4, type=int)
    p.add_argument("--epoches", default=20, type=int)

    return p.parse_args()

def _load_dataset(arg):
    labels = load_labels(DATASET_PATH, name=arg.label_filename)
    
    in_imgs = load_images(DATASET_PATH, mask="images", name_prefix="", names=labels, img_ext="jpg", RGB=True)
    out_imgs = load_images(DATASET_PATH, mask="annotations/trimaps", name_prefix="", names=labels, img_ext="png")

    dataset = OxfordPetDataset(
        in_images=in_imgs, 
        out_images=out_imgs
    )
    return dataset

def main():
    arg = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = UNet(
        in_channels=arg.in_ch, 
        out_channels=arg.out_ch, 
        start_channels=arg.start_ch, 
        depth=arg.depth, 
        use_transpose=arg.transpose).to(device)

    ckpt = None
    optim = torch.optim.AdamW(params=model.parameters())
    loss = torch.nn.CrossEntropyLoss()
    
    if arg.ckpt != None: 
        ckpt = torch.load(arg.ckpt, map_location=device)
        if ckpt != None and arg.in_ch == ckpt["config"]["in_channels"] and \
            arg.out_ch == ckpt["config"]["out_channels"] and \
            arg.start_ch == ckpt["config"]["start_channels"] and \
            arg.depth == ckpt["config"]["depth"] and \
            arg.transpose == ckpt["config"]["transpose"]:

            print(f"Loaded checkpoint: {arg.ckpt}")
            model.load_state_dict(ckpt["model"])
            optim.load_state_dict(ckpt["optimizer"])
        else:
            raise Exception("Couldn't load checkpoint: parameters of model not the same")

    dataset = _load_dataset(arg)
    dl = torch.utils.data.DataLoader(dataset, batch_size=arg.batch_size, shuffle=True, num_workers=arg.workers, pin_memory=True)

    epoches = arg.epoches
    last = float(ckpt["loss"]) if ckpt != None else 10**9

    start = ckpt["epoch"] + 1 if ckpt != None else 0
    for epoch in range(start, start + epoches):
        total_loss = 0
        for input, output in dl:
            input = input.to(device)
            output = output.to(device)

            optim.zero_grad()

            pred = model(input)
            err = loss(pred, output)
            err.backward()

            optim.step()

            total_loss += err.real.data

        if total_loss < last:
            last = total_loss
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optim.state_dict(),
                "loss": total_loss,
                "config": {
                    "in_channels" : arg.in_ch, 
                    "out_channels" : arg.out_ch, 
                    "start_channels" : arg.start_ch, 
                    "depth" : arg.depth, 
                    "transpose" : arg.transpose
                }
            }, "checkpoints/unet_last.pt")

        print(f"Epoch: {epoch}, Total loss: {total_loss}")

    

if __name__ == "__main__":
    main()