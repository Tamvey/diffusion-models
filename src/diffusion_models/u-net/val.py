from .architecture import UNet
from .oxford_loader import *

import os 
import torch 
import argparse

import matplotlib.pyplot as plt
import PIL

DATASET_PATH=os.getenv("OXFORD_DATASET_PATH")


def parse_args():
    p = argparse.ArgumentParser()

    # model params
    p.add_argument("--ckpt", default="checkpoints/unet_last.pt")

    # labels
    p.add_argument("--label_filename", default="test.txt")

    # train
    p.add_argument("--batch_size", default=64, type=int)
    p.add_argument("--workers", default=4, type=int)

    # visualization
    p.add_argument("--n_show", default=4, type=int)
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

def _get_image(pred: torch.Tensor):
    pred = pred.argmax(dim=1)
    pred = np.squeeze(pred.numpy().astype(np.uint8), axis=0)

    return PIL.Image.fromarray(pred)

def main():
    arg = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = None 
    try:
        ckpt = torch.load(arg.ckpt, map_location=device)
    except Exception as e:
        raise Exception("Checkpoint has not been loaded")

    try:
        model = UNet(
            in_channels=ckpt["config"]["in_channels"], 
            out_channels=ckpt["config"]["out_channels"], 
            start_channels=ckpt["config"]["start_channels"], 
            depth=ckpt["config"]["depth"],
            use_transpose=ckpt["config"]["transpose"]).to(device)
        model.load_state_dict(ckpt["model"])
    except Exception as e:
        raise Exception("Could not create model")

    dataset = _load_dataset(arg)
    dl = torch.utils.data.DataLoader(dataset, batch_size=arg.batch_size, shuffle=False, num_workers=arg.workers, pin_memory=True)

    n_show = arg.n_show

    fig, axes = plt.subplots(n_show, 3, figsize=(9, 3 * n_show), squeeze=False)

    class_names = ["животное", "фон", "граница"]
    num_classes = len(class_names)
    inter = np.zeros(num_classes)   
    union = np.zeros(num_classes)  
    model.eval()
    shown = 0
    with torch.no_grad():
        for (i, (input, output)) in enumerate(dl):
            pred = model(input.to(device)).argmax(dim=1).cpu()

            for cls in range(num_classes):
                mask_pred = pred == cls         
                mask_gt = output == cls         
                inter[cls] += (mask_pred & mask_gt).sum().item()
                union[cls] += (mask_pred | mask_gt).sum().item()

            if shown < n_show:
                initial = dataset.in_images[i * arg.batch_size]    
                initial = np.transpose(initial, [1, 2, 0])

                axes[shown, 0].imshow(initial)
                axes[shown, 1].imshow(output[0].numpy(), vmin=0, vmax=2, interpolation="nearest")
                axes[shown, 2].imshow(pred[0].numpy(), vmin=0, vmax=2, interpolation="nearest")
                for col, title in enumerate(["картинка", "разметка", "предсказание"]):
                    axes[shown, col].set_title(title)
                    axes[shown, col].axis("off")
                shown += 1

    iou = inter / np.maximum(union, 1)
    for cls, name in enumerate(class_names):
        print(f"IoU {name}: {iou[cls]:.4f}")
    print(f"mIoU: {iou.mean():.4f}")

    plt.tight_layout()
    plt.savefig("checkpoints/val_predictions.png")
    plt.close(fig)

if __name__ == "__main__":
    main()