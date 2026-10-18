from .architecture import UNet
from .oxford_loader import *

import os 
import torch 

import matplotlib.pyplot as plt

DATASET_PATH=os.getenv("OXFORD_DATASET_PATH")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    model = UNet(in_channels=1, out_channels=2, start_channels=64, depth=2)
    labels = load_labels(DATASET_PATH, name="test.txt")
    imgs = load_images(DATASET_PATH, mask="annotations/trimaps", name_prefix="", names=labels[:2],img_ext="png")

    img = torch.tensor(imgs[0].astype(np.float32))
    model(img.unsqueeze(0))

if __name__ == "__main__":
    main()