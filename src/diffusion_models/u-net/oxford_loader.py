import pathlib 
import numpy as np
import torch
import torchvision

from PIL import Image

def load_labels(
        path: pathlib.Path, 
        mask="annotations",
        name="test.txt" # trainval.txt"
):
    list = []
    with open(path / pathlib.Path(mask) / pathlib.Path(name)) as tf:
        for line in tf:
            list += [line.split()[0]]

    return list

def load_images(
        path: pathlib.Path, 
        names, 
        mask="images",
        name_prefix="",
        img_ext="jpg",
        resize=(128, 128),
        RGB=False
    ):

    list = []

    for name in names: 
        try:
            with Image.open(path / pathlib.Path(mask) / pathlib.Path(f"{name_prefix}{name}.{img_ext}")) as img:
                if RGB:
                    img = img.convert("RGB")

                if resize != None: 
                    img = img.resize(resize, resample=0)
                arr = np.array(img)

                if len(arr.shape) < 3:
                    arr = np.expand_dims(arr, axis=2)

                arr = np.permute_dims(arr, [2, 0, 1]).astype(np.float32)
                list.append(arr)
        except Exception as e:
            print(f"Couldn't load image: {e}")

    return list

class OxfordPetDataset(torch.utils.data.Dataset):

    def __init__(self, in_images, out_images, out_classes=3):
        self.in_images = np.array(in_images) / 255
        self.out_images = np.array(out_images)
        self.transfrom = torchvision.transforms.Compose([
            torchvision.transforms.Normalize(
                mean=torch.tensor(np.mean(self.in_images, axis=(0, 2, 3), keepdims=True)),
                std=torch.tensor(np.std(self.in_images, axis=(0, 2, 3), keepdims=True))
            )
        ])
        for img in self.out_images:
            img -= 1
        assert(len(in_images) == len(out_images))

    def __len__(self):
        return len(self.in_images)

    def __getitem__(self, index):
        input = self.transfrom(torch.tensor(np.expand_dims(self.in_images[index], axis=0))).squeeze(0)
        output = torch.tensor(self.out_images[index]).squeeze(0).long()
        return input, output