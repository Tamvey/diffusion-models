import pathlib 
import numpy as np
import torch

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
        resize=(128, 128)
    ):

    list = []

    for name in names: 
        try:
            with Image.open(path / pathlib.Path(mask) / pathlib.Path(f"{name_prefix}{name}.{img_ext}")) as img:
                if resize != None: 
                    img = img.resize(resize, resample=0)
                arr = np.array(img)

                if len(arr.shape) < 3:
                    arr = np.expand_dims(arr, axis=2)

                list.append(np.permute_dims(arr, [2, 0, 1]))
        except Exception as e:
            print(f"Couldn't load image: {e}")

    return list

class OxfordPetDataset(torch.utils.data.Dataset):
    def __init__(self, path: str):
        pass
    
    def __len__(self):
        pass

    def __getitem__(self, index):
        pass