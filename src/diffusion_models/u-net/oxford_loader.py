import pathlib 
import numpy as np
import torch
import torchvision

from PIL import Image
from sklearn.model_selection import train_test_split

def load_labels(
    path: pathlib.Path, 
    mask="annotations",
    name="test.txt" # trainval.txt"
):
    list = []
    labels_path = path / pathlib.Path(mask) / pathlib.Path(name)
    with open(labels_path) as tf:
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
            img_path = path / pathlib.Path(mask) / pathlib.Path(f"{name_prefix}{name}.{img_ext}")
            with Image.open(img_path) as img:
                if RGB:
                    img = img.convert("RGB")
                if resize: 
                    img = img.resize(resize, resample=0)
                arr = np.array(img)
                if len(arr.shape) < 3:
                    arr = np.expand_dims(arr, axis=2)
                arr = np.permute_dims(arr, [2, 0, 1]).astype(np.float32)
                list.append(arr)
        except Exception as e:
            print(f"Couldn't load image: {e}")
    return list

def _split(images, labels):
    x_train, x_val, y_train, y_val = train_test_split(
        images, labels,
        test_size=.2
    )
    return [(x_train, y_train), (x_val, y_val)]

def load_dataset(dataset_path, label_file_names, split=None):
    trainval_labels = load_labels(dataset_path, name=label_file_names[0])
    test_labels = load_labels(dataset_path, name=label_file_names[1])
    
    train_val_in_imgs = load_images(dataset_path, mask="images", name_prefix="", names=trainval_labels, img_ext="jpg", RGB=True)
    train_val_out_imgs = load_images(dataset_path, mask="annotations/trimaps", name_prefix="", names=trainval_labels, img_ext="png")

    test_in_imgs = load_images(dataset_path, mask="images", name_prefix="", names=test_labels, img_ext="jpg", RGB=True)
    test_out_imgs = load_images(dataset_path, mask="annotations/trimaps", name_prefix="", names=test_labels, img_ext="png")

    splitted = _split(train_val_in_imgs, train_val_out_imgs)

    train_imgs = np.array(splitted[0][0]) / 255
    mean = np.mean(train_imgs, axis=(0, 2, 3), keepdims=True)
    std = np.std(train_imgs, axis=(0, 2, 3), keepdims=True)
    
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Normalize(
            mean=torch.tensor(mean),
            std=torch.tensor(std)
        )
    ])

    dataset_train, dataset_val = [
        OxfordPetDataset(
            in_images=in_i, 
            out_images=out_i, 
            transform=transform
        ) for in_i, out_i in splitted]
  

    if split:
        return dataset_train, dataset_val
    return OxfordPetDataset(
        in_images=test_in_imgs, 
        out_images=test_out_imgs, 
        transform=transform
    ) 

    

class OxfordPetDataset(torch.utils.data.Dataset):

    def __init__(self, in_images, out_images, transform, out_classes=3):
        self.in_images = np.array(in_images) / 255
        self.out_images = np.array(out_images)
        self.transfrom = transform
        for img in self.out_images:
            img -= 1
        assert(len(in_images) == len(out_images))

    def __len__(self):
        return len(self.in_images)

    def __getitem__(self, index):
        input = self.transfrom(torch.tensor(np.expand_dims(self.in_images[index], axis=0))).squeeze(0)
        output = torch.tensor(self.out_images[index]).squeeze(0).long()
        return input, output