import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_FOLDER = "cifar-10-batches-py"
CIFAR10_TRAIN_FILES = tuple(f"data_batch_{i}" for i in range(1, 6))
CIFAR10_TEST_FILES = ("test_batch",)


class CIFAR10Dataset(Dataset):

    def __init__(self, root="data/cifar10", train=True, limit=None):
        self.root = Path(root)
        self.train = train
        self.image_size = 32

        missing = [
            name for name in self._file_names
            if not (self._folder / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"CIFAR-10 is not available in {self._folder}.\n"
            )

        self.data, self.targets = self._load()

        if limit is not None:
            self.data = self.data[:limit]
            self.targets = self.targets[:limit]

    @property
    def _folder(self):
        return self.root / CIFAR10_FOLDER

    @property
    def _file_names(self):
        return CIFAR10_TRAIN_FILES if self.train else CIFAR10_TEST_FILES

    def _load(self):
        data_parts = []
        targets = []
        for name in self._file_names:
            with open(self._folder / name, "rb") as file:
                entry = pickle.load(file, encoding="latin1")
            data_parts.append(entry["data"])
            targets.extend(entry.get("labels", entry.get("fine_labels")))

        data = np.concatenate(data_parts, axis=0).reshape(-1, 3, 32, 32)
        return data, np.asarray(targets, dtype=np.int64)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        image = self.data[index].astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(image)


def load_cifar10(root="data/cifar10", train=True, limit=None):
    return CIFAR10Dataset(root=root, train=train, limit=limit)
