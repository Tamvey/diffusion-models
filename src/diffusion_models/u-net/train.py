from .oxford_loader import *
from .model import Model
from ..utils import reflect_study_results

import os 
import torch 
import argparse

from dotenv import load_dotenv

load_dotenv()

DATASET_PATH=os.getenv("OXFORD_DATASET_PATH")

def preprocess(arg):
    os.makedirs(arg.path, exist_ok=True)

def parse_args():
    p = argparse.ArgumentParser()

    # model params
    p.add_argument("--ckpt", default="checkpoints/unet_last.pt", type=str)
    p.add_argument("--in_ch", default=3, type=int)
    p.add_argument("--out_ch", default=3, type=int)
    p.add_argument("--start_ch", default=64, type=int)
    p.add_argument("--depth", default=3, type=int)
    p.add_argument("--transpose", default=False, type=bool)

    # train
    p.add_argument("--batch_size", default=64, type=int)
    p.add_argument("--workers", default=4, type=int)
    p.add_argument("--epoches", default=20, type=int)
    p.add_argument("--stop_threshold", default=10, type=int)

    # validate and test
    p.add_argument("--path", default="out")

    return p.parse_args()

def main():
    arg = parse_args()

    preprocess(arg)

    train_model = Model(arg=arg)
    train_model.prepare_study()
    dataset_train, dataset_val = load_dataset(DATASET_PATH, ["trainval.txt", "test.txt"], split=True)
    dl_train = torch.utils.data.DataLoader(
        dataset_train, 
        batch_size=arg.batch_size, 
        shuffle=True, 
        num_workers=arg.workers, 
        pin_memory=True)
    dl_val = torch.utils.data.DataLoader(
        dataset_val, 
        batch_size=arg.batch_size, 
        shuffle=True, 
        num_workers=arg.workers, 
        pin_memory=True)
    
    results = train_model.train(dl_train, dl_val)
    reflect_study_results(results)
    

if __name__ == "__main__":
    main()