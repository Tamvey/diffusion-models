from .oxford_loader import *
from .model import Model
from ..utils import segmentation_example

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
    p.add_argument("--ckpt", default=None, type=str)
    p.add_argument("--in_ch", default=3, type=int)
    p.add_argument("--out_ch", default=3, type=int)
    p.add_argument("--start_ch", default=64, type=int)
    p.add_argument("--depth", default=3, type=int)
    p.add_argument("--transpose", default=False, type=bool)

    # train
    p.add_argument("--batch_size", default=64, type=int)
    p.add_argument("--workers", default=4, type=int)

    # validate and test
    p.add_argument("--path", default="out")
    p.add_argument("--examples", default=8, type=int)

    return p.parse_args()

def main():
    arg = parse_args()

    preprocess(arg)

    train_model = Model(arg=arg)
    train_model.prepare_study()
    dataset_test = load_dataset(DATASET_PATH, ["trainval.txt", "test.txt"], split=False)
    dl_test = torch.utils.data.DataLoader(
        dataset_test, 
        batch_size=arg.batch_size, 
        shuffle=False, 
        num_workers=arg.workers, 
        pin_memory=True)
    
    train_model.try_load_prev_chkpt()
    results = train_model.test(dl_test, arg.examples)
    print("Loss: %.4f, IoU: %.3f" % (results.loss, results.iou))
    segmentation_example(results)
    

if __name__ == "__main__":
    main()