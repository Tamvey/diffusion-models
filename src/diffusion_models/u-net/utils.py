from dataclasses import dataclass
from pathlib import Path 

import matplotlib.pyplot as plt
import PIL
import numpy as np

# better to generalize in seperate module to use everywhere
@dataclass 
class RunResults:
    loss: list[float]
    iou: list[float]
    path: str = None
    filename: str = None
    examples: list = None

def reflect_study_results(results: RunResults):
    fig, axis = plt.subplots(1, 2, figsize=(10, 6))

    epoches = list(range(len(results.loss)))
    axis[0].plot(epoches, results.loss)
    axis[1].plot(epoches, results.iou)

    axis[0].set_title("Ошибка обучения на валидации")
    axis[1].set_title("Метрика на валидации")

    axis[0].set_xlabel("Циклы обучения")
    axis[1].set_xlabel("Циклы обучения")

    axis[0].set_ylabel("Ошибка")
    axis[1].set_ylabel("IoU")

    path_to_save = Path(results.path) / Path(results.filename)
    path_to_save.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path_to_save.absolute())
    plt.close(fig)


def segmentation_example(results: RunResults):
    n = len(results.examples)
    fig, axes = plt.subplots(n, 2, figsize=(10, 4 * n))
    
    for i, (pred, y) in enumerate(results.examples):

        if hasattr(pred, "cpu"):
            pred = pred.detach().cpu().numpy()
        if hasattr(y, "cpu"):
            y = y.detach().cpu().numpy()
        
        if pred.ndim == 3:
            pred = pred.argmax(axis=0)  # [H, W]
        
        pred = pred.astype(np.uint8)
        y = y.astype(np.uint8)
        
        axes[i, 0].imshow(pred, cmap="viridis")
        axes[i, 0].set_title("Prediction")
        axes[i, 0].axis("off")
        
        axes[i, 1].imshow(y, cmap="viridis")
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis("off")
    
    plt.tight_layout()
    path_to_save = Path(results.path) / Path(results.filename)
    path_to_save.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path_to_save.absolute(), dpi=150, bbox_inches="tight")
    plt.close(fig)