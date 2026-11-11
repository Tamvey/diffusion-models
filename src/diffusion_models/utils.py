from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


@dataclass
class RunResults:
    loss: list[float]
    iou: list[float]
    path: str = None
    filename: str = None
    examples: list = None


def reflect_study_results(results: RunResults):
    has_iou = bool(results.iou)
    ncols = 2 if has_iou else 1

    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    epoches = list(range(len(results.loss)))
    axes[0].plot(epoches, results.loss)
    axes[0].set_title("Ошибка на валидации")
    axes[0].set_xlabel("Циклы обучения")
    axes[0].set_ylabel("Ошибка")

    if has_iou:
        axes[1].plot(epoches, results.iou)
        axes[1].set_title("Метрика на валидации")
        axes[1].set_xlabel("Циклы обучения")
        axes[1].set_ylabel("IoU")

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


def save_image_grid(images, path, filename="samples.png", nrow=8, title=None):
    images = images.detach().cpu()
    images = ((images + 1) / 2).clamp(0, 1)

    n = min(images.size(0), nrow * nrow)
    images = images[:n]
    ncol = min(nrow, n)
    nrows = (n + ncol - 1) // ncol

    fig, axes = plt.subplots(nrows, ncol, figsize=(ncol * 1.5, nrows * 1.5), squeeze=False)
    for idx in range(nrows * ncol):
        row, col = divmod(idx, ncol)
        axes[row][col].axis("off")
        if idx < n:
            image = images[idx].permute(1, 2, 0).numpy()
            if image.shape[2] == 1:
                image = image[..., 0]
            axes[row][col].imshow(image)

    if title:
        fig.suptitle(title)

    plt.tight_layout()
    path_to_save = Path(path) / Path(filename)
    path_to_save.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path_to_save.absolute())
    plt.close(fig)


def save_reconstruction_grid(
    originals,
    noisy,
    estimates,
    reconstructions,
    path,
    filename="reconstruction.png",
    timestep=None,
    epoch=None,
):
    originals = originals.detach().cpu()
    noisy = noisy.detach().cpu()
    estimates = estimates.detach().cpu()
    reconstructions = reconstructions.detach().cpu()

    columns = [
        ("Оригинал", originals),
        (f"Шум t={timestep}" if timestep is not None else "Шум", noisy),
        ("Оценка x₀", estimates),
        ("Восстановление", reconstructions),
    ]

    n = originals.size(0)
    fig, axes = plt.subplots(
        n, len(columns), figsize=(2.4 * len(columns), 2.4 * n), squeeze=False
    )
    for i in range(n):
        for j, (title, images) in enumerate(columns):
            ax = axes[i][j]
            image = ((images[i] + 1) / 2).clamp(0, 1).permute(1, 2, 0).numpy()
            if image.shape[2] == 1:
                image = image[..., 0]
            ax.imshow(image)
            ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=11)

    title = "DDPM: оригинал -> зашумление -> восстановление"
    if epoch is not None:
        title += f" (epoch {epoch})"
    fig.suptitle(title, fontsize=13)

    plt.tight_layout()
    path_to_save = Path(path) / Path(filename)
    path_to_save.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path_to_save.absolute(), dpi=150, bbox_inches="tight")
    plt.close(fig)


def count_iou(pred, y, num_classes=3):
    pred_labels = torch.argmax(pred, dim=1)  # [N, H, W]

    ious = []
    for cls in range(num_classes):
        pred_mask = (pred_labels == cls)
        true_mask = (y == cls)

        intersection = (pred_mask & true_mask).sum().item()
        union = (pred_mask | true_mask).sum().item()

        if union == 0:
            continue
        ious.append(intersection / union)

    return sum(ious) / len(ious) if ious else 0.0
