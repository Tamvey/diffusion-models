"""Локальная резкость патча 16x16 px для одного токена."""
from __future__ import annotations

import torch
import torch.nn.functional as F

_LAPLACE = torch.tensor(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
).view(1, 1, 3, 3)


def laplacian_var_map(img: torch.Tensor, grid: int = 16) -> torch.Tensor:
    """Дисперсия лапласиана по патчам, (grid, grid)."""
    if img.dim() != 3:
        raise ValueError(f"Ожидается (3,H,W), получено {tuple(img.shape)}")
    gray = img.mean(dim=0, keepdim=True).unsqueeze(0)
    kernel = _LAPLACE.to(device=img.device, dtype=img.dtype)
    lap = F.conv2d(gray, kernel, padding=1)
    patch_px = img.shape[-1] // grid
    patches = F.unfold(lap, kernel_size=patch_px, stride=patch_px)
    return patches.var(dim=1).reshape(grid, grid)


def grad_energy_map(img: torch.Tensor, grid: int = 16) -> torch.Tensor:
    """Средняя норма градиента по патчам."""
    gray = img.mean(dim=0, keepdim=True).unsqueeze(0)
    gx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1))
    gy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
    mag = (gx**2 + gy**2).sqrt()
    patch_px = img.shape[-1] // grid
    patches = F.unfold(mag, kernel_size=patch_px, stride=patch_px)
    return patches.mean(dim=1).reshape(grid, grid)


def sharpness_at(sharp_map: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Значения карты резкости в координатах токенов."""
    return sharp_map[pos[..., 0].long(), pos[..., 1].long()]
