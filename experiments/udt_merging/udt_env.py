"""Пути и sys.path для апстрима UDT."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # .../diffusion-models

UDT_DIR = os.path.join(ROOT, "third_party", "UDT")
CKPT_DEFAULT = os.path.join(ROOT, "checkpoints", "udt", "udt.pt")
CACHE_DIR = os.path.join(HERE, ".cache")
RESULTS_DIR = os.path.join(HERE, "results")


def add_udt_path() -> str:
    """Добавляет third_party/UDT в sys.path."""
    if UDT_DIR not in sys.path:
        sys.path.insert(0, UDT_DIR)
    return UDT_DIR


def ensure_dirs() -> None:
    for d in (CACHE_DIR, RESULTS_DIR):
        os.makedirs(d, exist_ok=True)

if __name__ == "__main__":
    print(f"HERE: {HERE}")
    print(f"ROOT: {ROOT}")
