"""Проверка перехвата на маленькой модели без чекпоинта и GPU."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import udt_env

udt_env.add_udt_path()

import models.UDT as M  # noqa: E402
from hooks import MergeRecorder  # noqa: E402
from sharpness import grad_energy_map, laplacian_var_map, sharpness_at  # noqa: E402


def tiny_model():
    return M.UDT(
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=64,
        decoder_hidden_size=64,
        depth=8,
        num_heads=4,
        num_seg=112,
        use_swiglu=False,
        use_partial_rope=False,
    ).eval()


def check_geometry():
    model = tiny_model()
    rec = MergeRecorder(model)
    x = torch.randn(2, 4, 32, 32)
    t = torch.tensor([0.5, 0.5])
    y = torch.tensor([0, 0])

    with rec:
        rec.reset(batch=2)
        with torch.inference_mode():
            out = model(x, t, y)

    assert out.shape == (2, 4, 32, 32), out.shape
    assert len(rec.events) == len(rec.merge_layers) > 0

    pos_len = rec.model.initial_T
    for ev in rec.events:
        assert ev.eligible_pos.shape == (2, ev.tokens_before // 2, 2)
        assert ev.absorbed.shape == (2, ev.tokens_before // 2)
        assert ev.absorbed.sum().item() == 2 * ev.r, (ev.absorbed.sum(), ev.r)
        assert ev.src_pos.shape == (2, ev.r, 2)
        assert ev.dst_pos.shape == (2, ev.r, 2)
        pos_len -= ev.r

    assert pos_len == 112, pos_len
    assert tuple(rec.pos.shape) == (2, 112, 2)

    assert rec.pos.min() >= 0 and rec.pos.max() <= 15
    for b in range(2):
        flat = rec.pos[b, :, 0] * 16 + rec.pos[b, :, 1]
        assert len(torch.unique(flat)) == len(flat), "потеряны/задублированы позиции"

    # на этом держится интерпретация H1
    for ev in rec.events:
        top = torch.topk(ev.eligible_sim, ev.r, dim=1).indices
        pred = torch.zeros_like(ev.absorbed)
        pred.scatter_(1, top, True)
        agree = (pred == ev.absorbed).float().mean().item()
        assert agree == 1.0, f"слой {ev.layer}: top-r совпал лишь на {agree:.3f}"

    assert M.bipartite_soft_matching is not rec._spy
    print(f"  geometry OK: {len(rec.events)} слоёв, 256 -> {pos_len} токенов")
    print("  selection OK: absorbed == top-r по sim на всех слоях")


def check_restore_on_error():
    model = tiny_model()
    orig = M.bipartite_soft_matching
    rec = MergeRecorder(model)
    try:
        with rec:
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert M.bipartite_soft_matching is orig
    print("  restore OK: перехват снимается даже при исключении")


def check_sharpness():
    flat = torch.zeros(3, 256, 256)
    assert laplacian_var_map(flat).abs().max() < 1e-6
    assert grad_energy_map(flat).abs().max() < 1e-6

    checker = torch.zeros(3, 256, 256)
    checker[:, 0:16, 0:16] = 1.0
    sm = laplacian_var_map(checker)
    gm = grad_energy_map(checker)
    assert sm.shape == (16, 16)
    assert gm.shape == (16, 16)
    assert sm[0, 0] > 1e-3, sm[0, 0]
    assert gm[0, 0] > 1e-3, gm[0, 0]
    assert sm[10, 10] < 1e-6

    pos = torch.tensor([[0, 0], [10, 10]])
    vals = sharpness_at(sm, pos)
    assert vals[0] > vals[1]
    print("  sharpness OK: обе карты 16x16, индексация работает")


if __name__ == "__main__":
    print("test_harness:")
    check_geometry()
    check_restore_on_error()
    check_sharpness()
    print("все проверки пройдены")
