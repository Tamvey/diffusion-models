"""Перехват слияний UDT без правки апстрима."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LayerEvent:
    layer: int
    r: int
    tokens_before: int
    eligible_pos: torch.Tensor
    absorbed: torch.Tensor
    eligible_sim: torch.Tensor
    src_pos: torch.Tensor
    dst_pos: torch.Tensor


class MergeRecorder:
    def __init__(self, model):
        if not hasattr(model, "r_schedule"):
            raise TypeError("Ожидается модель UDT (нет r_schedule)")
        self.model = model
        self.merge_layers = [i for i, r in enumerate(model.r_schedule) if r > 0]
        self.events: list[LayerEvent] = []
        self.pos: torch.Tensor | None = None
        self._mod = None
        self._orig = None
        self._ord = 0
        self._device = next(model.parameters()).device

    def __enter__(self) -> "MergeRecorder":
        import models.UDT as M

        self._mod = M
        self._orig = M.bipartite_soft_matching
        M.bipartite_soft_matching = self._spy
        return self

    def __exit__(self, *exc) -> bool:
        if self._mod is not None and self._orig is not None:
            self._mod.bipartite_soft_matching = self._orig
        return False

    def reset(self, batch: int = 1) -> None:
        w = int(round(self.model.initial_T**0.5))
        g = torch.arange(w, device=self._device)
        pos = torch.stack(torch.meshgrid(g, g, indexing="ij"), dim=-1)
        self.pos = pos.reshape(1, w * w, 2).float().expand(batch, -1, -1).contiguous()
        self.events = []
        self._ord = 0

    def _spy(self, metric, r):
        m_fn, u_fn, mask = self._orig(metric, r)
        if r <= 0 or self.pos is None:
            return m_fn, u_fn, mask

        # индексы слияния лежат в замыкании merge
        free = dict(
            zip(m_fn.__code__.co_freevars, [c.cell_contents for c in m_fn.__closure__])
        )
        src_idx = free["src_idx"][..., 0].long()
        dst_idx = free["dst_idx"][..., 0].long()
        unm_idx = free["unm_idx"][..., 0].long()

        B, T, _ = self.pos.shape
        a_pos, b_pos = self.pos[:, ::2], self.pos[:, 1::2]

        exp = 2
        src_pos = torch.gather(a_pos, 1, src_idx[..., None].expand(-1, -1, exp))
        dst_pos = torch.gather(b_pos, 1, dst_idx[..., None].expand(-1, -1, exp))
        absorbed = torch.zeros(B, a_pos.shape[1], dtype=torch.bool, device=self.pos.device)
        absorbed.scatter_(1, src_idx, True)

        self.events.append(
            LayerEvent(
                layer=self.merge_layers[self._ord],
                r=int(r),
                tokens_before=int(T),
                eligible_pos=a_pos,
                absorbed=absorbed,
                eligible_sim=self._max_sim(metric),
                src_pos=src_pos,
                dst_pos=dst_pos,
            )
        )
        self._ord += 1

        # после merge: сначала b, затем непоглощённые из a
        unm_pos = torch.gather(a_pos, 1, unm_idx[..., None].expand(-1, -1, exp))
        self.pos = torch.cat([b_pos, unm_pos], dim=1)
        return m_fn, u_fn, mask

    @staticmethod
    def _max_sim(metric: torch.Tensor) -> torch.Tensor:
        # так же, как в bipartite_soft_matching
        m = metric / metric.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        a, b = m[..., ::2, :], m[..., 1::2, :]
        return (a @ b.transpose(-1, -2)).max(dim=-1).values
