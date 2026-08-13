"""轻量多任务模型：回归 lifetime + 分类 windowed hit。

约束目标：参数量 ≤ 100K。
输入按 chunk 独立编码（traj 时序 + meta 静态）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ChunkLifetimeNet(nn.Module):
    def __init__(
        self,
        traj_ch: int = 11,
        meta_ch: int = 11,
        obs: int = 16,
        hidden: int = 48,
        traj_dim: int = 32,
        meta_dim: int = 16,
    ):
        super().__init__()
        self.obs = obs
        self.in_proj = nn.Linear(traj_ch, traj_dim)
        self.gru = nn.GRU(
            input_size=traj_dim,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
        )
        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_ch, meta_dim),
            nn.ReLU(inplace=True),
        )
        fuse_in = hidden + meta_dim
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.reg_head = nn.Linear(hidden, 1)
        self.cls_head = nn.Linear(hidden, 1)

    def forward(
        self,
        traj: torch.Tensor,
        traj_mask: torch.Tensor,
        meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            traj:      [N, T, Ct]
            traj_mask: [N, T]  1=valid
            meta:      [N, Cm]
        Returns:
            reg: [N]  预测 lifetime（线性空间，非 log）
            cls: [N]  logits
        """
        x = self.in_proj(traj)  # [N, T, D]
        lengths = traj_mask.sum(dim=1).clamp(min=1).long()
        # pack 以忽略无效步
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.gru(packed)  # h: [1, N, H]
        h = h.squeeze(0)
        m = self.meta_mlp(meta)
        z = self.fuse(torch.cat([h, m], dim=-1))
        reg = self.reg_head(z).squeeze(-1)
        cls = self.cls_head(z).squeeze(-1)
        # lifetime 非负；用 softplus 稳一点
        reg = torch.nn.functional.softplus(reg)
        return reg, cls


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(**kwargs) -> ChunkLifetimeNet:
    model = ChunkLifetimeNet(**kwargs)
    n = count_parameters(model)
    if n > 100_000:
        raise ValueError(f"参数量 {n:,} 超过 100K 约束")
    return model
