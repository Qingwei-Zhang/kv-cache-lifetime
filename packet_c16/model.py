"""轻量多任务模型：回归 remaining + 分类 windowed hit + 非零 hurdle。

约束目标：参数量 ≤ 100K。
v4：观察窗统计 extra、注意力池化、remaining>0 头。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChunkLifetimeNet(nn.Module):
    def __init__(
        self,
        traj_ch: int = 11,
        meta_ch: int = 11,
        extra_ch: int = 8,
        obs: int = 16,
        hidden: int = 96,
        traj_dim: int = 64,
        meta_dim: int = 24,
        extra_dim: int = 16,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.obs = obs
        self.in_proj = nn.Sequential(
            nn.Linear(traj_ch, traj_dim),
            nn.LayerNorm(traj_dim),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=traj_dim,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
        )
        self.pool_attn = nn.Linear(hidden, 1)
        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_ch, meta_dim),
            nn.LayerNorm(meta_dim),
            nn.ReLU(inplace=True),
        )
        self.extra_mlp = nn.Sequential(
            nn.Linear(extra_ch, extra_dim),
            nn.LayerNorm(extra_dim),
            nn.ReLU(inplace=True),
        )
        fuse_in = hidden * 2 + meta_dim + extra_dim
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.reg_head = nn.Linear(hidden, 1)
        self.cls_head = nn.Linear(hidden, 1)
        self.nz_head = nn.Linear(hidden, 1)

    def forward(
        self,
        traj: torch.Tensor,
        traj_mask: torch.Tensor,
        meta: torch.Tensor,
        extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            reg: [N]  remaining（线性空间，≥0）
            cls: [N]  windowed-hit logits
            nz:  [N]  remaining>0 logits
        """
        x = self.in_proj(traj)
        lengths = traj_mask.sum(dim=1).clamp(min=1).long()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, h = self.gru(packed)
        h_last = h.squeeze(0)
        seq, _ = nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=traj.size(1)
        )
        mask = traj_mask.unsqueeze(-1).clamp(0, 1)
        logits = self.pool_attn(seq)
        logits = logits.masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(logits, dim=1)
        h_attn = (seq * w).sum(dim=1)

        m = self.meta_mlp(meta)
        if extra is None:
            extra = traj.new_zeros(traj.size(0), 8)
        e = self.extra_mlp(extra)
        z = self.fuse(torch.cat([h_last, h_attn, m, e], dim=-1))
        reg = F.softplus(self.reg_head(z).squeeze(-1))
        cls = self.cls_head(z).squeeze(-1)
        nz = self.nz_head(z).squeeze(-1)
        return reg, cls, nz


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(**kwargs) -> ChunkLifetimeNet:
    model = ChunkLifetimeNet(**kwargs)
    n = count_parameters(model)
    if n > 100_000:
        raise ValueError(f"参数量 {n:,} 超过 100K 约束")
    return model
