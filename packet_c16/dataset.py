"""按样本组织的 Dataset；支持 max_samples 冒烟与按 split 流式装载。

支持两类回归目标：
- lifetime: last_hit - first_seen（数据包默认标签，全寿命）
- remaining: max(0, last_hit - score_time)（更贴近「决策/写盘时刻的剩余寿命」）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def compute_extra_features(sample: dict) -> np.ndarray:
    """观察窗统计 + 决策时刻信息，补足 GRU 不易显式看到的量。

    通道：hit 率、窗内最后一次 hit 位置、mean/max attn、尾部 hit、
    score_time、剩余地平线、相邻 chunk hit 率。
    """
    traj = np.asarray(sample["traj"], dtype=np.float32)
    mask = np.asarray(sample["traj_mask"], dtype=np.float32)
    st = np.asarray(sample["score_time"], dtype=np.float32)
    c, t, _ = traj.shape
    hit = traj[:, :, 2] * mask
    norm = traj[:, :, 0]
    obs_len = mask.sum(axis=1).clip(min=1.0)
    hit_rate = hit.sum(axis=1) / obs_len
    has_hit = hit.sum(axis=1) > 0
    last_idx = (hit > 0.5) * np.arange(t, dtype=np.float32)[None, :]
    last_idx = last_idx.max(axis=1)
    last_frac = np.where(has_hit, last_idx / np.maximum(obs_len - 1.0, 1.0), 0.0)
    mean_n = (norm * mask).sum(axis=1) / obs_len
    max_n = np.max(np.where(mask > 0, norm, -1e9), axis=1)
    max_n = np.where(max_n < -1e8, 0.0, max_n)
    # 最后 4 个有效步的 hit 率
    tail = np.zeros(c, dtype=np.float32)
    for i in range(c):
        L = int(obs_len[i])
        if L <= 0:
            continue
        sl = slice(max(0, L - 4), L)
        tail[i] = hit[i, sl].mean()
    st_n = np.clip(st, 0.0, 63.0) / 63.0
    horizon = np.clip(63.0 - st, 0.0, 63.0) / 63.0
    neigh = np.zeros(c, dtype=np.float32)
    if c > 1:
        neigh[1:] += hit_rate[:-1]
        neigh[:-1] += hit_rate[1:]
        if c > 2:
            neigh[1:-1] *= 0.5
    return np.stack(
        [
            hit_rate,
            last_frac.astype(np.float32),
            mean_n,
            max_n.astype(np.float32),
            tail,
            st_n.astype(np.float32),
            horizon.astype(np.float32),
            neigh,
        ],
        axis=1,
    ).astype(np.float32)


def compute_remaining_y(sample: dict) -> tuple[np.ndarray, np.ndarray]:
    """在 score_time 预测剩余寿命。

    score_time ≈ birth+obs，对应「观察窗结束后做卸载/保留决策」的代理时刻。
    remaining = 0 表示决策时已不再会被命中（含从未 hit）。
    截尾：last_hit 落在序列地平线 T-1=63。
    """
    st = np.asarray(sample["score_time"], dtype=np.float32)
    lh = np.asarray(sample["last_hit_step"], dtype=np.float32)
    never = lh < 0
    rem = np.where(never, 0.0, np.maximum(0.0, lh - st)).astype(np.float32)
    rem_censor = (lh >= 63).astype(np.int64)
    return rem, rem_censor


class ChunkSampleDataset(Dataset):
    """每个 item 是一条对话样本的全部 chunk。"""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        max_samples: int | None = None,
        verbose: bool = True,
        target: str = "remaining",
    ):
        if target not in {"lifetime", "remaining"}:
            raise ValueError(f"unknown target={target}")
        data_dir = Path(data_dir)
        meta_blob = torch.load(
            data_dir / "splits_dims_meta.pt", map_location="cpu", weights_only=False
        )
        wanted = list(meta_blob["splits"][split])
        if max_samples is not None:
            wanted = wanted[:max_samples]
        wanted_set = set(wanted)

        samples: dict[str, dict] = {}
        part_files = sorted(data_dir.glob("part_*.pt"))
        for pf in part_files:
            if len(samples) >= len(wanted_set):
                break
            if verbose:
                print(f"[dataset] reading {pf.name} ...", flush=True)
            part = torch.load(pf, map_location="cpu", weights_only=False)
            for sid in list(wanted_set - samples.keys()):
                if sid in part:
                    samples[sid] = part[sid]
            del part
            if verbose:
                print(f"  have {len(samples)}/{len(wanted_set)}", flush=True)

        missing = [sid for sid in wanted if sid not in samples]
        if missing:
            raise KeyError(f"缺少 {len(missing)} 个样本，例如: {missing[:3]}")

        self.ids = wanted
        self.samples = samples
        self.dims = meta_blob["dims"]
        self.target = target

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[self.ids[idx]]
        if self.target == "remaining":
            y, y_censor = compute_remaining_y(s)
        else:
            y = np.asarray(s["lifetime_y"], dtype=np.float32)
            y_censor = np.asarray(s["lifetime_censored"], dtype=np.int64)

        return {
            "traj": torch.as_tensor(np.asarray(s["traj"]), dtype=torch.float32),
            "traj_mask": torch.as_tensor(np.asarray(s["traj_mask"]), dtype=torch.float32),
            "meta": torch.as_tensor(np.asarray(s["meta"]), dtype=torch.float32),
            "label": torch.as_tensor(np.asarray(s["label"]), dtype=torch.float32),
            "censor": torch.as_tensor(np.asarray(s["censor"]), dtype=torch.long),
            # 统一字段名，便于 train.py；语义由 target 决定
            "lifetime_y": torch.as_tensor(y, dtype=torch.float32),
            "lifetime_censored": torch.as_tensor(y_censor, dtype=torch.long),
            "score_time": torch.as_tensor(np.asarray(s["score_time"]), dtype=torch.long),
            "extra": torch.as_tensor(compute_extra_features(s), dtype=torch.float32),
        }


def collate_flatten(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """把一个 batch 内多条样本的 chunk 拼成 [N_chunks, ...]。"""
    keys = batch[0].keys()
    out = {}
    for k in keys:
        out[k] = torch.cat([b[k] for b in batch], dim=0)
    return out
