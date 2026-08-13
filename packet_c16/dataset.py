"""按样本组织的 Dataset；支持 max_samples 冒烟与按 split 流式装载。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ChunkSampleDataset(Dataset):
    """每个 item 是一条对话样本的全部 chunk。"""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        max_samples: int | None = None,
        verbose: bool = True,
    ):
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

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[self.ids[idx]]
        return {
            "traj": torch.as_tensor(np.asarray(s["traj"]), dtype=torch.float32),
            "traj_mask": torch.as_tensor(np.asarray(s["traj_mask"]), dtype=torch.float32),
            "meta": torch.as_tensor(np.asarray(s["meta"]), dtype=torch.float32),
            "label": torch.as_tensor(np.asarray(s["label"]), dtype=torch.float32),
            "censor": torch.as_tensor(np.asarray(s["censor"]), dtype=torch.long),
            "lifetime_y": torch.as_tensor(np.asarray(s["lifetime_y"]), dtype=torch.float32),
            "lifetime_censored": torch.as_tensor(
                np.asarray(s["lifetime_censored"]), dtype=torch.long
            ),
        }


def collate_flatten(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """把一个 batch 内多条样本的 chunk 拼成 [N_chunks, ...]。"""
    keys = batch[0].keys()
    out = {}
    for k in keys:
        out[k] = torch.cat([b[k] for b in batch], dim=0)
    return out
