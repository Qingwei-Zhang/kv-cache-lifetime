#!/usr/bin/env python3
"""packet_c16 数据集加载器 —— 单行加载，不依赖外部路径。

用法:
    from loader import load_dataset

    blob = load_dataset("data")
    # blob["samples"]  -> {sample_id: {...}}
    # blob["splits"]   -> {"train": [...], "validation": [...], "test": [...]}
    # blob["dims"]     -> {obs, temporal_channels, meta_channels, n_clusters}
    # blob["meta"]     -> {task, target_key, seed, num_samples, ...}

    # 按需加载
    blob = load_dataset("data", splits_only=True)   # 仅元信息，不加载样本
    blob = load_dataset("data", split="test")        # 仅加载指定划分的样本
"""

from __future__ import annotations

import json
from pathlib import Path


def load_dataset(
    data_dir: str | Path = "data",
    *,
    split: str | None = None,
    splits_only: bool = False,
    verbose: bool = True,
) -> dict:
    """加载 packet_c16 数据集。

    Args:
        data_dir: 数据目录路径（相对或绝对）
        split: 仅加载指定划分 ("train" | "validation" | "test")，None = 全部
        splits_only: 仅加载划分与维度（不加载样本数据）
        verbose: 打印进度信息

    Returns:
        dict with keys: samples (if not splits_only), splits, dims, meta
    """
    import torch

    data_dir = Path(data_dir)
    _check(data_dir)

    # 加载元信息
    meta_blob = torch.load(
        data_dir / "splits_dims_meta.pt", map_location="cpu", weights_only=False
    )

    if splits_only:
        if verbose:
            _summary({"splits": meta_blob["splits"], "dims": meta_blob["dims"],
                       "meta": meta_blob["meta"]}, sample_count=False)
        return {
            "splits": meta_blob["splits"],
            "dims": meta_blob["dims"],
            "meta": meta_blob["meta"],
        }

    # 读取索引，确定哪些 sample 需要加载
    index = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
    all_ids = set(index["sample_ids"])

    if split:
        target_ids = set(meta_blob["splits"][split])
    else:
        target_ids = all_ids

    # 加载每个 part，只保留需要的 sample
    samples: dict = {}
    part_files = sorted(data_dir.glob("part_*.pt"))
    for pf in part_files:
        part = torch.load(pf, map_location="cpu", weights_only=False)
        for sid, s in part.items():
            if sid in target_ids:
                samples[sid] = s
        if verbose:
            loaded = sum(1 for sid in part if sid in target_ids)
            if loaded:
                print(f"[loader] {pf.name}: {loaded} samples")

    if verbose:
        _summary({
            "samples": samples,
            "splits": meta_blob["splits"],
            "dims": meta_blob["dims"],
            "meta": meta_blob["meta"],
        })

    return {
        "samples": samples,
        "splits": meta_blob["splits"],
        "dims": meta_blob["dims"],
        "meta": meta_blob["meta"],
    }


def _check(data_dir: Path):
    if not data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_dir.resolve()}")
    for f in ("index.json", "splits_dims_meta.pt"):
        if not (data_dir / f).exists():
            raise FileNotFoundError(f"缺少 {f}，请确认数据完整性")


def _summary(blob: dict, sample_count: bool = True):
    splits = blob["splits"]
    dims = blob["dims"]
    meta = blob.get("meta", {})
    n = len(blob.get("samples", {}))
    print(f"packet_c16: {meta.get('num_samples', n)} samples")
    print(f"  splits: train={len(splits['train'])}, val={len(splits['validation'])}, "
          f"test={len(splits['test'])}")
    print(f"  dims:   obs={dims['obs']}, temporal_ch={dims['temporal_channels']}, "
          f"meta_ch={dims['meta_channels']}, clusters={dims['n_clusters']}")
    print(f"  task:   {meta.get('task', 'N/A')}")
    if sample_count and n > 0:
        sid = next(iter(blob["samples"]))
        s = blob["samples"][sid]
        print(f"  shape:  traj={list(s['traj'].shape)}, meta={list(s['meta'].shape)}")
        # 标签分布
        if "label" in s:
            v = s["censor"] == 0
            pos = s["label"][v].mean() if v.any() else 0
            print(f"  label:  pos_rate={pos:.3f} (censor=0)")
        if "lifetime_y" in s:
            v = s["lifetime_censored"] == 0
            lt = s["lifetime_y"][v]
            nz = (lt > 0).mean() if v.any() else 0
            print(f"  lt_y:   nonzero_rate={nz:.3f} (censor=0)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="packet_c16 数据加载器")
    parser.add_argument("data_dir", nargs="?", default="data")
    parser.add_argument("--splits-only", action="store_true")
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--sample-id", type=str, help="打印指定样本详情")
    args = parser.parse_args()

    blob = load_dataset(args.data_dir, split=args.split, splits_only=args.splits_only)

    if args.sample_id and "samples" in blob:
        sid = args.sample_id
        if sid not in blob["samples"]:
            print(f"样本 {sid} 不存在")
        else:
            s = blob["samples"][sid]
            print(f"\n=== {sid} ===")
            for k, v in s.items():
                if hasattr(v, "shape"):
                    print(f"  {k}: shape={list(v.shape)}, dtype={v.dtype}, "
                          f"min={v.min():.4g}, max={v.max():.4g}")
                elif isinstance(v, (int, float, str)):
                    print(f"  {k}: {v}")
