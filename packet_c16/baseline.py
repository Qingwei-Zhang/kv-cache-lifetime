#!/usr/bin/env python3
"""packet_c16 基线模型 + 指标计算 —— 自包含，不依赖外部代码。

Dummy 基线: 统计每个 chunk 在观察窗口内的命中次数作为排序依据。
直觉: 前 obs 步被关注越多的 chunk → 寿命越长 → 越不该驱逐。

用法:
    python baseline.py                          # 测试集评估
    python baseline.py --split validation       # 验证集评估
    python baseline.py --max-samples 100        # 限制样本数快速验证
    python baseline.py --task regression        # 仅回归指标
    python baseline.py --task classification    # 仅分类指标
    python baseline.py --task all               # 全部指标 (默认)

输出:
    回归: MAE, RMSE, R2, Spearman rho, MRE
    分类: AUPRC, AUROC, Recall@Budget(30%), OracleFraction
    驱逐模拟: Recall@Evict_30%, NDCG, HitRate@Keep_30%
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


# ============================================================================
# 数据加载
# ============================================================================

def load_split(data_dir: str, split: str, max_samples: int | None = None) -> tuple:
    """加载指定划分的全部 chunk 级标签和分数。

    按 part 流式读取；凑够 max_samples 后提前停止，避免为冒烟测试加载全部 ~6.8GB。

    Returns:
        (lifetime_y, label, censor, lifetime_censored, dummy_score)
    """
    import torch
    from pathlib import Path

    data_dir = Path(data_dir)
    print(f"加载 {split} 划分...")
    meta_blob = torch.load(
        data_dir / "splits_dims_meta.pt", map_location="cpu", weights_only=False
    )
    wanted = set(meta_blob["splits"][split])
    # 完整评估按划分顺序；冒烟测试按 part 扫描，凑够即停（避免跨 6 个大文件随机查找）
    ordered_ids = list(meta_blob["splits"][split])
    smoke = max_samples is not None
    if smoke:
        target_n = max_samples
    else:
        target_n = len(ordered_ids)

    lt_all, label_all, cens_all, lt_cens_all, score_all = [], [], [], [], []
    found: dict = {}
    part_files = sorted(data_dir.glob("part_*.pt"))
    for pf in part_files:
        if smoke and len(found) >= target_n:
            break
        if not smoke and len(found) >= len(wanted):
            break
        print(f"  reading {pf.name} ...", flush=True)
        part = torch.load(pf, map_location="cpu", weights_only=False)
        if smoke:
            for sid, s in part.items():
                if sid in wanted and sid not in found:
                    found[sid] = s
                    if len(found) >= target_n:
                        break
        else:
            for sid in wanted - found.keys():
                if sid in part:
                    found[sid] = part[sid]
        del part
        print(f"    have {len(found)}/{target_n} samples", flush=True)

    if smoke:
        ordered_ids = list(found.keys())[:target_n]
    else:
        missing = [sid for sid in ordered_ids if sid not in found]
        if missing:
            raise KeyError(f"缺少 {len(missing)} 个样本，例如: {missing[:3]}")

    for sid in ordered_ids:
        s = found[sid]
        traj = np.asarray(s["traj"])
        mask = np.asarray(s["traj_mask"])

        # Dummy score: 观察窗口内的 hit 次数 (通道 2 = hit)
        hits = traj[:, :, 2].copy()  # [C, 16]
        hits[~mask.astype(bool)] = 0
        score = hits.sum(axis=1)  # [C]

        score_all.append(score)
        lt_all.append(np.asarray(s["lifetime_y"]))
        label_all.append(np.asarray(s["label"]))
        cens_all.append(np.asarray(s["censor"]))
        lt_cens_all.append(np.asarray(s["lifetime_censored"]))

    return (
        np.concatenate(lt_all),
        np.concatenate(label_all),
        np.concatenate(cens_all),
        np.concatenate(lt_cens_all),
        np.concatenate(score_all),
    )


# ============================================================================
# 回归指标
# ============================================================================

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE, RMSE, R2, Spearman rho, MRE."""
    from scipy.stats import spearmanr

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true

    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else float("nan")
    sp, _ = spearmanr(y_true, y_pred)
    rel_err = np.abs(err) / np.maximum(np.abs(y_true), 1.0)
    mre = float(np.mean(rel_err))

    return {
        "mae": round(mae, 4), "rmse": round(rmse, 4),
        "r2": round(float(r2), 4), "spearman": round(float(sp), 4),
        "mre": round(mre, 4), "n": int(len(y_true)),
    }


# ============================================================================
# 分类指标
# ============================================================================

def evaluate_scores(labels: np.ndarray, scores: np.ndarray,
                    budgets=(0.10, 0.20, 0.30, 0.50, 0.70)) -> dict:
    """AUPRC, AUROC, Recall@Budget, OracleFraction."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = labels.astype(np.int64)
    s = scores.astype(np.float64)
    total_pos = int(y.sum())
    total_n = len(y)

    auprc = float(average_precision_score(y, s))
    try:
        auroc = float(roc_auc_score(y, s))
    except ValueError:
        auroc = float("nan")

    by_budget = {}
    for budget in budgets:
        k = max(1, int(total_n * budget))
        ranked = np.argsort(-s)
        selected = ranked[:k]
        tp = int(y[selected].sum())
        precision = tp / k if k > 0 else 0.0
        recall = tp / total_pos if total_pos > 0 else 0.0
        oracle_fraction = recall / budget if budget > 0 else 0.0
        by_budget[budget] = {
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "oracle_fraction": round(oracle_fraction, 4),
        }

    return {
        "auprc": round(auprc, 4), "auroc": round(auroc, 4),
        "base_rate": round(total_pos / total_n, 4) if total_n > 0 else 0.0,
        "total_pos": total_pos, "total_n": total_n,
        "by_budget": by_budget,
    }


# ============================================================================
# 驱逐模拟
# ============================================================================

def evaluate_eviction(y_true: np.ndarray, y_score: np.ndarray,
                      budgets=[0.1, 0.3, 0.5, 0.7]) -> dict:
    """逐出模拟: Recall@Evict, NDCG, HitRate@Keep."""
    from scipy.stats import spearmanr

    y_true = np.asarray(y_true, dtype=np.float32)
    y_score = np.asarray(y_score, dtype=np.float32)
    N = len(y_true)

    nonzero = y_true[y_true > 0]
    short_threshold = np.percentile(nonzero, 30) if len(nonzero) > 0 else 1.0

    sp, _ = spearmanr(y_true, y_score)
    spearman = float(sp)

    ideal = np.argsort(y_true)[::-1]
    actual = np.argsort(y_score)[::-1]
    ndcg = _compute_ndcg(y_true, actual, ideal)

    short_mask = y_true <= short_threshold
    n_short = int(short_mask.sum())

    by_budget = {}
    for budget in budgets:
        k = max(1, int(N * budget))
        evicted = np.argsort(y_score)[:k]
        evicted_short = int(short_mask[evicted].sum())
        recall = evicted_short / n_short if n_short > 0 else 0.0
        precision = evicted_short / k if k > 0 else 0.0

        kept = np.argsort(y_score)[-k:]
        long_mask = y_true > short_threshold
        n_long = int(long_mask.sum())
        kept_long = int(long_mask[kept].sum())
        hit_rate = kept_long / n_long if n_long > 0 else 0.0

        by_budget[budget] = {
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "hit_rate": round(hit_rate, 4),
        }

    return {
        "spearman": round(spearman, 4), "ndcg": round(ndcg, 4),
        "short_threshold": float(short_threshold),
        "n_total": N, "n_short": n_short,
        "by_budget": by_budget,
    }


def _compute_ndcg(y_true, sorted_indices, ideal_indices):
    k = len(y_true)
    gains = y_true[sorted_indices[:k]].astype(np.float64)
    ideal_gains = y_true[ideal_indices[:k]].astype(np.float64)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = np.sum(gains * discounts)
    idcg = np.sum(ideal_gains * discounts)
    return float(dcg / idcg) if idcg > 0 else 0.0


# ============================================================================
# 主流程
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="packet_c16 Dummy 基线")
    parser.add_argument("data_dir", nargs="?", default="data")
    parser.add_argument("--split", default="test",
                        choices=["train", "validation", "test"])
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--task", default="all",
                        choices=["regression", "classification", "all"])
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    t0 = time.perf_counter()
    lt_y, label, censor, lt_cens, score = load_split(
        args.data_dir, args.split, args.max_samples
    )
    n_chunks = len(lt_y)
    print(f"加载: {n_chunks:,} chunks ({time.perf_counter() - t0:.1f}s)\n")

    # Dummy 回归预测: score 线性映射到 [0, 63]
    y_pred_reg = (score / 16.0) * 63.0

    # ===================================================================
    if args.task in ("regression", "all"):
        print("=" * 60)
        print("【回归】lifetime_y (censor=0) ")
        print("=" * 60)
        valid = lt_cens == 0
        m = regression_metrics(lt_y[valid], y_pred_reg[valid])
        print(f"  MAE:      {m['mae']}")
        print(f"  RMSE:     {m['rmse']}")
        print(f"  R2:       {m['r2']}")
        print(f"  Spearman: {m['spearman']}  <- 核心指标")
        print(f"  MRE:      {m['mre']}")
        print(f"  N:        {m['n']:,} (uncensored)")
        # 分组
        nz = lt_y[valid] > 0
        if nz.any():
            mnz = regression_metrics(lt_y[valid][nz], y_pred_reg[valid][nz])
            print(f"  --- nonzero only ---")
            print(f"  Spearman: {mnz['spearman']}  (n={mnz['n']:,})")
        print()

    # ===================================================================
    if args.task in ("classification", "all"):
        print("=" * 60)
        print("【分类】label = hit in [birth+16, birth+32)? (censor=0)")
        print("=" * 60)
        valid = censor == 0
        m = evaluate_scores(label[valid], score[valid])
        print(f"  BaseRate:       {m['base_rate']}")
        print(f"  AUPRC:          {m['auprc']}")
        print(f"  AUROC:          {m['auroc']}")
        for b in (0.10, 0.30, 0.50):
            bm = m["by_budget"].get(b, {})
            print(f"  Budget {int(b*100):2d}%:  Recall={bm.get('recall','N/A'):.4f}  "
                  f"OracleFrac={bm.get('oracle_fraction','N/A'):.4f}")
        print()

    # ===================================================================
    if args.task in ("classification", "all"):
        print("=" * 60)
        print("【驱逐模拟】逐出低分 chunk，看能抓到多少短寿的")
        print("=" * 60)
        m = evaluate_eviction(lt_y, score)
        print(f"  Spearman:       {m['spearman']}")
        print(f"  NDCG:           {m['ndcg']}")
        print(f"  Short threshold: {m['short_threshold']:.1f} steps (P30 of nonzero)")
        for b in (0.10, 0.30, 0.50):
            bm = m["by_budget"].get(b, {})
            print(f"  Evict {int(b*100):2d}%:  Recall={bm.get('recall','N/A'):.4f}  "
                  f"HitRate={bm.get('hit_rate','N/A'):.4f}")
        print()

    # ===================================================================
    print("=" * 60)
    print("【参考阈值】")
    print("=" * 60)
    reg_valid = lt_cens == 0
    sp = regression_metrics(lt_y[reg_valid], y_pred_reg[reg_valid])["spearman"]
    print(f"  Dummy Spearman rho = {sp:.4f}")
    print(f"  模型 Spearman > 0.50  -> 学到了有意义的模式")
    print(f"  模型 Spearman > 0.65  -> 接近 SOTA 水平")
    print(f"  模型 Recall@30% > Dummy  -> 逐出效果超过基线")


if __name__ == "__main__":
    main()
