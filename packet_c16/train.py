#!/usr/bin/env python3
"""多任务训练：回归寿命/剩余寿命 + 分类 windowed hit。

用法示例:
    python train.py --target remaining --epochs 40 --cosine
    python train.py --target lifetime --out-dir runs/multitask_v2

默认 target=remaining：在 score_time（≈观察窗结束/写盘决策代理时刻）
预测 remaining = max(0, last_hit - score_time)。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from baseline import evaluate_eviction, evaluate_scores, regression_metrics
from dataset import ChunkSampleDataset, collate_flatten
from model import build_model, count_parameters


def parse_args():
    p = argparse.ArgumentParser(description="packet_c16 multitask train")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="runs/multitask")
    p.add_argument(
        "--target",
        default="remaining",
        choices=["remaining", "lifetime"],
        help="remaining=写盘/决策时刻剩余寿命；lifetime=从 birth 起的全寿命",
    )
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--reg-weight", type=float, default=1.6)
    p.add_argument("--cls-weight", type=float, default=0.35)
    p.add_argument("--nz-weight", type=float, default=1.0, help="remaining>0 BCE 权重")
    p.add_argument("--cens-weight", type=float, default=0.4, help="截尾下界 hinge 权重")
    p.add_argument("--pos-weight", type=float, default=3.0, help="windowed-hit BCE 正类权重")
    p.add_argument("--nonzero-weight", type=float, default=1.0, help="保留兼容；v4 回归默认只在 remaining>0 上")
    p.add_argument("--rank-weight", type=float, default=0.7, help="nonzero pairwise 排序损失权重")
    p.add_argument("--list-weight", type=float, default=0.2, help="ListNet 权重")
    p.add_argument("--rank-pairs", type=int, default=4096, help="每 batch 最多采样排序对")
    p.add_argument("--list-k", type=int, default=256, help="ListNet 每 batch 抽样数")
    p.add_argument("--hurdle-weight", type=float, default=0.9, help="sigmoid(nz)*reg 对全体 remaining 的重建")
    p.add_argument("--rank-all-weight", type=float, default=0.35, help="全体（含 0）pairwise 排序")
    p.add_argument("--init-ckpt", default=None, help="热启动 checkpoint")
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--max-samples", type=int, default=None, help="限制每划分样本数（冒烟）")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--cosine", action="store_true", help="AdamW + cosine annealing")
    p.add_argument(
        "--early-stop-metric",
        default="nonzero_spearman",
        choices=["nonzero_spearman", "spearman", "auprc"],
    )
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--skip-test", action="store_true")
    return p.parse_args()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pairwise_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    max_pairs: int,
) -> torch.Tensor:
    """难例优先：剩余寿命接近的对权重大（对 Spearman 更关键）。"""
    n = pred.numel()
    if n < 2:
        return pred.new_zeros(())
    n_pairs = min(max_pairs, n * (n - 1) // 2, n * 12)
    i = torch.randint(0, n, (n_pairs,), device=pred.device)
    j = torch.randint(0, n, (n_pairs,), device=pred.device)
    diff_t = target[i] - target[j]
    keep = diff_t.abs() > 1e-4
    if not keep.any():
        return pred.new_zeros(())
    i, j, diff_t = i[keep], j[keep], diff_t[keep]
    sign = torch.sign(diff_t)
    w = 1.0 / (diff_t.abs() + 0.25)
    w = w / w.mean().clamp(min=1e-6)
    per = F.softplus(-(pred[i] - pred[j]) * sign)
    return (per * w).mean()


def listnet_loss(pred: torch.Tensor, target: torch.Tensor, k: int, tau: float = 0.35) -> torch.Tensor:
    """ListNet，温度 < 1 让排序分布更尖锐，避免塌成均匀分布。"""
    n = pred.numel()
    if n < 4:
        return pred.new_zeros(())
    k = min(k, n)
    idx = torch.randperm(n, device=pred.device)[:k]
    p = F.log_softmax(pred[idx] / tau, dim=0)
    y = F.softmax(target[idx] / tau, dim=0)
    return -(y * p).sum()


def multitask_loss(batch, reg_pred, cls_logit, nz_logit, args, device):
    lt = batch["lifetime_y"]
    lt_valid = batch["lifetime_censored"] == 0
    cls_y = batch["label"]
    cls_valid = batch["censor"] == 0
    nz_y = (lt > 0).float()

    loss_nz = torch.tensor(0.0, device=device)
    if lt_valid.any():
        # remaining>0 比 windowed-hit 更贴近主指标
        pos = nz_y[lt_valid].mean().clamp(min=0.05, max=0.95)
        pw = ((1.0 - pos) / pos).detach()
        loss_nz = F.binary_cross_entropy_with_logits(
            nz_logit[lt_valid], nz_y[lt_valid], pos_weight=pw
        )

    loss_reg = torch.tensor(0.0, device=device)
    loss_rank = torch.tensor(0.0, device=device)
    loss_list = torch.tensor(0.0, device=device)
    nz = lt_valid & (lt > 0)
    if nz.any():
        pred_l = torch.log1p(reg_pred[nz])
        tgt_l = torch.log1p(lt[nz])
        loss_reg = F.smooth_l1_loss(pred_l, tgt_l)
        if args.rank_weight > 0 and nz.sum() >= 2:
            loss_rank = pairwise_rank_loss(pred_l, tgt_l, max_pairs=args.rank_pairs)
        if args.list_weight > 0 and nz.sum() >= 4:
            loss_list = listnet_loss(pred_l, tgt_l, k=args.list_k)

    loss_cls = torch.tensor(0.0, device=device)
    if cls_valid.any():
        pw = torch.tensor([args.pos_weight], device=device)
        loss_cls = F.binary_cross_entropy_with_logits(
            cls_logit[cls_valid],
            cls_y[cls_valid],
            pos_weight=pw,
        )

    loss_cens = torch.tensor(0.0, device=device)
    cens = batch["lifetime_censored"] == 1
    if args.cens_weight > 0 and cens.any():
        # 截尾：真实 remaining ≥ 标注值，惩罚预测过短
        loss_cens = F.relu(torch.log1p(lt[cens]) - torch.log1p(reg_pred[cens])).mean()

    loss_hurdle = torch.tensor(0.0, device=device)
    loss_rank_all = torch.tensor(0.0, device=device)
    rank_score = torch.sigmoid(nz_logit) * reg_pred
    if lt_valid.any() and args.hurdle_weight > 0:
        loss_hurdle = F.smooth_l1_loss(
            torch.log1p(rank_score[lt_valid]),
            torch.log1p(lt[lt_valid]),
        )
    if lt_valid.any() and args.rank_all_weight > 0 and lt_valid.sum() >= 2:
        loss_rank_all = pairwise_rank_loss(
            torch.log1p(rank_score[lt_valid]),
            torch.log1p(lt[lt_valid]),
            max_pairs=args.rank_pairs,
        )

    total = (
        args.reg_weight * loss_reg
        + args.cls_weight * loss_cls
        + args.nz_weight * loss_nz
        + args.rank_weight * loss_rank
        + args.list_weight * loss_list
        + args.cens_weight * loss_cens
        + args.hurdle_weight * loss_hurdle
        + args.rank_all_weight * loss_rank_all
    )
    return total, {
        "loss": float(total.detach()),
        "loss_reg": float(loss_reg.detach()),
        "loss_cls": float(loss_cls.detach()),
        "loss_rank": float(loss_rank.detach()),
        "loss_nz": float(loss_nz.detach()),
        "loss_list": float(loss_list.detach()),
        "loss_cens": float(loss_cens.detach()),
        "loss_hurdle": float(loss_hurdle.detach()),
        "loss_rank_all": float(loss_rank_all.detach()),
    }


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    regs, ranks, clss, lts, labels, cens, lt_cens = [], [], [], [], [], [], []
    for batch in loader:
        extra = batch.get("extra")
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        extra_dev = batch_dev.get("extra")
        rem, cls, nz = model(
            batch_dev["traj"], batch_dev["traj_mask"], batch_dev["meta"], extra_dev
        )
        rank = torch.sigmoid(nz) * rem
        regs.append(rem.cpu().numpy())
        ranks.append(rank.cpu().numpy())
        clss.append(torch.sigmoid(cls).cpu().numpy())
        lts.append(batch_dev["lifetime_y"].cpu().numpy())
        labels.append(batch_dev["label"].cpu().numpy())
        cens.append(batch_dev["censor"].cpu().numpy())
        lt_cens.append(batch_dev["lifetime_censored"].cpu().numpy())
    return {
        "reg": np.concatenate(ranks),
        "reg_raw": np.concatenate(regs),
        "cls": np.concatenate(clss),
        "lifetime_y": np.concatenate(lts),
        "label": np.concatenate(labels),
        "censor": np.concatenate(cens),
        "lifetime_censored": np.concatenate(lt_cens),
    }


def evaluate_predictions(pred: dict) -> dict:
    lt = pred["lifetime_y"]
    rank = pred["reg"]
    rem = pred.get("reg_raw", rank)
    lt_valid = pred["lifetime_censored"] == 0
    cls_valid = pred["censor"] == 0

    out = {}
    m = regression_metrics(lt[lt_valid], rank[lt_valid])
    out["spearman"] = m["spearman"]
    out["mae"] = m["mae"]
    out["rmse"] = m["rmse"]
    out["r2"] = m["r2"]
    out["reg_n"] = m["n"]

    nz = lt[lt_valid] > 0
    if nz.any():
        mnz = regression_metrics(lt[lt_valid][nz], rem[lt_valid][nz])
        out["nonzero_spearman"] = mnz["spearman"]
        out["nonzero_n"] = mnz["n"]
        out["nonzero_mae"] = mnz["mae"]
    else:
        out["nonzero_spearman"] = float("nan")
        out["nonzero_n"] = 0
        out["nonzero_mae"] = float("nan")

    cm = evaluate_scores(pred["label"][cls_valid], pred["cls"][cls_valid])
    out["auprc"] = cm["auprc"]
    out["auroc"] = cm["auroc"]
    out["recall@30"] = cm["by_budget"].get(0.30, {}).get("recall", float("nan"))
    out["base_rate"] = cm["base_rate"]

    ev = evaluate_eviction(lt, rank)
    out["evict_ndcg"] = ev["ndcg"]
    out["evict_recall@30"] = ev["by_budget"].get(0.30, {}).get("recall", float("nan"))
    return out


def print_metrics(tag: str, m: dict):
    print(f"[{tag}] spearman={m['spearman']:.4f}  "
          f"nonzero_sp={m['nonzero_spearman']:.4f}  "
          f"auprc={m['auprc']:.4f}  auroc={m['auroc']:.4f}  "
          f"recall@30={m['recall@30']:.4f}  mae={m['mae']:.4f}")


def train_one_epoch(model, loader, opt, device, args):
    model.train()
    keys = ("loss", "loss_reg", "loss_cls", "loss_rank", "loss_nz", "loss_list", "loss_cens", "loss_hurdle", "loss_rank_all")
    totals = {k: 0.0 for k in keys}
    totals["n"] = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        rem, cls, nz = model(
            batch["traj"], batch["traj_mask"], batch["meta"], batch.get("extra")
        )
        loss, parts = multitask_loss(batch, rem, cls, nz, args, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        n = batch["traj"].shape[0]
        totals["n"] += n
        for k in keys:
            totals[k] += parts[k] * n
    if totals["n"] == 0:
        return totals
    for k in keys:
        totals[k] /= totals["n"]
    return totals


def main():
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device}  cuda_available={torch.cuda.is_available()}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}")

    print(f"target={args.target}  (remaining=剩余寿命@score_time)", flush=True)
    print("加载 train/validation ...", flush=True)
    train_ds = ChunkSampleDataset(
        args.data_dir,
        "train",
        max_samples=args.max_samples,
        verbose=True,
        target=args.target,
    )
    val_ds = ChunkSampleDataset(
        args.data_dir,
        "validation",
        max_samples=args.max_samples,
        verbose=True,
        target=args.target,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_flatten,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_flatten,
    )

    model = build_model(hidden=args.hidden, dropout=args.dropout).to(device)
    n_params = count_parameters(model)
    print(f"params={n_params:,} (<=100K)")
    if args.init_ckpt:
        ckpt0 = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt0["model"], strict=False)
        print(f"loaded init_ckpt={args.init_ckpt}  missing={len(missing)} unexpected={len(unexpected)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_score = -1e18
    best_path = out_dir / "best.pt"
    patience_left = args.patience
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, opt, device, args)
        if scheduler is not None:
            scheduler.step()
        lr_now = opt.param_groups[0]["lr"]
        msg = (f"epoch {epoch:02d}  loss={tr['loss']:.4f}  "
               f"reg={tr['loss_reg']:.4f}  hurdle={tr.get('loss_hurdle', 0):.4f}  "
               f"rank={tr.get('loss_rank', 0):.4f}  list={tr.get('loss_list', 0):.4f}  "
               f"lr={lr_now:.2e}  time={time.perf_counter()-t0:.1f}s")
        print(msg, flush=True)

        if epoch % args.eval_every != 0 and epoch != args.epochs:
            continue

        val_pred = predict_loader(model, val_loader, device)
        val_m = evaluate_predictions(val_pred)
        print_metrics("val", val_m)
        history.append({"epoch": epoch, "train": tr, "val": val_m})

        score = val_m.get(args.early_stop_metric, float("nan"))
        if score != score:  # NaN
            score = -1e18
        if score > best_score:
            best_score = score
            patience_left = args.patience
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "val_metrics": val_m,
                    "params": n_params,
                    "epoch": epoch,
                },
                best_path,
            )
            print(f"  ^ saved best ({args.early_stop_metric}={score:.4f}) -> {best_path}")
        else:
            patience_left -= 1
            print(f"  no improve, patience={patience_left}")
            if patience_left <= 0:
                print("early stop")
                break

    (out_dir / "history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.skip_test:
        return

    print("加载 best 并评估 test ...")
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_ds = ChunkSampleDataset(
        args.data_dir,
        "test",
        max_samples=args.max_samples,
        verbose=True,
        target=args.target,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_flatten,
    )
    test_pred = predict_loader(model, test_loader, device)
    test_m = evaluate_predictions(test_pred)
    print_metrics("test", test_m)
    (out_dir / "test_metrics.json").write_text(
        json.dumps(test_m, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
