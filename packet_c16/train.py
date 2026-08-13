#!/usr/bin/env python3
"""多任务训练：回归 lifetime + 分类 windowed hit。

用法示例:
    python train.py --max-samples 64 --epochs 3 --batch-size 4
    python train.py --epochs 20 --early-stop-metric nonzero_spearman

早停默认看 validation 的 nonzero Spearman。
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
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--reg-weight", type=float, default=1.0)
    p.add_argument("--cls-weight", type=float, default=1.0)
    p.add_argument("--pos-weight", type=float, default=3.0, help="BCE 正类权重")
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--max-samples", type=int, default=None, help="限制每划分样本数（冒烟）")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=5)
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


def multitask_loss(batch, reg_pred, cls_logit, reg_w, cls_w, pos_weight, device):
    lt = batch["lifetime_y"]
    lt_valid = batch["lifetime_censored"] == 0
    cls_y = batch["label"]
    cls_valid = batch["censor"] == 0

    loss_reg = torch.tensor(0.0, device=device)
    if lt_valid.any():
        # README 建议 SmoothL1(log1p)
        loss_reg = F.smooth_l1_loss(
            torch.log1p(reg_pred[lt_valid]),
            torch.log1p(lt[lt_valid]),
        )

    loss_cls = torch.tensor(0.0, device=device)
    if cls_valid.any():
        pw = torch.tensor([pos_weight], device=device)
        loss_cls = F.binary_cross_entropy_with_logits(
            cls_logit[cls_valid],
            cls_y[cls_valid],
            pos_weight=pw,
        )

    total = reg_w * loss_reg + cls_w * loss_cls
    return total, {
        "loss": float(total.detach()),
        "loss_reg": float(loss_reg.detach()),
        "loss_cls": float(loss_cls.detach()),
    }


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    regs, clss, lts, labels, cens, lt_cens = [], [], [], [], [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        reg, cls = model(batch["traj"], batch["traj_mask"], batch["meta"])
        regs.append(reg.cpu().numpy())
        clss.append(torch.sigmoid(cls).cpu().numpy())
        lts.append(batch["lifetime_y"].cpu().numpy())
        labels.append(batch["label"].cpu().numpy())
        cens.append(batch["censor"].cpu().numpy())
        lt_cens.append(batch["lifetime_censored"].cpu().numpy())
    return {
        "reg": np.concatenate(regs),
        "cls": np.concatenate(clss),
        "lifetime_y": np.concatenate(lts),
        "label": np.concatenate(labels),
        "censor": np.concatenate(cens),
        "lifetime_censored": np.concatenate(lt_cens),
    }


def evaluate_predictions(pred: dict) -> dict:
    lt = pred["lifetime_y"]
    reg = pred["reg"]
    lt_valid = pred["lifetime_censored"] == 0
    cls_valid = pred["censor"] == 0

    out = {}
    m = regression_metrics(lt[lt_valid], reg[lt_valid])
    out["spearman"] = m["spearman"]
    out["mae"] = m["mae"]
    out["rmse"] = m["rmse"]
    out["r2"] = m["r2"]
    out["reg_n"] = m["n"]

    nz = lt[lt_valid] > 0
    if nz.any():
        mnz = regression_metrics(lt[lt_valid][nz], reg[lt_valid][nz])
        out["nonzero_spearman"] = mnz["spearman"]
        out["nonzero_n"] = mnz["n"]
    else:
        out["nonzero_spearman"] = float("nan")
        out["nonzero_n"] = 0

    cm = evaluate_scores(pred["label"][cls_valid], pred["cls"][cls_valid])
    out["auprc"] = cm["auprc"]
    out["auroc"] = cm["auroc"]
    out["recall@30"] = cm["by_budget"].get(0.30, {}).get("recall", float("nan"))
    out["base_rate"] = cm["base_rate"]

    ev = evaluate_eviction(lt, reg)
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
    totals = {"loss": 0.0, "loss_reg": 0.0, "loss_cls": 0.0, "n": 0}
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        reg, cls = model(batch["traj"], batch["traj_mask"], batch["meta"])
        loss, parts = multitask_loss(
            batch, reg, cls, args.reg_weight, args.cls_weight, args.pos_weight, device
        )
        loss.backward()
        opt.step()
        n = batch["traj"].shape[0]
        totals["n"] += n
        for k in ("loss", "loss_reg", "loss_cls"):
            totals[k] += parts[k] * n
    if totals["n"] == 0:
        return totals
    for k in ("loss", "loss_reg", "loss_cls"):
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

    print("加载 train/validation ...")
    train_ds = ChunkSampleDataset(
        args.data_dir, "train", max_samples=args.max_samples, verbose=True
    )
    val_ds = ChunkSampleDataset(
        args.data_dir, "validation", max_samples=args.max_samples, verbose=True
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

    model = build_model(hidden=args.hidden).to(device)
    n_params = count_parameters(model)
    print(f"params={n_params:,} (<=100K)")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = -1e18
    best_path = out_dir / "best.pt"
    patience_left = args.patience
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, opt, device, args)
        msg = (f"epoch {epoch:02d}  loss={tr['loss']:.4f}  "
               f"reg={tr['loss_reg']:.4f}  cls={tr['loss_cls']:.4f}  "
               f"time={time.perf_counter()-t0:.1f}s")
        print(msg)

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
        args.data_dir, "test", max_samples=args.max_samples, verbose=True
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
