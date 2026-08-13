# Week Report：KV Cache Lifetime Prediction

> 任务：预测大模型推理时每个 KV cache chunk 的存活时间，指导有限显存下的驱逐决策。  
> 数据：`packet_c16`（chunk_size=16，obs=16）  
> 报告时间：2026-08-13  
> 状态：**全量训练已完成**（20 epochs；best@epoch 19；test 指标已出）

---

## 1. 问题设定

给定每个 chunk 出生后前 `obs=16` 步的注意力轨迹与静态元特征，预测：

| 任务 | 标签 | 含义 |
|------|------|------|
| 回归 | `lifetime_y` + `lifetime_censored` | chunk 从 first_seen 到 last_hit 的存活步数（截尾样本不参与评估） |
| 分类 | `label` + `censor` | 观察窗后接下来 16 步内是否至少命中一次（`windowed_hit.N16_W16`） |

硬约束（比赛）：参数量 ≤ 100K，面向边缘设备低延迟推理。

---

## 2. 数据与特征

- **来源**：MMDu 多模态多轮对话注意力轨迹，采集模型 Qwen3.5-4B  
- **规模**：25,391 样本；train / val / test = 20,312 / 2,539 / 2,540  
- **存储**：`packet_c16/data/part_0000.pt` … `part_0005.pt` + `splits_dims_meta.pt` + `index.json`（约 6.8G）

每个样本含 C 个 chunk（C 随对话长度变化，通常 100–300）：

| 字段 | 形状 | 用途 |
|------|------|------|
| `traj` | `[C, 16, 11]` | 时序注意力轨迹（chunk_norm / log1p_raw / hit / 8 层 layer_norm） |
| `traj_mask` | `[C, 16]` | 有效观察步掩码（晚期出生 chunk 可能不足 16 步） |
| `meta` | `[C, 11]` | 静态特征（prompt/generated/image、位置、sink、recent 等） |
| `birth` | `[C]` | chunk 出生步（观察窗口起点） |

评估时仅使用 `lifetime_censored==0` / `censor==0` 的 chunk。

---

## 3. 方法总览

当前采用 **轻量 chunk 级编码器 + 多任务头**：

1. 对每个 chunk **独立**编码（不建跨 chunk Transformer，控制参数量）  
2. 时序支路：`Linear → GRU` 聚合 16 步轨迹  
3. 静态支路：`MLP` 编码 meta  
4. 融合后接双头：回归 lifetime + 分类 windowed hit  
5. 用 validation 上的 **`nonzero_spearman`** 早停，加载 best checkpoint 再评 test  

Dummy 基线（对照）：观察窗内 hit 次数之和作为排序分数；Spearman ≈ 0.15，AUPRC ≈ base rate。

---

## 4. 模型结构（`model.py`：`ChunkLifetimeNet`）

```
traj [N,16,11]
  └─ Linear(11 → 32)          # in_proj
  └─ pack_padded_sequence(mask)
  └─ GRU(32 → hidden=48)      # 取最后隐状态 h
meta [N,11]
  └─ Linear(11 → 16) + ReLU   # meta_mlp
fuse: concat(h, meta_emb) → Linear→ReLU→Linear→ReLU (hidden)
  ├─ reg_head → Softplus → lifetime (≥0)
  └─ cls_head → logits（BCEWithLogits）
```

| 配置 | 值 |
|------|-----|
| `hidden` | 48 |
| `traj_dim` / `meta_dim` | 32 / 16 |
| 参数量 | **17,954**（≪ 100K） |
| 参数量硬检查 | `build_model()` 超过 100K 直接报错 |

设计要点：

- 用 `traj_mask` + `pack_padded_sequence` 忽略无效时间步  
- 回归输出经 Softplus，保证非负 lifetime  
- 不引入大注意力/图神经网络，优先满足边缘侧体积与延迟约束  

---

## 5. 训练方法（`train.py`）

### 5.1 数据管线

- `ChunkSampleDataset`：按 split 把样本装入内存（本机 RAM 充足）  
- `collate_flatten`：batch 内多条对话的 chunk 拼成 `[N_chunks, ...]`，按 chunk 独立前向  

### 5.2 多任务损失

\[
\mathcal{L} = w_{\text{reg}}\cdot \mathrm{SmoothL1}(\log(1+\hat{y}),\log(1+y))
+ w_{\text{cls}}\cdot \mathrm{BCEWithLogits}(\ell, y_{\text{cls}};\;\text{pos\_weight})
\]

- 回归：仅 `lifetime_censored==0`  
- 分类：仅 `censor==0`  
- 默认 \(w_{\text{reg}}=w_{\text{cls}}=1\)，`pos_weight=3`（缓解正类偏少）  

### 5.3 优化与早停

| 项 | 设置 |
|----|------|
| 优化器 | AdamW，`lr=1e-3`，`weight_decay=1e-4` |
| batch size | 8（样本级；flatten 后 chunk 数远大于 8） |
| epochs / patience | 20 / 5 |
| 早停指标 | `nonzero_spearman`（lifetime>0 子集上的 Spearman） |
| 设备 | CUDA（RTX 5090） |
| seed | 42 |

### 5.4 评估指标

- **回归**：Spearman（主排序）、nonzero Spearman、MAE / RMSE / R²  
- **分类**：AUPRC、AUROC、Recall@30%  
- **驱逐模拟**：Evict NDCG、Recall@Evict_30%（分数用回归预测 lifetime）  

---

## 6. 实验流程与产物

| 步骤 | 命令 / 结果 |
|------|-------------|
| 依赖 | `pip install -r requirements.txt`（torch 2.8.0+cu128） |
| 冒烟 | `python train.py --max-samples 64 --epochs 2 --batch-size 4 --out-dir runs/smoke` → 通过 |
| 全量 | `python train.py --out-dir runs/multitask --epochs 20 --batch-size 8 --early-stop-metric nonzero_spearman --patience 5` |

交付路径（`packet_c16/runs/`）：

- `multitask/best.pt`  
- `multitask/history.json`（训练结束后）  
- `multitask/test_metrics.json`（训练结束后）  
- `multitask_train.log`  

---

## 7. 最终结果（best@epoch 19）

| 指标 | Dummy 参考 | Validation | Test |
|------|------------|------------|------|
| Spearman | ≈ 0.15 | **0.681** | **0.683** |
| nonzero Spearman | — | **0.171** | **0.175** |
| AUPRC | ≈ base rate | **0.924** | **0.924** |
| AUROC | — | **0.960** | **0.960** |
| Recall@30% | ≈ 0.30 | **0.864** | **0.865** |
| MAE | — | **9.44** | **9.39** |
| Evict NDCG | — | 0.985 | 0.985 |
| Evict Recall@30% | — | 0.415 | 0.415 |
| params | — | 17,954 | 17,954 |

结论：排序与分类均显著优于 Dummy（Spearman 0.68 vs ≈0.15；Recall@30% 0.86 vs ≈0.30）。`nonzero_spearman` 仍相对偏低，长尾长寿 chunk 仍是瓶颈。

---

## 8. 代码入口

```
packet_c16/
├── model.py       # ChunkLifetimeNet
├── dataset.py     # ChunkSampleDataset + collate_flatten
├── train.py       # 多任务训练 / 早停 / test 评估
├── baseline.py    # Dummy 基线与指标实现
├── loader.py      # 数据集加载工具
└── data/          # packet_c16 分块数据
```

---

## 9. 下一步（调参优先级）

训练跑完并拿到 test 指标后，仅在 validation 上调参：

1. `--pos-weight`：3 → 5 → 8（分类/召回）  
2. `--reg-weight` / `--cls-weight`：排序弱加 reg，分类弱加 cls  
3. `--batch-size`：有余量试 16；OOM 降到 4  
4. `--hidden`：在 params≤100K 内小幅上探（先算参数再训）  
5. **不上**大 Transformer / 堆参数；保持边缘可部署体量  

---

## 10. 备注

- 未改动数据标签定义；未用 test 反复调参。  
- 产物均写在 `/root/autodl-tmp/...`，不写系统盘。  
- 最终交付已落盘：`packet_c16/runs/multitask/{best.pt,history.json,test_metrics.json}` 与 `runs/multitask_train.log`。  
