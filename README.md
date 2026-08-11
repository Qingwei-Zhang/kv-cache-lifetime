# KV Cache Lifetime Prediction — Competition Dataset

> **任务**：预测大模型推理时每个 KV cache chunk 的存活时间，指导有限显存下的驱逐决策。
>
> **类型**：时空回归 / 二分类  |  **样本数**：25,391  |  **特征维度**：11 时序 × 16 步 + 11 静态
>
> **数据格式**：PyTorch .pt（分块存储）  |  **大小**：~6.8 GB

---

## 1. 问题背景

### KV Cache 与显存瓶颈

大语言模型在自回归生成时，每产生一个新 token，都要对之前所有 token 做注意力计算。
为避免每步重新计算，Transformer 会将已计算过的 Key 和 Value 矩阵缓存在显存中——这就是
**KV Cache**。

问题：KV Cache 随对话增长线性膨胀。一条包含 24 轮对话历史 + 图片的多模态输入，KV Cache
可能占用数 GB 显存。在边缘设备（≤ 32 GB VRAM）上，这是严重的瓶颈。

### 核心思路：预测 token 的"寿命"

观察发现，大模型的注意力高度稀疏——**95% 的 token 几乎不被后续生成所关注**。如果能提前
识别这些"短命"的 token 并将其从 KV Cache 中驱逐（evict），就可以大幅节省显存，而对生成
质量影响极小。

本比赛的目标是：**给定每个 token 在最初几步生成中的注意力模式，预测它会在 KV Cache 中**
**存活多久——即它在未来多少步生成中仍会被模型"回顾"。**

### 为什么这是一个有挑战的问题

1. **极端不平衡**：95% token 的 lifetime = 0，但驱逐策略的价值恰恰在于找出那 5% 真正需要保留的
2. **时空耦合**：token 之间不是独立的——位置相邻的 token 往往有相似的注意力模式
3. **因果约束**：预测只能使用当前步之前的信息，不能偷看未来
4. **实时性要求**：推理延迟 ≤ 10ms，模型必须极小（≤ 100K 参数，≤ 1 TFLOP）

---

## 2. 数据概述

### 数据来源

- **对话数据**：[MMDu](https://huggingface.co/datasets/laolao77/MMDU) 多模态多轮对话（2–5 张图片，平均 24 轮 QA）
- **注意力采集**：Qwen3.5-4B（32 层，8 层 full-attention），对每条对话生成 64 个 token
- **采样规模**：从 MMDu 45K 中采样 25,391 条对话，每条记录最后一轮生成的 64 步注意力

### 数据集划分

| 集合 | 样本数 | 用途 |
|------|--------|------|
| train | 20,312 | 模型训练 |
| validation | 2,539 | 超参调优 / 早停 |
| test | 2,540 | 最终评估 |

划分种子：20260613（确定性划分）

### 预处理参数

| 参数 | 值 | 说明 |
|------|-----|------|
| chunk_size | 16 | 每 16 个连续 token 聚合为 1 个 KV chunk |
| obs | 16 | 每个 chunk 只观察其出生后的前 16 步注意力 |
| hit_threshold | 0.005 | L1 归一化后注意力超过此值视为一次"命中" |
| KMeans | 32 clusters | 节点聚类，用于图模型的空间编码 |

---

## 3. 数据格式

### 文件结构

```
data/
├── index.json              # 分块索引
├── splits_dims_meta.pt     # 划分 + 维度信息 + 元信息
├── part_0000.pt            # 样本数据分块 0 (~500 样本)
├── part_0001.pt            # 分块 1
├── ...
└── part_0005.pt            # 分块 5
```

### 加载方式

```python
import torch
from pathlib import Path

# 1. 加载元信息（轻量）
meta = torch.load("data/splits_dims_meta.pt", map_location="cpu", weights_only=False)
train_ids = meta["splits"]["train"]       # 20,312 个 ID
dims = meta["dims"]                       # {obs: 16, temporal_channels: 11, ...}

# 2. 加载一个分块的样本
part = torch.load("data/part_0000.pt", map_location="cpu", weights_only=False)
sample = part["wit_1000_2_pics"]          # 按 sample_id 索引

# 3. 或使用 loader.py 一键加载
from loader import load_dataset
blob = load_dataset("data")
# blob["samples"]  → 所有样本
# blob["splits"]   → 划分
```

### 每个样本的结构

每个样本是一个 `dict`。设有 C 个 chunk（C 因对话长度而异，通常 100–300）：

```
{
    # ── 输入特征 ──
    "traj":         float32 [C, 16, 11],   # 时序轨迹
    "traj_mask":    float32 [C, 16],       # 轨迹有效掩码
    "meta":         float32 [C, 11],       # 静态元特征
    "birth":        int64   [C],           # chunk 出生步

    # ── 图结构（可选） ──
    "cluster_id":       int64   [C],       # KMeans 聚类 ID (0–31)
    "is_context_src":   float32 [C],       # 最早 cohort 标记

    # ── 监督标签 ──
    "label":            int64   [C],       # 二分类标签
    "censor":           int64   [C],       # 二分类截尾标记
    "lifetime_y":       float32 [C],       # 回归标签
    "lifetime_censored": int64 [C],        # 回归截尾标记
}
```

---

## 4. 特征详解

### 4.1 时序轨迹 `traj` — 形状 [C, 16, 11]

每个 chunk 从其**出生步**（`birth`）开始，截取接下来 `obs=16` 步的注意力模式。
晚期出生的 chunk（如 birth=55）实际可观察步数 < 16，对应 `traj_mask` 为 0。

**11 个通道**（沿 dim=2 排列）：

| 索引 | 名称 | 公式 | 含义 |
|------|------|------|------|
| 0 | `chunk_norm` | attn[t] / Σattn[t] | 该步 L1 归一化后的注意力值 |
| 1 | `log1p_raw` | log(1 + attn[t]) | log 压缩后的原始注意力 |
| 2 | `hit` | chunk_norm > 0.005 | 该步是否"命中"（被模型注意到） |
| 3 | `layer_norm_0` | layer_attn[0,t] / Σ | 第 0 层 full-attention 归一化值 |
| 4 | `layer_norm_1` | 同上 | 第 1 层 |
| 5 | `layer_norm_2` | 同上 | 第 2 层 |
| 6 | `layer_norm_3` | 同上 | 第 3 层 |
| 7 | `layer_norm_4` | 同上 | 第 4 层 |
| 8 | `layer_norm_5` | 同上 | 第 5 层 |
| 9 | `layer_norm_6` | 同上 | 第 6 层 |
| 10 | `layer_norm_7` | 同上 | 第 7 层 |

### 4.2 静态特征 `meta` — 形状 [C, 11]

与时间无关的属性（沿 dim=1 排列）：

| 索引 | 名称 | 范围 | 含义 |
|------|------|------|------|
| 0 | `is_prompt` | {0, 1} | 是否来自 prompt（非生成 token） |
| 1 | `is_generated` | {0, 1} | 是否是生成的 token |
| 2 | `is_image` | {0, 1} | chunk 内图像 token 占比 > 50% |
| 3 | `is_text` | {0, 1} | 1 − is_image |
| 4 | `chunk_image_ratio` | [0, 1] | chunk 内图像 token 的精确占比 |
| 5 | `position_norm` | [0, 1] | chunk 在序列中的位置 / 总 chunk 数 |
| 6 | `birth_step_norm` | [0, 1] | birth 步 / 64 |
| 7 | `age_observed_norm` | [0, 1] | 实际被观察步数 / obs |
| 8 | `visual_segment_pos` | [−1, 1] | 视觉段落内相对位置（非视觉 token = −1） |
| 9 | `sink_score` | {0, 1} | 是否为前 4 个 chunk（attention sink） |
| 10 | `recent_generated` | {0, 1} | 是否在最近 obs 步内生成 |

### 4.3 `birth` — 形状 [C]

chunk 的出生步（first_seen_step）。不同 chunk 的 birth 不同：
- prompt chunk：birth = 0（模型从一开始就"能看到"）
- 第 k 个 generated chunk：birth = k（token 产生时才开始存在）

**这是确定观察窗口起点的关键字段**。模型通过 `birth` 知道每个 chunk 的轨迹从哪个绝对步开始。

---

## 5. 标签定义

### 5.1 核心概念：Lifetime

```
        birth                         last_hit                     T=64
          |                             |                            |
          |←——— lifetime ———————————————→|                            |
          |                             |                            |
     chunk 首次被注意              chunk 最后被注意              序列结束
```

- **hit**：某步 L1 归一化注意力 > 0.005，视为模型在这一步"注意到了"该 chunk
- **first_seen**：首次 hit 的步号（即 birth）
- **last_hit**：最后一次 hit 的步号（−1 = 从未 hit）
- **lifetime**：`last_hit − first_seen`，范围 [0, 63]

### 5.2 回归标签 `lifetime_y`

| 字段 | 类型 | 含义 |
|------|------|------|
| `lifetime_y` | float32 [C] | 连续 lifetime 值 (0–63) |
| `lifetime_censored` | int64 [C] | 1 = last_hit == 63，真实 lifetime 可能更长（截尾） |

> 评估时仅使用 `lifetime_censored == 0` 的 chunk。

### 5.3 分类标签 `label`

| 字段 | 类型 | 含义 |
|------|------|------|
| `label` | int64 [C] | 1 = chunk 在 [birth+16, birth+32) 步内至少被命中一次；0 = 未命中 |
| `censor` | int64 [C] | 1 = 预测窗口超出 T=64，标签不可靠 |

> 该标签使用 `windowed_hit.N16_W16` 命名空间——观察 16 步，预测接下来 16 步是否命中。
> 评估时仅使用 `censor == 0` 的 chunk。

### 5.4 标签选择建议

| 场景 | 使用标签 | 损失函数 | 说明 |
|------|---------|---------|------|
| 精确预测存活步数 | `lifetime_y` + `lifetime_censored` | SmoothL1 (log1p) | 回归 |
| 驱逐/保留二分类 | `label` + `censor` | BCE | 分类 |
| 多级缓存分层 | 自定义阈值分桶 | CrossEntropy | 3-class / 多级 |

---

## 6. 评估指标

### 回归指标

| 指标 | 公式 | 说明 |
|------|------|------|
| **MAE** | `mean(|pred − true|)` | 平均绝对误差 |
| **RMSE** | `√mean((pred − true)²)` | 对大误差敏感 |
| **Spearman ρ** | 排序相关系数 | **主指标** — 衡量模型对 chunk 寿命排序的能力 |
| **R²** | `1 − SSres / SStot` | 决定系数 |
| **MRE** | `mean(|pred−true| / max(|true|,1))` | 平均相对误差（分母加 clamp 避免除以 0） |

### 分类指标

| 指标 | 说明 |
|------|------|
| **AUPRC** | PR 曲线下面积 — 适合极度不平衡的正类 (~5%) |
| **AUROC** | ROC 曲线下面积 |
| **Recall@K%** | 选取 top-K% 得分的 chunk，其中真正类的召回率（默认 K=30） |
| **OracleFraction** | Recall / Budget，> 1 表示优于随机 |

### 驱逐模拟指标

| 指标 | 说明 |
|------|------|
| **Recall@Evict_K%** | 驱逐得分最低的 K% chunk，其中真正短寿的比例 |
| **NDCG** | 排序质量（理想排序 = 按真实 lifetime 降序） |
| **HitRate@Keep_K%** | 保留得分最高的 K% chunk，其中真正长寿的比例 |

> 以上指标参考实现见 `baseline.py`（位于 `packet/` 目录下的 token 级数据版本）。

---

## 7. 基线参考

### Dummy 基线

最简单的启发式：统计每个 chunk 在观察窗口内的命中次数，作为其寿命排序依据。

```
score[c] = Σ_{t=birth}^{birth+obs} [chunk_norm[t, c] > 0.005]
```

Dummy 基线不学习任何内容——仅反映"已被关注的 token 更可能继续被关注"这一先验。

参考值（c16, 25,391 样本 test 集）：
- Spearman ρ ≈ 0.15
- AUPRC ≈ BaseRate（近乎随机）
- Recall@30% ≈ 0.30（等于随机）

### 训练参考

```python
import torch
from loader import load_dataset

blob = load_dataset("data")

# 取一个训练样本
sid = blob["splits"]["train"][0]
s = blob["samples"][sid]

# 输入
X_traj = torch.as_tensor(s["traj"], dtype=torch.float32)    # [C, 16, 11]
X_meta = torch.as_tensor(s["meta"], dtype=torch.float32)    # [C, 11]
birth  = torch.as_tensor(s["birth"], dtype=torch.long)      # [C]

# 分类标签
y_cls  = torch.as_tensor(s["label"], dtype=torch.float32)   # [C]
valid  = torch.as_tensor(s["censor"] == 0)                  # [C] bool

# 回归标签
y_reg  = torch.as_tensor(s["lifetime_y"], dtype=torch.float32)
valid_r = torch.as_tensor(s["lifetime_censored"] == 0)
```

---

## 8. 约束条件

模型需在边缘设备上运行，受以下硬约束：

| 约束项 | 限制 |
|--------|------|
| 显存 | ≤ 32 GB（其中模型权重约占 ≤ 10 MB） |
| 算力 | ≤ 1 TFLOP |
| 推理延迟 | 1–10 ms / 样本 |
| 参数量 | ≤ 100K（推荐 45K–95K） |

---

## 9. 文件清单

```
packet_c16/
├── README.md          # 本文件
├── loader.py          # 数据集加载器
├── baseline.py        # 基线模型 + 评估指标（待添加）
└── data/
    ├── index.json             # 分块索引 (n_samples, sample_ids, n_parts)
    ├── splits_dims_meta.pt    # 划分 + 维度元信息 (658 KB)
    ├── part_0000.pt           # 样本 0–~499   (~1.5 GB)
    ├── part_0001.pt           # 样本 ~500–999  (~1.4 GB)
    ├── part_0002.pt           # 样本 ~1000–1499 (~1.4 GB)
    ├── part_0003.pt           # 样本 ~1500–1999 (~1.3 GB)
    ├── part_0004.pt           # 样本 ~2000–2499 (~1.2 GB)
    └── part_0005.pt           # 样本 ~2500–2599 (~113 MB)
```

---

## 10. 引用

- MMDu 数据集：<https://huggingface.co/datasets/laolao77/MMDU>
- 采集模型：Qwen3.5-4B
- 注意力机制参考：Vaswani et al., "Attention Is All You Need", NeurIPS 2017
- KV Cache 驱逐相关：Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative Inference", NeurIPS 2023
