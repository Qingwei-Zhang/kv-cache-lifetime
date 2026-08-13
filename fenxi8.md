# Fenxi8：训练/评估指标八维分析

基于 `packet_c16/runs/multitask`（v1，hidden=48，20 epochs，best@19）。

## 1. 学习动态

| 观察 | 证据 |
|------|------|
| 训练仍未饱和 | ep20 train loss 仍低于 ep19（0.8378 < 0.8393） |
| 分类收敛更快 | cls loss 1→20：0.465→0.389；reg：0.522→0.449 |
| 早停指标波动 | `nonzero_spearman` 在 0.15–0.17 间抖动，非单调 |

**含义**：可加长训练 + 余弦退火；对 nonzero 排序需更强监督。

## 2. 排序能力分层

| 子集 | Spearman | 解读 |
|------|----------|------|
| 全体有效 chunk | ~0.68 | 强： partly 靠「零寿命 vs 非零」分离 |
| lifetime>0 | ~0.17 | **主瓶颈**：长寿 chunk 内部排序弱 |
| Dummy 全体 | ~0.15 | v1 全体已远超；nonzero 仅略好于随机感 |

**含义**：优化目标应显式对齐 `nonzero_spearman`（加权回归 / 排序损失）。

## 3. 分类 vs 回归

- AUPRC 0.924 / AUROC 0.960 / Recall@30 0.865 → 分类已很强  
- MAE ~9.4 / R² ~0.38 → 绝对寿命误差仍大  
- 驱逐 NDCG 0.985 高，但 Evict Recall@30 仅 0.415  

**含义**：多任务中可略降 `cls_weight`、提高 `reg_weight`，把容量留给寿命排序。

## 4. 误差形态（与标签结构）

- `lifetime_y∈[0,63]`，大量 0；nonzero 约占 valid 的 36%（val：189210/520914）  
- 均匀 SmoothL1(log1p) 被 0 寿命主导，压制长寿区分度  

**含义**：对 `lifetime_y>0` 提高样本权重；可选 pairwise ranking。

## 5. 容量与约束

- v1 params=17,954（远低于 100K）  
- 有余量：hidden 80–96 + 池化仍可 ≤100K  

**含义**：加大宽度 + 时间池化，通常比盲目加深更稳。

## 6. 训练配置缺口

- 固定 lr=1e-3，无 scheduler  
- patience=5 但实际跑满 20；best 在 19，说明可继续训  
- batch=8 样本级 flatten 后 chunk 极多，梯度噪声偏大但吞吐够  

**含义**：`epochs=40` + cosine + `patience=8`。

## 7. Val / Test 一致性

| 指标 | Val | Test | 差 |
|------|-----|------|----|
| spearman | 0.681 | 0.683 | ≈0 |
| nonzero_sp | 0.171 | 0.175 | ≈0 |
| auprc | 0.924 | 0.924 | ≈0 |

**含义**：无明显过拟合；可用 val 放心调参。

## 8. 优化优先级（落地到 v2）

1. **模型**：GRU last + masked mean；LayerNorm；hidden=80  
2. **损失**：nonzero 加权 SmoothL1 + 轻量 pairwise rank；`reg_weight↑`  
3. **优化**：cosine LR，更长 epoch  
4. **早停**：仍用 `nonzero_spearman`  
5. **不做**：大 Transformer、改标签定义、用 test 调参  

目标：test `nonzero_spearman` 明显 > 0.175，同时保持 spearman / AUPRC 不崩。

---

## v2 结果（已完成，best@epoch 23，early stop@31）

| 指标 | v1 test | v2 test | 变化 |
|------|---------|---------|------|
| nonzero_spearman | 0.175 | **0.311** | **+0.135** |
| spearman | 0.683 | 0.674 | -0.009 |
| auprc | 0.924 | **0.929** | +0.005 |
| recall@30 | 0.865 | **0.872** | +0.007 |
| mae | 9.39 | 10.47 | -1.08（变差） |
| params | 17,954 | 53,810 | 仍 ≪100K |

结论：主瓶颈 `nonzero_spearman` 接近翻倍；分类略升；全体 spearman/MAE 略换代价。产物：`packet_c16/runs/multitask_v2/`。
