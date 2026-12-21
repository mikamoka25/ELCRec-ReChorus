# 任务二：数据集统计与特征分析

日期：2026-12-21（独立复跑，B 侧）

脚本：`independent_reproduction/scripts/dataset_statistics.py`
产出：`tables/dataset_summary.csv`、`tables/user_sequence_length_distribution.csv`、
`tables/item_popularity_distribution.csv`、`figures/fig_ds_01..05.{png,pdf}`（5 张）。

## 1. 核心统计对比

| 指标 | Grocery (Amazon 5-core) | MovieLens 1M |
|---|---:|---:|
| 用户数 | 14 681 | 6 032 |
| 物品数（全量 / 训练集） | 8 713 / 8 687 | 3 125 / 3 125 |
| 训练 / 验证 / 测试 | 121 892 / 14 681 / 14 681 | 568 761 / 2 562 / 2 874 |
| 总交互数 | 151 254 | 574 197 |
| 切分比例 train:dev:test | 80.6% : 9.7% : 9.7% | 99.1% : 0.45% : 0.50% |
| 密度 density | 0.0953% | 3.02%（≈31.7×） |
| 稀疏度 sparsity | 99.90% | 96.98% |
| 用户历史长度 均值 / 中位 / 最大 | 8.3 / 5 / 202 | 94.3 / 57 / 1397 |
| 物品交互 均值 / 中位 / 最大 | 14.0 / 7 / 706 | 182.0 / 66 / 2846 |
| 仅 1 次交互的物品数（训练集） | 80 | 0（训练集内最少 4 次） |
| 物品流行度基尼系数 | 0.576 | 0.663 |
| top-20% 物品交互占比 | 64.6% | 69.2% |

> 注 1：密度口径为「训练集交互数 / (全量用户数 × 全量物品数)」。
> Grocery 全量物品 8 713 与训练集物品 8 687 相差 26 个（仅出现在 dev/test 的物品），
> 密度计算以全量物品数为分母。
>
> 注 2：MovieLens 的 5-core 约束作用于**原始全量正样本**（每用户/物品 ≥5），
> 并不直接保证**训练集**内每物品 ≥5；经时序切分后训练集物品最少交互 4 次。

## 2. 六个方面的结论

1. **用户 / 物品 / 交互规模**：Grocery 用户数与物品数分别是 MovieLens 的 2.4×、2.8×，
   但总交互数只有后者的约 1/4（151K vs 574K），即 Grocery 是「大目录、浅交互」，
   MovieLens 是「小目录、深交互」。

2. **切分比例**：Grocery 接近标准的 8:1:1；MovieLens 按时间（天）8:1:1 切分，
   但交互量呈严重前置偏斜（首 80% 天数承载了 99.1% 的交互），
   导致 dev/test 只有 2 562 / 2 874 条、各覆盖约 214 / 226 个用户，评测集极小。
   （这一时间偏斜也是任务三要核查的数据泄漏/切分合理性的关键点。）

3. **稀疏度**：Grocery 密度 0.0953%，比 MovieLens（3.02%）稀疏约 32 倍。
   两者都是典型稀疏推荐场景，但 Grocery 稀疏到接近冷启动边界。

4. **用户历史序列长度**：MovieLens 用户平均历史（94.3）是 Grocery（8.3）的约 11 倍，
   且 Grocery 中位数仅 5 条 —— 大量用户只有极短历史，序列模型可用的时序信号很少。

5. **物品长尾**：两者都有明显长尾；MovieLens 基尼系数略高（0.663 vs 0.576），
   但 Grocery 的 top-1% 物品就贡献了 17.9% 的交互（MovieLens 仅 10.9%），
   且 Grocery 有 80 个物品仅 1 次交互，头部冷启动更突出。

6. **数据特征差异（结构性）**：
   - Grocery 来自 Amazon 5-core，无显式评分（交互即购买/正反馈），
     无上下文列（无时间属性），物品目录大而稀疏。
   - MovieLens 1M 是显式评分（阈值 4 转正）、迭代 5-core 过滤，
     自带时间上下文列（c_hour_c / c_weekday_c / c_period_c / c_day_f），
     用户与物品密度都更高。

## 3. 特征差异如何影响推荐模型表现（结合任务四结果）

- **MovieLens 更稠密、序列更长**：GRU4Rec / SASRec / ELCRec 拥有更长且更稠密的
  用户历史，时序依赖学得更充分 → 四项指标普遍更高
  （如 GRU4Rec HR@5 0.534 vs Grocery 0.342）。
- **Grocery 极度稀疏、历史短**：纯序列模型可用信号不足、绝对指标偏低；
  一个可能的解释是，ELCRec 的「可学习意图聚类 + 意图辅助对比学习」提供了
  交互之外的额外监督信号，这或可解释其在 Grocery 上相对基线的提升；
  而在信号已充足的 MovieLens 上 ELCRec 的额外损失项未能带来增益。
  （注意：这是实验观察与一种解释，不足以确立因果关系。）
- **MovieLens dev/test 极小**（各约 2.5K 条）：验证集选模与测试集汇报的
  统计噪声更大，单种子结果稳定性弱（对应任务四中 MovieLens 只有单种子、
  不计算标准差的做法）。

## 4. 图与表索引

| 编号 | 文件 | 内容 |
|---|---|---|
| fig_ds_01 | split_sizes | 两数据集 train/dev/test 样本数与占比 |
| fig_ds_02 | user_seq_len | 用户历史长度分布（对数轴） |
| fig_ds_03 | item_popularity | 物品交互次数分布（对数轴） |
| fig_ds_04 | cumulative_concentration | 累计集中度曲线（top-k% 物品交互占比） |
| fig_ds_05 | concentration_and_density | top-k 集中度与密度对比 |

表：`dataset_summary.csv`（主对比）、`user_sequence_length_distribution.csv`、
`item_popularity_distribution.csv`（分箱分布）。
