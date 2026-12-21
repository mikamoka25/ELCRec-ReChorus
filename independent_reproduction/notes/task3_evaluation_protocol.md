# 任务三：评测协议与指标验证

日期：2026-12-21（独立复跑，B 侧）

脚本：`scripts/evaluation_metrics_verification.py`、`scripts/evaluation_protocol_audit.py`
日志：`notes/evaluation_metrics_verification.log`、`notes/evaluation_protocol_audit.log`

## 1. HR@K / NDCG@K 计算原理（读 BaseRunner.evaluate_method，BaseRunner.py:52-78）

- 输入 `predictions` 为 (N, C) 矩阵，**第 0 列是目标（正样本）物品的分数**，其余为负样本。
- 名次：`gt_rank = (predictions >= predictions[:,0:1]).sum(axis=1)`，即「分数 ≥ 目标分数」的候选个数（1 起始）。
  - 该写法对并列分数采用**保守口径**：目标与其它候选同分时，把这些同分项都计入，取**最差名次**。
- `HR@k = mean(gt_rank <= k)`：目标落入 top-k 的**评测样本**占比（同一用户可对应多个评测样本）。
- `NDCG@k = mean((gt_rank<=k) / log2(gt_rank+1))`：单正样本下 IDCG = 1/log2(2) = 1，
  故 NDCG = DCG = 1/log2(rank+1)（命中时），未命中记 0。

## 2. 独立实现与框架比对 —— 全部一致 ✅

`evaluation_metrics_verification.py` 用**三套**实现交叉验证：
1. 框架 `evaluate_method` 原样誊录（纯 NumPy，函数体不依赖 torch）；
2. 从数学定义独立实现（逐行循环，显式「严格大于 + 等于」求名次）；
3. 基于排序（`np.lexsort`，同分时目标取最差名次）的独立名次实现。

在 **5000×100 随机样例 + 6 组边界样例**（目标唯一最高、目标最低、全等分数、并列最高、
中间名次等）上，三套结果的 HR@5/20、NDCG@5/20 **全部精确一致**（ALL MATCH）。

边界语义确认：
- 目标唯一最高 → rank=1，HR=NDCG=1；
- 全等分数（4 候选）→ 保守口径 rank=4；K=5 时命中、K=3 时判未命中
  （若用「最好名次」口径 rank=1 则 K=3 也会命中，差异体现了并列口径的关键性）。

## 3. 负样本审计（dev / test）

| 检查项 | Grocery dev / test | MovieLens dev / test |
|---|---|---|
| 每样本负样本数 | 99 / 99 | 99 / 99 |
| 行内重复样本数 | **6336 / 6363（≈43%）** | 0 / 0 |
| 含当前目标物品 | 0 / 0 | 0 / 0 |
| 含该用户已交互物品 | 0 / 0 | 0 / 0 |
| 越界 / 未见物品 | 0 / 0 | 0 / 0 |

- 两数据集负样本都**不含目标、不含已交互、不含未见物品**，符合「99 负采样」协议。
- **Grocery 约 43% 样本的 99 个负样本内存在重复**：上游 ReChorus Amazon 预处理
  采样时未去重（MovieLens 的 `preprocess_topk.py` 用 `assigned` 集合显式去重，故无重复）。
  重复负样本使有效唯一候选略少；其对指标的影响方向**不能直接断定**
  （取决于被重复负样本的得分相对目标的高低），属轻微协议不一致，
  需在报告注明但不据此推断指标偏差方向。

## 4. 时间切分与历史构造核查 —— 无未来信息泄漏 ✅（但两数据集协议不同）

**历史构造**（复刻 `SeqReader._append_his_info` + `SequentialModel.Dataset`）：历史 =
该用户「严格早于当前交互」的全部交互，按时间排序取最近 `history_max`(=50) 项。

**直接泄漏核查**（对每个 dev/test 评测样本，逐样本验证其历史）：
| 检查 | Grocery | MovieLens 1M |
|---|---:|---:|
| 历史含「时间晚于当前」的样本数 | **0** | **0** |
| 历史含「当前目标物品自身」的样本数 | 0 | 0 |
| dev 样本历史含 test 项的样本数 | 0 | 0 |
| 历史含「与当前同时间戳」的样本数 | 9 993 / 29 362 | 1 139 / 5 436 |
| test 样本历史含 dev 项的样本数 | 14 681（预期） | 917（预期） |

- 「未来时间泄漏 = 0」与「dev 历史不含 test 项」两条**直接证明无未来信息泄漏**、
  且选模所用验证集未被测试集信息污染（补充了此前仅靠 `bad_self` 无法直接证明的问题）。
- 「同时间戳」表示历史里存在与当前样本时间戳相同的项（Amazon 时间戳较粗、MovieLens 秒级），
  并列项的顺序由稳定排序决定，属非泄漏但需注意。

**按用户切分顺序**：
| | MovieLens 1M | Grocery |
|---|---|---|
| 同时出现在 train+dev+test 的用户数 | 116 | 14 681 |
| 违反 train<dev<test 时序的用户数 | 0 | 7 490（时间并列所致） |

**时间切分协议**（两者不同，但都无泄漏）：
| | MovieLens 1M | Grocery |
|---|---|---|
| 协议 | 全局按天时序切分（8:1:1） | **按用户留一法（leave-2-out）** |
| train.max < dev.min < test.min（全局） | ✅ 是 | 否（跨 split 时间交织） |
| dev/test 含义 | 末 10% 天数的交互 | 每用户各 1 条：dev=倒数第二、test=最后 |

- Grocery 的 dev/test 覆盖与 train 相同的全程时间（[2006,2014]），是因为不同用户流失时间
  不同，其「最后一项」散落在整个时间轴，并非随机切分；且 Amazon 时间戳较粗导致大量并列，
  留一法的「最后/倒数第二」按行序而非严格唯一时间确定（7 490 用户因此出现 train/dev 时间并列）。
- **结论**：两者历史构造均无未来信息泄漏；MovieLens 是「全局时序泛化」评测、
  Grocery 是「留一法」评测，跨数据集对比时需注意这一协议差异。

## 5. 候选集一致性与选模 —— ✅

- 三模型 `GRU4Rec / SASRec / ELCRec(Full)` 均声明 `reader='SeqReader'`、`runner='BaseRunner'`
  （grep 模型源码确认），故数据读取、历史构造、候选集（目标 + 99 负样本）完全一致。
- `BaseRunner.train()` 中 `main_metric='NDCG@20'`：每个 epoch 在**验证集**上算 dev NDCG@20，
  `best_epoch = argmax(dev NDCG@20)`，加载该最优 checkpoint 后再在测试集汇报 HR@5/20、NDCG@5/20。
  即**最佳模型按验证集 NDCG@20 选取**，测试集只用于最终汇报，无测试集信息参与选模。

## 6. 结论汇总

1. HR/NDCG 实现正确，独立复现与框架逐项一致（含并列边界）。
2. 负采样整体规范（99 项、不含目标/已交互/未见），唯一瑕疵是 Grocery 负样本行内重复（≈43%）。
3. 时间切分与历史构造**均无数据泄漏**；MovieLens 为全局时序切分、Grocery 为留一法。
4. 三模型同一候选集、同一 reader/runner；最佳模型按验证集 NDCG@20 选取。
