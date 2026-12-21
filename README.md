# ELCRec-ReChorus

## End-to-end Learnable Clustering for Intent Learning in Recommendation

机器学习理论课程大作业：ELCRec 论文方法复现、跨数据集实验与意图坍塌探索。

### 研究依据

- Paper: https://arxiv.org/abs/2401.05975v5
- Official ELCRec: https://github.com/yueliu1999/ELCRec
- Official commit: ad6e1c806c43df406f92e5671149ef28a705180f
- ReChorus: https://github.com/THUwangcy/ReChorus
- ReChorus commit: c164ec4303cc20ddcfbd1b57de366a481811d1e5

## 1. 项目简介

本项目在 ReChorus 推荐系统框架中复现 ELCRec 的可学习聚类与意图辅助对比学习机制，并在 Amazon Grocery and Gourmet Food 和 MovieLens 1M 数据集上进行对照实验。

主要研究内容：

- 实现端到端可学习聚类模块 ELCM。
- 实现最近意图中心分配及梯度传播。
- 集成序列编码器、数据增强与意图辅助对比学习。
- 比较 GRU4Rec、SASRec 与 ELCRec。
- 分析聚类中心利用率、硬分配坍塌及行为表征集中现象。
- 探索余弦分配、边际均衡与信息最大化正则化。

本项目属于原论文方法在不同框架和数据设置下的迁移复现，不是原论文全部实验结果的精确复现。

## 2. 模型实现

| 模型 | 功能 |
|---|---|
| GRU4Rec | 循环神经网络序列推荐基线 |
| SASRec | 自注意力序列推荐基线 |
| ELCRec | ELCM 模块集成版本 |
| ELCRecFull | 包含意图辅助对比学习的正式复现版本 |
| ELCRecCosine | 归一化余弦意图分配探索 |
| ELCRecBalanced | 边际分配均衡正则化探索 |
| ELCRecInfo | 信息最大化正则化探索 |

正式实验中的 ELCRec 对应 ELCRecFull。

Cosine、Balanced 和 Info 是本项目的探索性扩展，并非原论文提出的模型。

聚类中心分离损失采用论文公式中非对角距离项的平均值，而不是官方参考代码中包含对角项的完整距离矩阵平均值。

## 3. 项目结构

- src/models/sequential/：推荐模型实现
- src/utils/elcrec_cluster.py：可学习聚类核心模块
- src/test_elcm_integration.py：ELCM 集成测试
- src/test_elcrec_full.py：完整模型测试
- src/test_elcrec_balance.py：均衡模块测试
- src/test_elcrec_info.py：信息最大化模块测试
- src/analyze_*.py：意图与表征诊断程序
- src/compare_*.py：改进方法对照分析程序
- data/：数据说明与预处理脚本
- configs/：正式实验参数与数据哈希
- environments/：实际实验环境配置
- scripts/：正式实验运行与数据校验程序
- results/phase1/：第一阶段实验结果及科研图表
- docs/：上游文档与项目说明

部分历史诊断脚本保留了实验时的本地目录引用，需要根据 checkpoint 和实际数据路径调整。

## 4. 实验环境

- Windows
- Python 3.10.22
- PyTorch 2.4.1+cu124
- NVIDIA GeForce RTX 4060 Laptop GPU
- NumPy 1.26.4
- Pandas 2.2.3
- SciPy 1.14.1

安装说明见 [Environment Setup](environments/README.md)。

根目录 requirements.txt 为 ReChorus 上游原始配置；
本项目实际使用的依赖配置位于 environments/。

## 5. 数据准备

本仓库不重新分发原始数据、处理后的交互数据和模型权重。

### Amazon Grocery and Gourmet Food

获取 ReChorus 指定上游版本中的：

- train.csv
- dev.csv
- test.csv

上游数据目录：

https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food

请遵守原始数据集的使用条件。

将三个文件放入：

    data/Grocery_and_Gourmet_Food/

### MovieLens 1M

数据来源：https://grouplens.org/datasets/movielens/1m/

下载并解压原始 MovieLens 1M 数据集，保留以下路径：

    data/MovieLens_1M/ml-1m.zip
    data/MovieLens_1M/ml-1m/ratings.dat

预处理代码位于：

    data/MovieLens_1M/preprocess_topk.py

从仓库根目录执行以下命令生成数据：

    python data/MovieLens_1M/preprocess_topk.py

预处理程序会拒绝覆盖已经存在的数据文件。

数据处理采用迭代 5-core、评分阈值 4、全局时间切分、
冷启动过滤以及固定种子的评测负采样。

具体配置见 configs/movielens_preprocessing_manifest.json。

冻结版本的数据统计如下：

| Split | Interactions |
|---|---:|
| Train | 568761 |
| Dev | 2562 |
| Test | 2874 |

### 数据完整性验证

从仓库根目录运行：

    python scripts/verify_data.py --training-only

预期结果为六个训练及评测文件全部通过校验。

如果已经准备好完整 MovieLens 原始文件及预处理产物，可运行：

    python scripts/verify_data.py

完整冻结清单包含 12 项文件。

数据文件应与 configs/dataset_hashes.csv 中记录的文件大小与 SHA-256 一致。

## 6. 正式实验运行

正式实验配置位于 configs/formal_experiments.json。

### 命令预检

    python scripts/run_formal.py --check-cli

该命令默认仅验证并展示六组实验命令，不开始训练。

### 单组实验预览

    python scripts/run_formal.py --dataset MovieLens_1M --model ELCRecFull

### 正式运行单组实验

    python scripts/run_formal.py --dataset MovieLens_1M --model ELCRecFull --execute

### 正式运行全部实验

    python scripts/run_formal.py --execute

正式运行需要两个数据集的六个 CSV 文件及可用的 CUDA 环境。

也可通过 --data-dir 指定外部数据根目录。

新的实验结果保存在独立的 runs/ 子目录中，不覆盖原始实验结果。

发布版运行程序已经通过模型参数解析和命令生成测试。
完整的新环境复跑尚待验证。

## 7. 正式实验结果

采用相同的数据划分和候选集协议，
以验证集 NDCG@20 选择最佳模型，再汇报测试集指标。

以下为实际运行记录中的正式测试集结果，随机种子为 1。

| Dataset | Model | HR@5 | HR@20 | NDCG@5 | NDCG@20 |
|---|---|---:|---:|---:|---:|
| Grocery | GRU4Rec | 0.3421 | 0.5718 | 0.2425 | 0.3078 |
| Grocery | SASRec | 0.3549 | 0.5475 | 0.2634 | 0.3177 |
| Grocery | ELCRec | 0.3586 | 0.5667 | 0.2703 | 0.3292 |
| MovieLens 1M | GRU4Rec | 0.5338 | 0.8205 | 0.3901 | 0.4729 |
| MovieLens 1M | SASRec | 0.5240 | 0.8132 | 0.3880 | 0.4708 |
| MovieLens 1M | ELCRec | 0.5080 | 0.7978 | 0.3649 | 0.4480 |

![Formal experiment results](results/phase1/figures/01_formal_test.png)

ELCRec 在 Grocery 数据集上取得部分指标优势，
但在 MovieLens 1M 上未超越两种基线。

完整数据表为 results/phase1/tables/formal_reproduction.csv。

## 8. 意图坍塌与拓展研究

### 意图坍塌诊断

正式 ELCRec 模型在两个数据集的验证集上均出现硬意图分配集中：

- 设定意图中心数：256
- 实际活跃意图中心数：1
- 最大簇占比：100%

![Intent collapse](results/phase1/figures/04_formal_intent_collapse.png)

### 信息最大化改进

本项目探索了边际均衡与条件熵约束相结合的信息最大化目标。

在与 ELCRecCosine 配对的探索实验中：

| Dataset | Seeds | Cosine NDCG@20 | Info NDCG@20 |
|---|---:|---:|---:|
| Grocery | 3 | 0.36390 | 0.37423 |
| MovieLens 1M | 1 | 0.42660 | 0.43290 |

上述结果均来自验证集，训练预算为 10 epochs。

![Multi-seed comparison](results/phase1/figures/07_multiseed_performance.png)

Grocery 三随机种子的验证集 NDCG@20 均取得正向提升，
均值相对提升约 2.84%。

但硬分配集中仍然显著，目前不能认为意图坍塌已被彻底解决，
也不能据此宣称具有统计显著性或获得了真实语义意图。

## 9. 实验归档与科研图表

第一阶段实验成果包括：

- 23 组 ReChorus 训练记录
- 298 条逐轮训练记录
- 6 组正式对照实验
- 11 张科研图表
- 11 份实验数据表

详细图表索引见 [Phase 1 Results](results/phase1/README.md)。

绘图脚本、依赖配置及审计记录均保存在 results/phase1/。

绘图脚本使用 results/phase1/ELCRec_phase1_public_evidence.zip 中的公开实验证据包。
实验数据表中的原始 checkpoint 路径仅用于历史实验追踪。

## 10. 当前验证状态与局限

已完成：

- ELCM 独立数值与梯度验证
- ReChorus 真实 batch 集成测试
- 两数据集六组正式对照实验
- 意图坍塌及表征空间诊断
- 三种探索性改进方法
- 第一阶段代码、环境与结果归档
- 12/12 数据及相关文件哈希检查
- 六组实验参数解析与命令生成检查

尚未完成：

- 发布版本从全新环境完整复跑
- 对原论文全部数据集及实验设置的精确复现
- 对信息最大化方法的充分统计显著性验证
- 在两个数据集上彻底解决硬意图分配坍塌

## 11. Acknowledgements and License

本项目基于 ReChorus 框架，并参考 ELCRec 论文与官方实现。

原始版权和许可证声明予以保留。

- ReChorus: Chenyang Wang.
- ELCRec: yueliu1999 and the original paper authors.

本项目的实验结果与改进结论来自本课程研究，
不代表原论文作者的研究结论。


