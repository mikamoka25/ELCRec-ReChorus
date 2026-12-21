# ELCRec-ReChorus｜Phase 1 实验结果与科研图表

冻结时间：2026-12-19；对应本地归档 phase1_20261219_181348。
本包是根据用户实际运行后提供的 ELCRec_phase1_review.zip 生成的二次分析产物，不是重新训练的结果。

## 1. 审计范围
- ZIP 可正常读取，92 个条目；其中 80 个原始结果文件 SHA-256 和冻结清单完全一致。
- 23 组 ReChorus 训练、298 条逐轮记录、6 组正式实验、38 条意图诊断原始记录、4 条表征诊断记录。
- 各比较图按相应 checkpoint、数据集、模型、随机种子与视图匹配，去除重复诊断；配对性能 8 组，配对意图诊断 16 条（含原始和增强视图）。
- 本次只验证 review 包所含记录，未获得完整源代码快照、原始数据和权重的实际字节，不能替代完整冻结归档的复跑。

## 2. 图表索引（每张均有 300 dpi PNG 与 PDF）
| 编号 | 内容 | 使用场景 |
|---|---|---|
| 01 | 两数据集、三模型正式测试集指标 | 主实验结果 |
| 02 | 正式训练验证集收敛曲线 | 学习过程、选模 |
| 03 | ICL 权重与 pooling 探索 | 实现选择与调参 |
| 04 | 正式模型意图分配坍塌 | 失败诊断 |
| 05 | SASRec 与 ELCRec 表征统计 | 表征几何分析 |
| 06 | Mean / Cosine / Balanced / Info 比较 | 单种子探索与硬分配 |
| 07 | Grocery 三种子的 Cosine 与 Info 性能比较 | 稳健性初查 |
| 08 | Grocery 三种子的配对意图诊断 | 坍塌缓解程度 |
| 09 | Info 相对 Cosine 的跨数据集验证结果 | 泛化初查 |
| 10 | 本项目模型与 Info 扩展示意图 | 方法说明（非实测数据图） |
| 11 | 软分配、条件熵、归一化互信息对照 | 解释为何边际均衡不够 |

正式结果用测试集；探索与消融采用验证集，不能拿探索验证集指标直接替代正式测试集指标。三种子误差棒是样本标准差，MovieLens 只有一个种子、不计算标准差。活跃簇数量不能代替有效簇数（exp(H)）或最大簇占比。软分配广泛不代表硬分配多样；互信息提高也不代表已经获得真实语义意图。这里的归一化互信息是 I(X;C)/log(K)，不是与人工意图标签比较得到的 NMI。

## 3. 数据表
tables/ 中保留正式结果、全部训练记录、逐轮记录、诊断记录、配对比较与统计汇总；使用 UTF-8 BOM CSV 便于 Windows Excel 查看。audit.json 为审计摘要，数值来源以原始日志为准。示意图属于作者实现解释，不应冒充论文原图。

## 4. 复现本包图表
准备原始 review ZIP，建立独立的绘图环境（不要修改已冻结的训练环境）。
```powershell
python -m pip install -r requirements.txt
python build_figures.py "E:\path\ELCRec_phase1_review.zip" "E:\path\phase1_figures_regenerated"
```
预期输出 audit.json 中 status 为 PASS，11 张 PNG 与 11 张 PDF。绘图只读取原始 review ZIP，不训练、不修改 checkpoint、不修改训练工程。

## 5. 阶段结论
正式结果仅代表 ReChorus 上的平台迁移与新数据设置，不是原论文原数据、原评测协议的精确结果复现。
原始硬分配在两数据集验证集均出现单簇坍塌。Info 是探索性扩展，Grocery 三种子、MovieLens 单种子的验证性能呈正向变化，但仍存在明显硬分配集中，不能宣称彻底解决。

## Public evidence bundle

ELCRec_phase1_public_evidence.zip contains the original experiment
records required by the figure generation script.

The official-reference compatibility run artifacts are excluded.
All retained original entries are byte-for-byte unchanged.

To regenerate figures, use a separate plotting environment and run
the following commands from the repository root:

    python -m pip install -r results/phase1/requirements.txt
    python results/phase1/build_figures.py results/phase1/ELCRec_phase1_public_evidence.zip runs/phase1_plot_check

The public evidence bundle has been tested successfully.
All 11 regenerated CSV files matched the archived tables.
