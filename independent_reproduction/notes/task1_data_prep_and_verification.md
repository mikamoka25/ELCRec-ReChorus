# 任务一：数据集准备与完整性验证

日期：2026-12-21（独立复跑，B 侧）

## 1. 目标
按 README 准备 Grocery 与 MovieLens 1M 数据集，运行仓库校验脚本，
核对训练/验证/测试集是否与仓库冻结的实验数据一致。不训练模型。

## 2. 数据获取

### Grocery_and_Gourmet_Food（Amazon 5-core）
- 来源：上游 ReChorus 仓库固定提交
  `THUwangcy/ReChorus @ c164ec4303cc20ddcfbd1b57de366a481811d1e5`
  的 `data/Grocery_and_Gourmet_Food/{train,dev,test}.csv`。
- 获取方式：raw.githubusercontent.com 在本机被连接重置（网络原因），
  改经 `codeload.github.com` 下载该提交的 tar.gz 快照后解压提取。
- 文件：train.csv / dev.csv / test.csv。

### MovieLens 1M
- 原始 `ml-1m.zip`：来自官方 `https://files.grouplens.org/datasets/movielens/ml-1m.zip`。
  - 该站证书由 InCommon/emSign 链签发，本机 Windows 证书库缺
    「emSign Root CA - G1」导致默认校验失败；
  - 改用 `certifi` 的 Mozilla CA 库（`ssl.create_default_context(cafile=certifi.where())`）
    **保留完整证书校验**下载成功。
- `ml-1m/ratings.dat` 同时从 GitHub 镜像 `ChicagoBoothML/DATA___MovieLens___1M`
  直接取得并核对哈希，两路一致。
- 预处理：`python data/MovieLens_1M/preprocess_topk.py` 生成
  train/dev/test.csv、user2newid.json、item2newid.json、preprocessing_manifest.json。

## 3. 校验结果

### training-only（train/dev/test 六文件）—— 6/6 PASS
```
PASS | Grocery_and_Gourmet_Food\train.csv
PASS | Grocery_and_Gourmet_Food\dev.csv
PASS | Grocery_and_Gourmet_Food\test.csv
PASS | MovieLens_1M\train.csv
PASS | MovieLens_1M\dev.csv
PASS | MovieLens_1M\test.csv
DATA INTEGRITY: PASS
```

### 完整 12 项清单 —— 11/12 PASS
唯一未通过项：`MovieLens_1M/preprocessing_manifest.json`（见下 4.2）。

## 4. 关键发现

### 4.1 Grocery 冻结哈希 = 上游数据 + LF→CRLF 换行符转换
上游 git blob 为 LF 行尾，冻结清单为 CRLF 行尾。逐文件精确验证：

| 文件 | 上游 LF 大小 | 冻结大小 | 差值(=LF 行数) | LF→CRLF 后 SHA256 是否与冻结一致 |
|---|---|---|---:|---|
| train.csv | 2 575 651 | 2 697 544 | 121 893 | ✅ 精确一致 |
| dev.csv   | 8 861 707 | 8 876 389 | 14 682 | ✅ 精确一致 |
| test.csv  | 8 861 188 | 8 875 870 | 14 682 | ✅ 精确一致 |

结论：冻结的 Grocery 数据内容与上游完全一致，只是 Windows `git autocrlf`
在 checkout 时把 LF 转成了 CRLF。独立复现时把上游文件 LF→CRLF 即可通过哈希校验。

### 4.2 MovieLens 预处理跨版本可复现，仅 manifest 版本字符串不同
本机环境 numpy 2.4.3 + pandas 3.0.6，冻结环境为 numpy 1.26.4 + pandas 2.2.3。
运行同一预处理脚本后，train/dev/test 的 **SHA256 与大小完全一致**（确定性：
迭代 5-core、时间切分、`np.random.RandomState` 负采样、CRLF 行尾、字典序 ID 映射）。

`preprocessing_manifest.json` 未过校验，但逐键 diff 后**唯一差异**为：
- `numpy_version`: 2.4.3 ↔ 1.26.4
- `pandas_version`: 3.0.6 ↔ 2.2.3

其余字段（raw_interactions=1000209、core=994338、positive_core=574376、
split_day 831/935、负采样 99、dev/test 各冷启动剔除 89/90、三份 split 的
interactions/users/items 与各自 sha256、min/max time）**全部一致**。

结论：MovieLens 预处理结果与冻结实验数据字节级一致；manifest 仅是环境溯源记录，
版本字符串差异不影响数据本身。若用冻结的 numpy/pandas 版本，可达到 12/12。

## 5. 结论
训练集、验证集、测试集与仓库冻结实验数据**完全一致**（6/6）。
两个未过的非关键项均已定位根因：
- `ml-1m.zip`：初次缺失，补下载官方原始 zip 后已 PASS（哈希 a6898adb…）。
- `preprocessing_manifest.json`：仅环境版本字符串差异，数据统计与哈希全部一致。

## 6. 复现命令（从仓库根目录）
```bash
# Grocery（上游提交，LF→CRLF 后放入 data/Grocery_and_Gourmet_Food/）
# MovieLens 1M
python data/MovieLens_1M/preprocess_topk.py
# 校验
python scripts/verify_data.py --training-only   # 6/6
python scripts/verify_data.py                   # 11/12（manifest 版本串）
```
