# -*- coding: utf-8 -*-
"""任务二：数据集统计与特征分析（Grocery 与 MovieLens 1M）。

产出：
  tables/dataset_summary.csv                    核心统计对比
  tables/user_sequence_length_distribution.csv  用户历史长度分布（分箱）
  tables/item_popularity_distribution.csv       物品交互次数分布（分箱）
  figures/fig_ds_01_split_sizes.{png,pdf}
  figures/fig_ds_02_user_seq_len.{png,pdf}
  figures/fig_ds_03_item_popularity.{png,pdf}
  figures/fig_ds_04_cumulative_concentration.{png,pdf}
  figures/fig_ds_05_concentration_and_density.{png,pdf}

运行：从仓库根目录  python independent_reproduction/scripts/dataset_statistics.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "independent_reproduction"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# —— 与 results/phase1/build_figures.py 一致的科研绘图风格 ——
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#243444",
    "axes.edgecolor": "#98a5ae",
    "xtick.color": "#243444",
    "ytick.color": "#243444",
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.2,
    "legend.frameon": False,
})

DATASETS = {
    "Grocery": DATA / "Grocery_and_Gourmet_Food",
    "MovieLens 1M": DATA / "MovieLens_1M",
}
C_DATASET = {"Grocery": "#5b8def", "MovieLens 1M": "#f0a35e"}


def load(ds: str, split: str) -> pd.DataFrame:
    """读取 user_id/item_id/time 三列（跳过 neg_items 与上下文列）。"""
    p = DATASETS[ds] / f"{split}.csv"
    return pd.read_csv(
        p, sep="\t", header=0, usecols=[0, 1, 2],
        names=["user_id", "item_id", "time"],
        dtype={"user_id": np.int64, "item_id": np.int64, "time": np.int64},
    )


def gini(x: np.ndarray) -> float:
    """基尼系数（衡量物品交互次数的不均匀程度，0=完全均匀，1=极度集中）。"""
    x = np.sort(x).astype(float)
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * (idx * x).sum() - (n + 1) * x.sum()) / (n * x.sum()))


def long_tail_stats(counts: pd.Series):
    """物品交互次数的长尾统计。counts 为**训练集**每物品交互次数。"""
    counts = counts.sort_values(ascending=False)
    n_items_train = len(counts)
    total = int(counts.sum())
    out = {
        "n_items_train": n_items_train,       # 训练集出现的物品数
        "train_interactions": total,          # 训练集交互总数
        "item_mean": float(counts.mean()),
        "item_median": float(counts.median()),
        "item_max": int(counts.max()),
        "item_min": int(counts.min()),
        "items_with_1_interaction": int((counts == 1).sum()),
        "items_lt5": int((counts < 5).sum()),
        "items_ge20": int((counts >= 20).sum()),
        "gini": gini(counts.values),
    }
    # top-k% 物品（按训练集交互次数降序）贡献的交互占比
    for pct in [1, 5, 10, 20]:
        k = max(1, int(np.ceil(n_items_train * pct / 100)))
        out[f"top{pct}pct_items_share"] = float(counts.iloc[:k].sum() / total)
    return out, counts


def analyze(ds: str):
    train = load(ds, "train")
    dev = load(ds, "dev")
    test = load(ds, "test")
    all_df = pd.concat([train, dev, test], ignore_index=True)

    # 全量（train+dev+test）用户与物品数
    n_users = int(all_df["user_id"].nunique())
    n_items = int(all_df["item_id"].nunique())
    # 训练集单独口径
    n_users_train = int(train["user_id"].nunique())
    n_items_train = int(train["item_id"].nunique())
    n_train, n_dev, n_test = len(train), len(dev), len(test)
    n_total = n_train + n_dev + n_test

    # 密度口径：训练集交互数 / (全量用户数 × 全量物品数)
    density_train = n_train / (n_users * n_items)
    density_total = n_total / (n_users * n_items)

    # 用户历史（训练集）序列长度
    seq_len = train.groupby("user_id").size()
    # 物品交互次数（训练集）
    item_cnt = train.groupby("item_id").size()

    summary = {
        "dataset": ds,
        "n_users": n_users,
        "n_users_train": n_users_train,
        "n_items": n_items,
        "n_items_train": n_items_train,
        "n_train": n_train,
        "n_dev": n_dev,
        "n_test": n_test,
        "n_total": n_total,
        "train_ratio": n_train / n_total,
        "dev_ratio": n_dev / n_total,
        "test_ratio": n_test / n_total,
        "density_train": density_train,
        "sparsity_train": 1 - density_train,
        "user_seq_mean": float(seq_len.mean()),
        "user_seq_median": float(seq_len.median()),
        "user_seq_std": float(seq_len.std()),
        "user_seq_min": int(seq_len.min()),
        "user_seq_max": int(seq_len.max()),
    }
    lt, counts = long_tail_stats(item_cnt)
    summary.update(lt)
    return summary, seq_len, counts


# ============ 计算 ============
rows, seq_lens, item_counts = [], {}, {}
for ds in DATASETS:
    s, sl, ic = analyze(ds)
    rows.append(s)
    seq_lens[ds] = sl
    item_counts[ds] = ic

summary = pd.DataFrame(rows)
summary.to_csv(TAB / "dataset_summary.csv", index=False, encoding="utf-8-sig", float_format="%.6g")

# 分箱分布表（用户历史长度 / 物品交互次数）
def bin_table(series: pd.Series, label: str):
    v = series.values
    lo, hi = int(v.min()), int(v.max())
    if hi - lo <= 40:
        bins = np.arange(lo, hi + 1, 1)
    else:
        bins = np.logspace(np.log10(max(lo, 1)), np.log10(hi), 25)
        bins = np.unique(np.round(bins).astype(int))
    hist, edges = np.histogram(v, bins=bins)
    return pd.DataFrame({
        label: [f"{int(edges[i])}-{int(edges[i + 1]) - 1}" if edges[i + 1] - edges[i] > 1
                else str(int(edges[i])) for i in range(len(hist))],
        "count": hist,
        "share": hist / len(v),
    })

seq_bins = {}
item_bins = {}
for ds in DATASETS:
    seq_bins[ds] = bin_table(seq_lens[ds], "user_seq_len_bin")
    seq_bins[ds]["dataset"] = ds
    item_bins[ds] = bin_table(item_counts[ds], "item_popularity_bin")
    item_bins[ds]["dataset"] = ds

pd.concat(seq_bins.values(), ignore_index=True).to_csv(
    TAB / "user_sequence_length_distribution.csv", index=False, encoding="utf-8-sig")
pd.concat(item_bins.values(), ignore_index=True).to_csv(
    TAB / "item_popularity_distribution.csv", index=False, encoding="utf-8-sig")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ============ 图 1：切分样本数与比例 ============
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
fig.suptitle("Dataset splits: sample counts and ratios", fontsize=15, fontweight="bold")
for ax, ds in zip(axs, DATASETS):
    s = summary[summary.dataset == ds].iloc[0]
    splits = ["train", "dev", "test"]
    vals = [s[f"n_{sp}"] for sp in splits]
    ratios = [s[f"{sp}_ratio"] for sp in splits]
    bars = ax.bar(splits, vals, color=C_DATASET[ds], alpha=0.9)
    ax.set_title(ds)
    ax.set_ylabel("Samples")
    ax.bar_label(bars, labels=[f"{v:,}\n({r:.1%})" for v, r in zip(vals, ratios)], fontsize=9, padding=2)
    ax.yaxis.set_major_formatter(lambda x, _: f"{x/1e3:.0f}k" if x >= 1e3 else f"{x:.0f}")
save(fig, "fig_ds_01_split_sizes")

# ============ 图 2：用户历史序列长度分布 ============
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
fig.suptitle("User history sequence length distribution (train)", fontsize=15, fontweight="bold")
for ax, ds in zip(axs, DATASETS):
    v = seq_lens[ds].values
    bins = np.logspace(np.log10(max(v.min(), 1)), np.log10(v.max()), 30) if v.max() > 1 else [0, 1, 2]
    ax.hist(v, bins=bins, color=C_DATASET[ds], alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    s = summary[summary.dataset == ds].iloc[0]
    ax.set_title(ds)
    ax.set_xlabel("Sequence length (train interactions per user)")
    ax.set_ylabel("Number of users")
    ax.text(0.03, 0.97, f"mean={s.user_seq_mean:.1f}\nmedian={s.user_seq_median:.0f}\nmax={s.user_seq_max}",
            transform=ax.transAxes, va="top", fontsize=9, color="#243444",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="#e2e8f0"))
save(fig, "fig_ds_02_user_seq_len")

# ============ 图 3：物品交互次数分布 ============
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
fig.suptitle("Item popularity distribution (train)", fontsize=15, fontweight="bold")
for ax, ds in zip(axs, DATASETS):
    v = item_counts[ds].values
    bins = np.logspace(np.log10(max(v.min(), 1)), np.log10(v.max()), 30)
    ax.hist(v, bins=bins, color=C_DATASET[ds], alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    s = summary[summary.dataset == ds].iloc[0]
    ax.set_title(ds)
    ax.set_xlabel("Interactions per item")
    ax.set_ylabel("Number of items")
    ax.text(0.97, 0.97, f"1-interaction items: {s.items_with_1_interaction:,}\nGini={s.gini:.3f}",
            transform=ax.transAxes, va="top", ha="right", fontsize=9, color="#243444",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="#e2e8f0"))
save(fig, "fig_ds_03_item_popularity")

# ============ 图 4：累计集中度曲线（交互占比 vs 物品占比，Lorenz） ============
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
fig.suptitle("Cumulative concentration curve: interaction share vs item share", fontsize=15, fontweight="bold")
for ax, ds in zip(axs, DATASETS):
    c = item_counts[ds].sort_values(ascending=False)
    cum = np.cumsum(c.values) / c.sum()
    x = np.linspace(0, 1, len(c))  # 物品累计占比（0~1），配合 PercentFormatter 显示 0%~100%
    ax.plot(x, cum, color=C_DATASET[ds], lw=2)
    ax.plot([0, 1], [0, 1], ls="--", color="#cbd5e1", lw=1)
    ax.set_title(ds)
    ax.set_xlabel("Cumulative share of items")
    ax.set_ylabel("Cumulative share of interactions")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for pct in [1, 5, 10, 20]:
        k = int(np.ceil(len(c) * pct / 100))
        ax.annotate(f"top {pct}% items → {cum[k-1]:.0%}", xy=(pct / 100, cum[k-1]),
                    xytext=(pct / 100 + 0.03, cum[k-1] - 0.09), fontsize=8, color="#243444",
                    arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=0.6))
save(fig, "fig_ds_04_cumulative_concentration")

# ============ 图 5：top-k 集中度与稀疏度对比 ============
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
fig.suptitle("Concentration and sparsity comparison", fontsize=15, fontweight="bold")
ax = axs[0]
labels = ["1%", "5%", "10%", "20%"]
x = np.arange(len(labels))
w = 0.36
for i, ds in enumerate(DATASETS):
    s = summary[summary.dataset == ds].iloc[0]
    vals = [s[f"top{p}pct_items_share"] * 100 for p in [1, 5, 10, 20]]
    ax.bar(x + i * w, vals, w, label=ds, color=C_DATASET[ds], alpha=0.9)
    ax.bar_label(ax.containers[i], labels=[f"{v:.0f}%" for v in vals], fontsize=8, padding=2)
ax.set_xticks(x + w / 2, [f"top {l} items" for l in labels])
ax.set_ylabel("Share of interactions (%)")
ax.set_title("Interaction share of top-k items")
ax.legend(fontsize=9)
ax = axs[1]
dens = [summary[summary.dataset == ds].iloc[0].density_train * 100 for ds in DATASETS]
bars = ax.bar(list(DATASETS), dens, color=[C_DATASET[d] for d in DATASETS], alpha=0.9, width=0.5)
ax.bar_label(bars, labels=[f"{d:.3f}%" for d in dens], fontsize=10, padding=3)
ax.set_ylabel("Density (%) = train / (full users × full items)")
ax.set_title("Data density")
save(fig, "fig_ds_05_concentration_and_density")

# ============ 控制台汇总 ============
print("=" * 100)
print(summary[["dataset", "n_users", "n_users_train", "n_items", "n_items_train", "n_total",
               "density_train", "sparsity_train",
               "user_seq_mean", "user_seq_median", "user_seq_max", "item_mean", "item_median",
               "items_with_1_interaction", "gini"]].to_string(index=False))
print("=" * 100)
print("Saved tables:", [p.name for p in sorted(TAB.glob("*.csv"))])
print("Saved figures:", sorted(p.name for p in FIG.glob("*.png")))
