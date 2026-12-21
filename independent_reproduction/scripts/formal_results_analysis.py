# -*- coding: utf-8 -*-
"""任务四：正式实验结果分析（基于 results/phase1 已有记录，不重新训练）。

产出：
  tables/formal_results_analysis.csv          六组正式实验汇总（含参数/耗时/收敛）
  figures/fig_exp_01_metrics_comparison.{png,pdf}
  figures/fig_exp_02_convergence.{png,pdf}
  figures/fig_exp_03_params_performance.{png,pdf}
  figures/fig_exp_04_training_efficiency.{png,pdf}

运行：python independent_reproduction/scripts/formal_results_analysis.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "phase1" / "tables"
OUT = ROOT / "independent_reproduction"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.labelcolor": "#243444",
    "axes.edgecolor": "#98a5ae", "xtick.color": "#243444", "ytick.color": "#243444",
    "figure.dpi": 130, "savefig.dpi": 300, "pdf.fonttype": 42,
    "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.2, "legend.frameon": False,
})

C_MODEL = {"GRU4Rec": "#5b8def", "SASRec": "#f0a35e", "ELCRec": "#7d5ba6"}
C_DS = {"Grocery": "#5b8def", "MovieLens 1M": "#f0a35e"}
METRICS = ["HR@5", "HR@20", "NDCG@5", "NDCG@20"]
MODELS = ["GRU4Rec", "SASRec", "ELCRec"]


def load():
    f = pd.read_csv(SRC / "formal_reproduction.csv", encoding="utf-8-sig")
    f = f.dropna(subset=["run", "model"]).reset_index(drop=True)
    f["dataset"] = f["dataset"].str.strip()
    # 统一模型标签：ELCRecFull -> ELCRec
    f["model"] = f["model"].replace("ELCRecFull", "ELCRec")
    e = pd.read_csv(SRC / "epoch_metrics.csv", encoding="utf-8-sig")
    # 汇总每个 run 的训练耗时
    timing = e.groupby("run")["training_seconds"].agg(total="sum", mean="mean", epochs="count").reset_index()
    timing.columns = ["run", "total_train_seconds", "mean_epoch_seconds", "n_epochs"]
    f = f.merge(timing, on="run", how="left")
    return f, e


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    f, e = load()
    # 汇总表
    cols = ["dataset", "model", "parameters", "best_epoch", "n_epochs",
            "total_train_seconds", "mean_epoch_seconds",
            "test_HR@5", "test_HR@20", "test_NDCG@5", "test_NDCG@20"]
    f[cols].sort_values(["dataset", "model"]).to_csv(
        TAB / "formal_results_analysis.csv", index=False, encoding="utf-8-sig", float_format="%.6g")

    # ---- 图 1：四项指标对比（分组柱状） ----
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.suptitle("Formal reproduction: held-out test ranking metrics (seed=1)", fontsize=15, fontweight="bold")
    for ax, m in zip(axs.ravel(), METRICS):
        x = np.arange(len(MODELS))
        w = 0.36
        for i, ds in enumerate(["Grocery", "MovieLens 1M"]):
            vals = []
            for mdl in MODELS:
                row = f[(f.dataset == ds) & (f.model == mdl)]
                vals.append(row[f"test_{m}"].iloc[0])
            bars = ax.bar(x + i * w, vals, w, label=ds, color=C_DS[ds], alpha=0.9)
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], fontsize=8, padding=2)
        ax.set_xticks(x + w / 2, MODELS)
        ax.set_ylabel(m)
        ax.set_title(m)
        if m == "NDCG@5":
            ax.legend(fontsize=9, loc="lower right")
        # 纵轴从 0 起，避免截断基线夸大差异；顶部留白容纳柱顶标签
        allv = [f[f"test_{m}"].min(), f[f"test_{m}"].max()]
        ax.set_ylim(0, allv[1] * 1.12)
    save(fig, "fig_exp_01_metrics_comparison")

    # ---- 图 2：验证集收敛曲线（dev NDCG@20 vs epoch） ----
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.suptitle("Formal reproduction: validation (dev NDCG@20) trajectories", fontsize=15, fontweight="bold")
    for ax, ds in zip(axs, ["Grocery", "MovieLens 1M"]):
        for mdl in MODELS:
            run = f[(f.dataset == ds) & (f.model == mdl)]["run"].iloc[0]
            sub = e[e.run == run].sort_values("epoch")
            best = f[(f.dataset == ds) & (f.model == mdl)]["best_epoch"].iloc[0]
            ax.plot(sub.epoch, sub["dev_NDCG@20"], color=C_MODEL[mdl], lw=2, label=mdl)
            ax.scatter([best], [sub[sub.epoch == best]["dev_NDCG@20"].iloc[0]],
                       color=C_MODEL[mdl], zorder=5, s=60, marker="*", edgecolor="white")
        ax.set_title(ds)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("dev NDCG@20")
        ax.legend(fontsize=9, loc="lower right")
    save(fig, "fig_exp_02_convergence")

    # ---- 图 3：参数量 vs 性能（散点） ----
    fig, ax = plt.subplots(figsize=(8, 5.4))
    fig.suptitle("Parameter count vs test NDCG@20", fontsize=15, fontweight="bold")
    # 两个数据集各成簇，逐点指定标签偏移避免重叠
    offsets = {
        ("Grocery", "GRU4Rec"): (14, 12),
        ("Grocery", "SASRec"): (14, -16),
        ("Grocery", "ELCRec"): (16, 2),
        ("MovieLens 1M", "GRU4Rec"): (14, 12),
        ("MovieLens 1M", "SASRec"): (14, -16),
        ("MovieLens 1M", "ELCRec"): (16, 2),
    }
    for mdl in MODELS:
        sub = f[f.model == mdl]
        for _, r in sub.iterrows():
            ax.scatter(r["parameters"], r["test_NDCG@20"], color=C_MODEL[mdl],
                       marker="o", s=110, edgecolor="white", linewidth=1)
            ox, oy = offsets.get((r.dataset, mdl), (10, -2))
            ax.annotate(f"{r.dataset}\n{mdl}", (r["parameters"], r["test_NDCG@20"]),
                        textcoords="offset points", xytext=(ox, oy), fontsize=8, color="#243444")
    ax.set_xlabel("Number of trainable parameters")
    ax.set_ylabel("test NDCG@20")
    ax.grid(axis="both", alpha=0.15)
    ax.margins(x=0.18, y=0.18)
    save(fig, "fig_exp_03_params_performance")

    # ---- 图 4：训练效率（每轮耗时 / 总耗时） ----
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    fig.suptitle("Training efficiency: cost per epoch and total cost", fontsize=15, fontweight="bold")
    ax = axs[0]
    x = np.arange(len(MODELS)); w = 0.36
    for i, ds in enumerate(["Grocery", "MovieLens 1M"]):
        vals = [f[(f.dataset == ds) & (f.model == mdl)]["mean_epoch_seconds"].iloc[0] for mdl in MODELS]
        bars = ax.bar(x + i * w, vals, w, label=ds, color=C_DS[ds], alpha=0.9)
        ax.bar_label(bars, labels=[f"{v:.0f}s" for v in vals], fontsize=8, padding=2)
    ax.set_xticks(x + w / 2, MODELS); ax.set_ylabel("Seconds per epoch"); ax.set_title("Cost per epoch")
    ax.legend(fontsize=9)
    ax = axs[1]
    for i, ds in enumerate(["Grocery", "MovieLens 1M"]):
        vals = [f[(f.dataset == ds) & (f.model == mdl)]["total_train_seconds"].iloc[0] for mdl in MODELS]
        bars = ax.bar(x + i * w, vals, w, label=ds, color=C_DS[ds], alpha=0.9)
        ax.bar_label(bars, labels=[f"{v:.0f}s" for v in vals], fontsize=8, padding=2)
    ax.set_xticks(x + w / 2, MODELS); ax.set_ylabel("Total training time (s)"); ax.set_title("Total cost")
    save(fig, "fig_exp_04_training_efficiency")

    # ---- 控制台汇总 ----
    print("=" * 100)
    print(f[cols].sort_values(["dataset", "model"]).to_string(index=False))
    print("=" * 100)
    print("参数差验证：ELCRec 参数 - SASRec 参数 =",
          f[(f.model == "ELCRec") & (f.dataset == "Grocery")].parameters.iloc[0]
          - f[(f.model == "SASRec") & (f.dataset == "Grocery")].parameters.iloc[0],
          "（应为 256×64 + 64 = 16448，即聚类中心 + mask 向量）")


if __name__ == "__main__":
    main()
