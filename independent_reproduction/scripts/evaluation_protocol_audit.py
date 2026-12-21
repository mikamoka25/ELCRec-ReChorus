# -*- coding: utf-8 -*-
"""任务三·评测协议核查：负样本审计 + 时间切分/历史构造的数据泄漏核查。

覆盖任务三第 3、4 项：
  3. dev/test 负样本数量、重复、是否错误包含当前目标物品（及未见物品/已交互物品）。
  4. 时间切分是否时序不重叠；历史行为是否只含「严格早于当前」的交互（无未来信息、无自身）。

运行：python independent_reproduction/scripts/evaluation_protocol_audit.py
"""
import ast
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DATASETS = {
    "Grocery": DATA / "Grocery_and_Gourmet_Food",
    "MovieLens 1M": DATA / "MovieLens_1M",
}


def parse_neg(s):
    if isinstance(s, (list, np.ndarray)):
        return [int(x) for x in s]
    return ast.literal_eval(str(s))


def audit(ds: str):
    print("\n" + "=" * 72)
    print(f"数据集：{ds}")
    print("=" * 72)
    root = DATASETS[ds]

    train = pd.read_csv(root / "train.csv", sep="\t", dtype={"user_id": int, "item_id": int, "time": np.int64})
    dev = pd.read_csv(root / "dev.csv", sep="\t", dtype={"user_id": int, "item_id": int, "time": np.int64})
    test = pd.read_csv(root / "test.csv", sep="\t", dtype={"user_id": int, "item_id": int, "time": np.int64})

    all_df = pd.concat([
        train[["user_id", "item_id", "time"]],
        dev[["user_id", "item_id", "time"]],
        test[["user_id", "item_id", "time"]],
    ], ignore_index=True)
    n_users = int(all_df["user_id"].max()) + 1
    n_items = int(all_df["item_id"].max()) + 1

    # 用户已交互物品集合（train+dev+test）
    clicked = all_df.groupby("user_id")["item_id"].agg(set).to_dict()

    # ---- 第 4 项：时间切分是否时序不重叠 ----
    print("\n[时间切分核查]")
    tr = (int(train["time"].min()), int(train["time"].max()))
    de = (int(dev["time"].min()), int(dev["time"].max()))
    te = (int(test["time"].min()), int(test["time"].max()))
    print(f"  train: [{tr[0]}, {tr[1]}]")
    print(f"  dev  : [{de[0]}, {de[1]}]")
    print(f"  test : [{te[0]}, {te[1]}]")
    print(f"  train.max < dev.min : {tr[1] < de[0]}")
    print(f"  dev.max   < test.min: {de[1] < te[0]}")
    chronological = tr[1] < de[0] and de[1] < te[0]
    print(f"  => 时序不重叠（无未来信息泄漏）：{'是' if chronological else '否（存在时间重叠/随机切分）'}")

    # ---- 历史构造核查：position = 严格早于当前的交互数 ----
    print("\n[历史行为构造核查（复刻 SeqReader._append_his_info）]")
    sort_df = all_df.sort_values(by=["time", "user_id"], kind="mergesort").reset_index(drop=True)
    his = {}
    pos = []
    for uid, iid, t in zip(sort_df["user_id"], sort_df["item_id"], sort_df["time"]):
        if uid not in his:
            his[uid] = []
        pos.append(len(his[uid]))          # 当前交互在历史中的位置 = 之前的交互数
        his[uid].append((iid, t))
    sort_df["position"] = pos
    # 校验不变量：对每一行，其历史 = 该用户在此之前（时间更早）的交互；不含自身与未来
    # 用 position==0 的行（首交互）验证其历史为空；用同一用户相邻时间验证顺序
    first_pos_rows = sort_df[sort_df["position"] == 0]
    print(f"  position==0 的行数（首交互，历史为空）：{len(first_pos_rows)}")
    # 对每个用户，历史长度应随 position 严格递增，且 position 恰好等于该行之前的行数
    bad_self = 0
    for uid, grp in sort_df.groupby("user_id"):
        grp = grp.sort_values("time", kind="mergesort")
        # 历史（position 之前的项）中不应包含当前 item_id
        items = grp["item_id"].tolist()
        positions = grp["position"].tolist()
        for p, it in zip(positions, items):
            if it in items[:p]:
                bad_self += 1
    print(f"  历史包含「当前目标物品自身」的行数：{bad_self}（应为 0）")

    # ---- 第 3 项：负样本审计 ----
    print("\n[负样本审计（dev / test）]")
    for split_name, df in [("dev", dev), ("test", test)]:
        negs = df["neg_items"].apply(parse_neg)
        n = len(df)
        # 1. 数量
        counts = negs.apply(len)
        print(f"  {split_name}: 样本数={n}, 负样本数 min/mean/max = "
              f"{counts.min()}/{counts.mean():.1f}/{counts.max()}")
        # 2. 重复（同一行内）
        dup = negs.apply(lambda x: len(x) != len(set(x)))
        print(f"      行内重复的样本数 = {int(dup.sum())}（应为 0）")
        # 3. 是否包含当前目标物品
        has_target = [int(row["item_id"]) in negs.iloc[i] for i, row in df.reset_index(drop=True).iterrows()]
        print(f"      负样本含「当前目标物品」的样本数 = {int(sum(has_target))}（应为 0）")
        # 4. 是否包含该用户已交互物品（train+dev+test 全集，保守口径）
        has_seen = 0
        for i, row in df.reset_index(drop=True).iterrows():
            if any(x in clicked[int(row["user_id"])] for x in negs.iloc[i]):
                has_seen += 1
        print(f"      负样本含「该用户已交互物品」的样本数 = {has_seen}（应尽量为 0）")
        # 5. 是否含未见/越界物品（id < 1 或 >= n_items）
        flat = np.concatenate(negs.apply(np.array).tolist())
        out_of_range = int(((flat < 1) | (flat >= n_items)).sum())
        print(f"      越界/未见物品计数 = {out_of_range}（应为 0；n_items={n_items}）")

    return chronological, bad_self


if __name__ == "__main__":
    results = {}
    for ds in DATASETS:
        chronological, bad_self = audit(ds)
        results[ds] = (chronological, bad_self)
    print("\n" + "=" * 72)
    print("汇总")
    print("=" * 72)
    for ds, (chrono, bad) in results.items():
        print(f"  {ds}: 时序不重叠={chrono}, 历史含自身行数={bad}")
