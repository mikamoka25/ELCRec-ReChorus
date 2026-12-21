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
    train["split"] = "train"; dev["split"] = "dev"; test["split"] = "test"

    all_df = pd.concat([
        train[["user_id", "item_id", "time", "split"]],
        dev[["user_id", "item_id", "time", "split"]],
        test[["user_id", "item_id", "time", "split"]],
    ], ignore_index=True)
    n_users = int(all_df["user_id"].max()) + 1
    n_items = int(all_df["item_id"].max()) + 1

    # 用户已交互物品集合（train+dev+test）
    clicked = all_df.groupby("user_id")["item_id"].agg(set).to_dict()

    # ---- 第 4 项：时间切分（全局时序） ----
    print("\n[时间切分核查（全局）]")
    tr = (int(train["time"].min()), int(train["time"].max()))
    de = (int(dev["time"].min()), int(dev["time"].max()))
    te = (int(test["time"].min()), int(test["time"].max()))
    print(f"  train: [{tr[0]}, {tr[1]}]")
    print(f"  dev  : [{de[0]}, {de[1]}]")
    print(f"  test : [{te[0]}, {te[1]}]")
    print(f"  train.max < dev.min : {tr[1] < de[0]}")
    print(f"  dev.max   < test.min: {de[1] < te[0]}")
    chronological = tr[1] < de[0] and de[1] < te[0]
    print(f"  => 全局时序不重叠：{'是' if chronological else '否'}")

    # ---- 第 4 项：按用户切分顺序 ----
    print("\n[按用户切分顺序核查]")
    train_max = train.groupby("user_id")["time"].max()
    dev_min = dev.groupby("user_id")["time"].min()
    dev_max = dev.groupby("user_id")["time"].max()
    test_min = test.groupby("user_id")["time"].min()
    common = set(train_max.index) & set(dev_min.index) & set(test_min.index)
    per_user_viol = sum(
        1 for u in common
        if train_max[u] >= dev_min[u] or dev_max[u] >= test_min[u]
    )
    print(f"  同时出现在 train+dev+test 的用户数 = {len(common)}")
    print(f"  违反 train<dev<test 时序的用户数 = {per_user_viol}（全局时序切分应为 0；留一法看时间并列）")

    # ---- 第 4 项：历史构造与数据泄漏核查（复刻 SeqReader._append_his_info） ----
    print("\n[历史构造与数据泄漏核查]")
    sort_df = all_df.sort_values(by=["time", "user_id"], kind="mergesort").reset_index(drop=True)
    his = {}
    pos = []
    for uid, iid, t in zip(sort_df["user_id"], sort_df["item_id"], sort_df["time"]):
        if uid not in his:
            his[uid] = []
        pos.append(len(his[uid]))          # 当前交互在历史中的位置 = 之前的交互数
        his[uid].append((iid, t))
    sort_df["position"] = pos

    future_time = 0        # 历史含「时间晚于当前」的评测样本数
    same_ts = 0            # 历史含「与当前同时间戳」的评测样本数
    bad_self = 0           # 历史含「当前目标物品自身」的评测样本数
    dev_hist_has_test = 0  # dev 样本历史含 test 项
    test_hist_has_dev = 0  # test 样本历史含 dev 项
    n_eval = 0
    for uid, grp in sort_df.groupby("user_id"):
        times = grp["time"].tolist()
        items = grp["item_id"].tolist()
        splits = grp["split"].tolist()
        for p in range(len(grp)):
            if splits[p] not in ("dev", "test"):
                continue
            n_eval += 1
            hist_times = times[:p]
            hist_items = items[:p]
            hist_splits = splits[:p]
            cur_t = times[p]
            # 历史是否含未来时间（时间晚于当前）—— 直接验证无未来信息
            if any(ht > cur_t for ht in hist_times):
                future_time += 1
            # 历史是否含与当前同时间戳（并列，顺序由稳定排序决定）
            if any(ht == cur_t for ht in hist_times):
                same_ts += 1
            # 历史是否含当前目标物品自身
            if items[p] in hist_items:
                bad_self += 1
            # 历史所属切分：dev 样本历史是否含 test 项（会导致选模受 test 影响）
            if splits[p] == "dev" and "test" in hist_splits:
                dev_hist_has_test += 1
            if splits[p] == "test" and "dev" in hist_splits:
                test_hist_has_dev += 1
    print(f"  dev/test 评测样本数 = {n_eval}")
    print(f"  历史含「时间晚于当前」的样本数 = {future_time}（应为 0，直接验证无未来信息泄漏）")
    print(f"  历史含「与当前同时间戳」的样本数 = {same_ts}（并列项，非泄漏但需注意）")
    print(f"  历史含「当前目标物品自身」的样本数 = {bad_self}（应为 0）")
    print(f"  dev 样本历史含 test 项的样本数 = {dev_hist_has_test}（应为 0，否则选模受 test 影响）")
    print(f"  test 样本历史含 dev 项的样本数 = {test_hist_has_dev}（dev 早于 test，允许 >0）")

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

    return dict(
        chronological=chronological,
        per_user_viol=per_user_viol,
        future_time=future_time,
        same_ts=same_ts,
        bad_self=bad_self,
        dev_hist_has_test=dev_hist_has_test,
    )


if __name__ == "__main__":
    results = {}
    for ds in DATASETS:
        results[ds] = audit(ds)
    print("\n" + "=" * 72)
    print("汇总")
    print("=" * 72)
    for ds, r in results.items():
        print(f"  {ds}: 全局时序不重叠={r['chronological']}, 按用户时序违规={r['per_user_viol']}, "
              f"未来时间泄漏={r['future_time']}, 同时间戳={r['same_ts']}, "
              f"历史含自身={r['bad_self']}, dev历史含test={r['dev_hist_has_test']}")
