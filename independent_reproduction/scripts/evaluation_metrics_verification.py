# -*- coding: utf-8 -*-
"""任务三·评测指标独立实现与框架比对（HR@K / NDCG@K）。

框架公式出处：src/helpers/BaseRunner.py 的 BaseRunner.evaluate_method()。
该方法是纯 NumPy 函数（函数体不依赖 torch，仅依赖 np），下面原样誊录为
`framework_evaluate_method`，与本文档「独立实现」`independent_hr_ndcg` 在
大量人工样例（含并列、全等、目标位于不同名次等边界情况）上逐项比对。

运行：python independent_reproduction/scripts/evaluation_metrics_verification.py
"""
import numpy as np

# ============================================================
# 1. 框架原实现（BaseRunner.py:52-78 原样誊录，函数体仅用 NumPy）
# ============================================================
def framework_evaluate_method(predictions: np.ndarray, topk: list, metrics: list) -> dict:
    evaluations = dict()
    # 目标物品分数位于第 0 列；rank 为「分数 >= 目标分数」的候选个数（1 起始）。
    # 该写法对并列分数采用保守口径：并列时目标被计入全部并列项，取最差名次。
    gt_rank = (predictions >= predictions[:, 0].reshape(-1, 1)).sum(axis=-1)
    for k in topk:
        hit = (gt_rank <= k)
        for metric in metrics:
            key = '{}@{}'.format(metric, k)
            if metric == 'HR':
                evaluations[key] = hit.mean()
            elif metric == 'NDCG':
                # 单正样本下 IDCG=1，故 NDCG@k = DCG@k = 1/log2(rank+1)（命中时）
                evaluations[key] = (hit / np.log2(gt_rank + 1)).mean()
            else:
                raise ValueError('Undefined evaluation metric: {}.'.format(metric))
    return evaluations


# ============================================================
# 2. 独立实现（从数学定义出发，逐行循环，显式写出 tie 口径）
# ============================================================
def independent_hr_ndcg(predictions: np.ndarray, topk: list) -> dict:
    """从 HR/NDCG 定义独立实现。

    约定（与框架一致）：目标物品列在 predictions[:, 0]；名次取「保守口径」，
    即 rank = 分数严格大于目标的个数 + 分数等于目标的个数（含目标自身）。
    于是 rank=1 当且仅当目标分数严格高于所有其它候选。
    - HR@k  = (1/N) Σ_i 1[rank_i <= k]
    - NDCG@k = (1/N) Σ_i (1[rank_i<=k] / log2(rank_i + 1))
      （单一相关物品，IDCG=1/log2(2)=1，故 NDCG=DCG）
    其中 N 为**评测样本数**（dev/test 的每一行是一个样本；同一用户可对应多个样本）。
    """
    N = predictions.shape[0]
    out = {}
    # 逐评测样本计算名次
    ranks = np.empty(N, dtype=np.int64)
    for u in range(N):
        gt = predictions[u, 0]
        strictly_greater = int((predictions[u] > gt).sum())
        equal_to_gt = int((predictions[u] == gt).sum())
        ranks[u] = strictly_greater + equal_to_gt  # 即 (>= gt) 的个数，1 起始
    for k in topk:
        hit = (ranks <= k).astype(float)
        out[f'HR@{k}'] = float(hit.mean())
        out[f'NDCG@{k}'] = float((hit / np.log2(ranks + 1)).mean())
    return out


# ============================================================
# 3. 另一套独立实现（基于排序 lexsort，用于交叉验证名次口径）
# ============================================================
def sort_rank(predictions: np.ndarray) -> np.ndarray:
    """用排序独立求「最差并列名次」（不直接使用 >= 计数公式）。

    做法：按 (分数降序, 原始列号降序) 排序，使目标（原始列 0）在同分项中排到
    最后一位，于是目标在排序结果中的位置（1 起始）即为最差名次。
    """
    N, C = predictions.shape
    ranks = np.empty(N, dtype=np.int64)
    for u in range(N):
        row = predictions[u]
        # np.lexsort 的最后一级键是主键：-row 使分数降序；次键 -arange 使同分时
        # 列号大的在前 → 目标列 0 在同分项中位于最后。
        order = np.lexsort((-np.arange(C), -row))
        ranks[u] = int(np.where(order == 0)[0][0]) + 1
    return ranks


# ============================================================
# 4. 测试样例
# ============================================================
def build_cases():
    cases = []
    # (a) 目标唯一最高分 -> rank=1
    cases.append(('unique_top', np.array([
        [0.9, 0.1, 0.2, 0.3],
        [0.5, 0.1, 0.4, 0.3],
    ])))
    # (b) 目标最低分 -> rank=C
    cases.append(('gt_lowest', np.array([
        [0.0, 0.1, 0.2, 0.3],
    ])))
    # (c) 全等分数 -> 保守口径下 rank=C（所有候选 >= 目标）
    cases.append(('all_ties', np.array([
        [0.5, 0.5, 0.5, 0.5],
    ])))
    # (d) 目标与若干候选并列最高 -> rank = 并列个数
    cases.append(('top_ties', np.array([
        [0.8, 0.8, 0.1, 0.2],  # 目标与候选1并列最高 -> rank=2
        [0.7, 0.7, 0.7, 0.1],  # 目标与候选1、2并列 -> rank=3
    ])))
    # (e) 目标位于中间名次
    cases.append(('middle', np.array([
        [0.5, 0.9, 0.4, 0.1],  # rank=2
        [0.5, 0.9, 0.8, 0.1],  # rank=3
        [0.5, 0.9, 0.8, 0.7],  # rank=4
    ])))
    # (f) 随机样例（含并列扰动），大规模
    rng = np.random.RandomState(0)
    n = 5000
    scores = rng.rand(n, 100)              # 100 候选
    scores[:, 0] = rng.rand(n)             # 目标分数独立采样
    # 人为制造并列：随机量化
    scores = np.round(scores * 5) / 5
    cases.append(('random_5000x100', scores))
    return cases


def compare(cases, topk=(5, 20)):
    all_pass = True
    for name, pred in cases:
        ref = framework_evaluate_method(pred, list(topk), ['HR', 'NDCG'])
        ind = independent_hr_ndcg(pred, list(topk))
        for k in topk:
            for m in ['HR', 'NDCG']:
                key = f'{m}@{k}'
                a, b = float(ref[key]), ind[key]
                ok = np.isclose(a, b, atol=1e-12)
                all_pass &= ok
                if not ok:
                    print(f'  MISMATCH [{name}] {key}: framework={a:.10f} independent={b:.10f}')
    # 第三套实现（排序 lexsort）与独立实现的名次一致性
    for name, pred in cases:
        r_sort = sort_rank(pred)
        r_indep = np.array([
            int((pred[u] > pred[u, 0]).sum() + (pred[u] == pred[u, 0]).sum())
            for u in range(pred.shape[0])
        ])
        if not np.array_equal(r_sort, r_indep):
            all_pass = False
            print(f'  RANK MISMATCH [{name}]')
    return all_pass


if __name__ == '__main__':
    cases = build_cases()
    print('=' * 72)
    print('人工样例（含边界）明细：')
    print('=' * 72)
    for name, pred in cases:
        if name == 'random_5000x100':
            continue
        print(f'\n[{name}] shape={pred.shape}')
        print(pred)
        for k in [5, 20]:
            ref = framework_evaluate_method(pred, [k], ['HR', 'NDCG'])
            ind = independent_hr_ndcg(pred, [k])
            print(f'  @{k}: framework HR={ref[f"HR@{k}"]:.6f} NDCG={ref[f"NDCG@{k}"]:.6f}  |  '
                  f'independent HR={ind[f"HR@{k}"]:.6f} NDCG={ind[f"NDCG@{k}"]:.6f}')
    print('\n' + '=' * 72)
    ok = compare(cases)
    print('大规模随机 + 边界样例比对结果：', 'ALL MATCH' if ok else 'FAILED')
    print('=' * 72)

    # 名次口径说明演示：全等样例（用 K=3 凸显并列口径的影响）
    pred = cases[2][1]  # 4 个候选全部等于 0.5
    print('\n名次口径演示（4 个候选全等，目标分数=0.5）：')
    print('  保守口径 rank = (>= 目标) 的个数 =', int((pred[0] >= pred[0, 0]).sum()),
          '（并列时目标取最差名次，故 rank=4 而非 1）')
    print('  K=5 时 4<=5 仍命中 -> HR@5 =',
          framework_evaluate_method(pred, [5], ['HR'])['HR@5'])
    print('  K=3 时 4>3 判为未命中 -> HR@3 =',
          framework_evaluate_method(pred, [3], ['HR'])['HR@3'],
          '（若采用最好名次口径 rank=1，则 HR@3=1，二者差异体现并列口径的关键性）')
