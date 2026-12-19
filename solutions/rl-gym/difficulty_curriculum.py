"""difficulty-curriculum 的手撕：零优势组的概率、过采样倍数、平衡过滤，和按 Beta 后验选题。

NumPy。一道题的通过率是 p，同一道题的 G 个回答相互独立、答对的概率都是 p。
题库和公式和 src/lib/difficulty-curriculum.ts 一样，本页「图示」一节的读数由它们算出：
三个题库各 110 道题，按通过率 p = 0、0.1、…、1 分 11 档。
"""

import math

import numpy as np

P_LEVELS = np.arange(11) / 10
POOLS = {
    "hard": [33, 17, 13, 11, 9, 8, 7, 5, 4, 2, 1],
    "uniform": [10] * 11,
    "easy": [1, 1, 2, 2, 3, 5, 7, 10, 15, 24, 40],
}
BATCH = 16  # 一个 batch 要凑满的有效组数
LO, HI = 0.2, 0.8  # 平衡过滤的窗口（2504.03380 v2 §3.4 的例子）


def check_group_size(G):
    if not isinstance(G, (int, np.integer)) or isinstance(G, bool) or G < 1:
        raise ValueError("G must be an integer >= 1")


# @region:main
def zero_adv_prob(p, G):
    # @step:1 一组 G 个回答全对或全错的概率：这时组内 reward 都一样，优势全是 0
    check_group_size(G)
    p = np.asarray(p, dtype=float)
    return p**G + (1 - p) ** G  # @hl:zero


def expected_group_var(p, G):
    # 组内 reward 除以 G 的样本方差的期望，p = 1/2 时最大
    check_group_size(G)
    p = np.asarray(p, dtype=float)
    return p * (1 - p) * (G - 1) / G  # @hl:signal


def oversample_factor(z):
    # @step:2 零优势组的比例是 z：一组有效的概率是 1 − z，
    # 平均每得到一个有效组要采 1/(1 − z) 组
    if not 0 <= z < 1:
        raise ValueError("every group has zero advantage")
    return 1 / (1 - z)  # @hl:over


def groups_to_send(B, z):
    # 凑满 B 个有效组平均要采 B/(1 − z) 组；一轮一次发出去的组数向上取整到整组
    # ⚠️ 只是期望够：每轮实际有效的组数上下波动，不够时还要再补
    return math.ceil(B * oversample_factor(z) - 1e-9)  # @hl:over


def balanced_filter(rewards, lo=LO, hi=HI):
    # @step:3 平衡过滤：一组的通过率（组内 reward 的平均）在 [lo, hi] 里才留下
    # ⚠️ 两端都算在窗口里：G = 10 时答对 2 个和 8 个的组都留下
    rate = float(np.mean(rewards))
    return lo - 1e-12 <= rate <= hi + 1e-12


def band_keep_prob(p, G, lo=LO, hi=HI):
    # 通过率是 p 的题，一组 G 个回答答对 c 个的概率是二项分布；把落在窗口里的 c 加起来
    check_group_size(G)
    c = np.arange(G + 1)
    p = np.asarray(p, dtype=float)[..., None]
    pmf = np.array([math.comb(G, k) for k in c]) * p**c * (1 - p) ** (G - c)
    inside = (c / G >= lo - 1e-12) & (c / G <= hi + 1e-12)
    return (pmf * inside).sum(axis=-1)  # @hl:filter


def beta_moment(a, b, G):
    # Beta(a, b) 下 p^G 的期望：∏_{j<G} (a + j)/(a + b + j)
    j = np.arange(G)
    a = np.asarray(a, dtype=float)[..., None]
    b = np.asarray(b, dtype=float)[..., None]
    return np.prod((a + j) / (a + b + j), axis=-1)


class BetaPassRate:
    # @step:4 每道题一个通过率的 Beta 后验，初值 Beta(1, 1) 是 0 到 1 上的均匀分布
    def __init__(self, n_tasks, a0=1.0, b0=1.0):
        self.a = np.full(n_tasks, float(a0))
        self.b = np.full(n_tasks, float(b0))

    def update(self, task, successes, G):
        # 采了 G 个回答、对了 c 个：α 加 c，β 加 G − c
        if not 0 <= successes <= G:
            raise ValueError("successes must be between 0 and G")
        self.a[task] += successes
        self.b[task] += G - successes

    def mixed_prob(self, G):
        # @step:5 后验下，下一组 G 个回答有对有错的概率：1 − E[p^G] − E[(1 − p)^G]
        check_group_size(G)
        return 1 - beta_moment(self.a, self.b, G) - beta_moment(self.b, self.a, G)

    def select(self, k, G):
        # 选这个概率最高的 k 道题，一样高时取编号小的
        # 💡 没见过的题均值也是 1/2，但后验很宽，全对、全错都有可能
        # 所以排在见过一半对一半错的题后面
        score = self.mixed_prob(G)
        return [int(i) for i in np.lexsort((np.arange(len(score)), -score))[:k]]
# @endregion


def pool_stats(name, G, B=BATCH):
    # 一个题库的读数：零优势组的比例、过采样倍数、凑满 B 个有效组平均要采的组数、
    # 一轮发的组数、方差的期望、平衡过滤留下的比例和它的过采样倍数
    w = np.asarray(POOLS[name], dtype=float)
    w = w / w.sum()
    zero = float(w @ zero_adv_prob(P_LEVELS, G))
    band = float(w @ band_keep_prob(P_LEVELS, G))
    return {
        "zero": zero,
        "factor": oversample_factor(zero),
        "fill": B * oversample_factor(zero),
        "send": groups_to_send(B, zero),
        "var": float(w @ expected_group_var(P_LEVELS, G)),
        "band": band,
        "band_factor": oversample_factor(1 - band),
    }
