"""synthetic-data 页的手撕：模型崩溃的两个最小例子（纯 Python，随机数用 rl-basics 的 mulberry32，和图逐位相同）。

一维高斯：每代用这一代的数据估计均值和方差（最大似然，除以样本数），再从估出来的高斯里采 n 个。
替换时下一代只有这 n 个，累积时把它们加到之前所有的数据上（第 0 代的真实数据一直在）。
类别分布：每代的模型就是这一代数据里各类的频率，按它采样；下一代的数据有三种做法，
只用新采的（替换）、新采的加上第 0 代前 n // 10 个真实样本（保留）、新采的加到之前所有的数据上（累积）。
collapse_categorical 和 figure_readouts 是 src/lib/collapse.ts 的 mcxRun、mcxReadouts 的孪生：
第 0 代按权重的前缀和采，之后按频数的整数前缀和采，只用加减乘除和取整，同一个种子给出同样的频数。
"""

import bisect
import functools
import itertools
import math

from mulberry32 import mulberry32

GAUSSIAN_MODES = ("replace", "accumulate")
MODES = ("replace", "keep", "accumulate")


# @region:main
def std_normal(rnd):
    """Box–Muller：两个 [0, 1) 里的均匀数换一个标准正态数（只用余弦那一个）"""
    u1 = 1.0 - rnd()  # (0, 1]，取对数不会遇到 log 0
    u2 = rnd()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def collapse_gaussian(n, generations, mode, seed):
    """返回第 0 代到第 generations 代拟合出的 (均值, 方差)"""
    if mode not in GAUSSIAN_MODES:
        raise ValueError(f"mode {mode!r} is not one of {GAUSSIAN_MODES}")
    # @step:1 第 0 代是真实数据，n 个标准正态的样本
    rnd = mulberry32(seed)
    data = [std_normal(rnd) for _ in range(n)]
    fits = []
    for _ in range(generations + 1):
        # @step:2 拟合这一代的数据，方差用最大似然（除以样本数，不是减 1）
        mu = sum(data) / len(data)
        var = sum((x - mu) ** 2 for x in data) / len(data)
        fits.append((mu, var))
        # @step:3 从拟合出的高斯里采 n 个，替换时只留它们，累积时加到旧数据上
        # 💡 替换时每代的方差期望乘 (n − 1)/n，代数一多就缩向 0
        sd = math.sqrt(var)
        new = [mu + sd * std_normal(rnd) for _ in range(n)]
        data = new if mode == "replace" else data + new
    return fits


def histogram(samples, k):
    counts = [0] * k
    for s in samples:
        counts[s] += 1
    return counts


def draw_classes(weights, m, rnd):
    """按权重采 m 个类：u 乘上权重之和，落在前缀和的哪一段就是哪一类，权重是 0 的类采不到"""
    cum = list(itertools.accumulate(weights))
    return [bisect.bisect_right(cum, rnd() * cum[-1]) for _ in range(m)]


def draw_from_counts(counts, m, rnd):
    """按频数采：整数 r = ⌊u·总数⌋，和图里的 TypeScript 逐位相同"""
    cum = list(itertools.accumulate(counts))
    return [bisect.bisect_right(cum, math.floor(rnd() * cum[-1])) for _ in range(m)]


def collapse_categorical(weights, n, generations, mode, seed):
    """返回第 0 代到第 generations 代的数据里各类的频数"""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    k = len(weights)
    # @step:4 第 0 代按真实分布采 n 个，保留的做法留下前 n // 10 个
    rnd = mulberry32(seed)
    real = draw_classes(weights, n, rnd)
    counts = histogram(real, k)
    kept = histogram(real[: n // 10], k)
    history = [counts]
    for _ in range(generations):
        # @step:5 这一代的模型是数据里各类的频率，按它采下一代
        m = n - n // 10 if mode == "keep" else n
        new = histogram(draw_from_counts(counts, m, rnd), k)
        # @step:6 三种做法的区别只在下一代的数据里有什么
        if mode == "replace":
            counts = new  # @hl:replace
        elif mode == "keep":
            counts = [a + b for a, b in zip(new, kept)]  # @hl:keep
        else:
            counts = [a + b for a, b in zip(counts, new)]  # @hl:acc
        # ⚠️ 频数一旦是 0 就再也采不到；保留的真实样本、累积的旧数据让类的频数不归 0
        history.append(counts)
    return history


def alive(counts):
    return sum(1 for c in counts if c > 0)  # @hl:alive


def tail_mass(counts, tail=20):
    return sum(counts[-tail:]) / sum(counts)  # @hl:tail
# @endregion


K = 50
SEED = 5
GENERATIONS = 30


def zipf_weights(k=K):
    """第 j 类的权重 1/j，j 从 1 到 k（不归一化；draw_classes 只看比例）"""
    return [1.0 / j for j in range(1, k + 1)]


def true_probs(k=K):
    w = zipf_weights(k)
    total = sum(w)
    return [x / total for x in w]


def kept_counts(n, k=K, seed=SEED):
    """保留的做法每代都带上的真实样本：第 0 代的前 n // 10 个的频数（和 mcxKept 一样）"""
    return histogram(draw_classes(zipf_weights(k), n, mulberry32(seed))[: n // 10], k)


@functools.lru_cache(maxsize=None)
def figure_run(n, mode):
    """图里的设定：50 类、30 代、种子 5（结果缓存，调用方不要改返回的列表）"""
    return collapse_categorical(zipf_weights(), n, GENERATIONS, mode, SEED)


def figure_readouts(n, mode, t):
    """和 mcxReadouts 一样的四个读数：还活着的类、尾部 20 类里还活着的、尾部 20 类的频率之和、第 1 类的频率"""
    counts = figure_run(n, mode)[t]
    return {
        "alive": str(alive(counts)),
        "tailAlive": str(alive(counts[-20:])),
        "tail": f"{tail_mass(counts):.3f}",
        "head": f"{counts[0] / sum(counts):.3f}",
    }
