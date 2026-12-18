"""探索与多臂老虎机（纯 Python + NumPy）：5 只伯努利手臂上的 ε-greedy、UCB 和 Thompson sampling，伪 regret，UCB1 的上界和 Lai–Robbins 下界的常数。手臂、随机数的取法和 exploration-bandits 页的图一样，随机数是 mulberry32.py。"""

import math

import numpy as np

from mulberry32 import mulberry32
from td_q_learning import normal

MEANS = (0.1, 0.3, 0.5, 0.7, 0.9)  # 拉一次以概率 μ 得 1、否则得 0；最好的是最后一只


def argmax(xs):
    """最大的下标，并列取编号小的。"""
    b = 0
    for i in range(1, len(xs)):
        if xs[i] > xs[b]:
            b = i
    return b


def gamma_sample(rng, a):
    """Gamma(a, 1)，a ≥ 1（Marsaglia–Tsang：正态的立方变换加一次接受–拒绝）。"""
    d = a - 1 / 3
    c = 1 / math.sqrt(9 * d)
    while True:
        x = normal(rng)
        v = 1 + c * x
        if v <= 0:
            continue
        v = v * v * v
        u = rng()
        if u < 1 - 0.0331 * x**4:
            return d * v
        if math.log(u) < 0.5 * x * x + d * (1 - v + math.log(v)):
            return d * v


def beta_sample(rng, a, b):
    """Beta(a, b) = X / (X + Y)，X ~ Gamma(a)、Y ~ Gamma(b)。"""
    x = gamma_sample(rng, a)
    y = gamma_sample(rng, b)
    return x / (x + y)


# @region:main
def epsilon_greedy(N, S, eps, rng):
    # @step:1 ε-greedy：以概率 ε 均匀地乱拉一只，否则拉样本均值最大的；没拉过的手臂估计算 0
    if rng() < eps:
        return math.floor(rng() * len(N))  # @hl:eps
    return argmax([s / n if n else 0.0 for n, s in zip(N, S)])


def ucb1(N, S, t, c=1.0):
    # @step:2 UCB：先把每只手臂拉一次；之后拉 μ̂_a + c √(2 ln t / N_a) 最大的，t 是已经拉过的总次数
    # 💡 c = 1 就是 Auer 等的 UCB1；拉得少的手臂探索项大，所以没有哪只会被永远放弃
    if t < len(N):
        return t
    return argmax([s / n + c * math.sqrt(2 * math.log(t) / n) for n, s in zip(N, S)])  # @hl:ucb


def thompson_bernoulli(N, S, rng):
    # @step:3 Thompson sampling：先验 Beta(1, 1)，每只手臂从后验 Beta(1 + 成功, 1 + 失败) 抽一个数，拉最大的
    # 💡 面试里抽样可以直接用 random.betavariate；这里用同一个文件里的 beta_sample，好和图用同一串随机数
    return argmax([beta_sample(rng, 1 + s, 1 + n - s) for n, s in zip(N, S)])  # @hl:ts


def run_bandit(strategy, param, seed, means=MEANS, T=5000):
    # @step:4 一次运行：先选手臂，再用下一个随机数决定得 1 还是 0；返回每一步拉的手臂和各手臂的次数
    rng = mulberry32(seed)
    N, S, arms = [0] * len(means), [0] * len(means), []
    for t in range(T):
        if strategy == "eps":
            a = epsilon_greedy(N, S, param, rng)
        elif strategy == "ucb":
            a = ucb1(N, S, t, param)
        else:
            a = thompson_bernoulli(N, S, rng)
        x = 1 if rng() < means[a] else 0
        N[a] += 1
        S[a] += x
        arms.append(a)
    return arms, N


def regret(arms, means=MEANS):
    # @step:5 伪 regret：每一步加 μ* − μ_a，返回第 0 到 T 步的累计值
    # ⚠️ 用的是手臂的真值 μ_a，不是这一步实际拿到的 0 或 1；多次运行取平均才是期望 regret 的估计
    gaps = max(means) - np.asarray(means)
    return np.concatenate([[0.0], np.cumsum(gaps[arms])])


def auer_bound(T, means=MEANS):
    # @step:6 Auer 等 2002 定理 1：reward 在 [0, 1] 里时，UCB1 前 T 步的期望 regret 不超过 8 Σ ln T / Δ_a + (1 + π²/3) Σ Δ_a
    gaps = max(means) - np.array([m for m in means if m < max(means)])
    return 8 * np.sum(np.log(T) / gaps) + (1 + np.pi**2 / 3) * np.sum(gaps)


def lai_robbins(means=MEANS):
    # @step:7 Lai–Robbins：对在每个问题上都不太差的策略，次优手臂 a 渐近地至少要拉 ln T / KL(μ_a ‖ μ*) 次；regret 里 ln T 前面的常数至少是 Σ Δ_a / KL
    best = max(means)
    mu = np.array([m for m in means if m < best])
    kl = mu * np.log(mu / best) + (1 - mu) * np.log((1 - mu) / (1 - best))
    return np.sum((best - mu) / kl)
# @endregion


def average_regret(strategy, param, runs, T=5000):
    """第 r 次运行（r 从 0 数）用种子 r + 1，返回 runs 次运行平均的累计 regret（长 T + 1）。"""
    return np.mean([regret(run_bandit(strategy, param, r + 1, T=T)[0]) for r in range(runs)], axis=0)
