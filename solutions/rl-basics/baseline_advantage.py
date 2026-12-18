"""baseline 和方差缩减（NumPy）：一道题、4 个一步生成完的候选回答，softmax 策略。只采一条回答、减去常数 baseline 时估计的期望和方差，方差最小的常数 baseline，留一和减组均值的优势，以及 G 条回答时按每个回答被采到的次数枚举的精确期望和方差。策略和 reward 都和 baseline-advantage 页的图一样；方差都指协方差矩阵的迹（各分量的方差之和）。"""

from math import factorial

import numpy as np

PI = np.array([0.4, 0.3, 0.2, 0.1])  # 4 个回答的概率
R = np.array([0.0, 0.0, 1.0, 1.0])  # 后两个回答对（reward 1），前两个错（reward 0）


def counts(G, K):
    """把 G 分给 K 个回答的所有次数组合，按字典序（第一个回答的次数从大到小）。"""
    if K == 1:
        return [(G,)]
    return [(c,) + rest for c in range(G, -1, -1) for rest in counts(G - c, K - 1)]


# @region:main
def score(pi, a):
    # @step:1 softmax 策略的 score：log π(a) 对 logits 的梯度是 one-hot 减概率
    return np.eye(len(pi))[a] - pi


def moments(pi, R, b):
    # @step:2 只采一条回答、减去常数 b：估计是 (R(a) − b)∇log π(a)，按 π 精确地求期望和方差
    est = [(R[a] - b) * score(pi, a) for a in range(len(pi))]
    mean = sum(p * e for p, e in zip(pi, est))
    var = sum(p * (e - mean) @ (e - mean) for p, e in zip(pi, est))  # @hl:var
    # 💡 期望和 b 无关：Σ π(a)∇log π(a) = ∇Σ π(a) = 0，b 只改变方差
    return mean, var


def optimal_baseline(pi, R):
    # @step:3 方差最小的常数 baseline：按 ‖∇log π‖² 加权的平均 reward，一般不等于 E[R]
    n2 = np.array([score(pi, a) @ score(pi, a) for a in range(len(pi))])
    return (pi * n2) @ R / (pi @ n2)  # @hl:bstar


def loo_advantages(r):
    # @step:4 留一：减去其余 G − 1 条的平均，baseline 和这条回答无关，估计对 ∇J 无偏
    G = len(r)
    return r - (r.sum() - r) / (G - 1)  # @hl:loo


def mean_advantages(r):
    # @step:5 减组均值：均值里有这条回答自己，baseline 依赖这条回答
    # ⚠️ 每条的优势正好是留一的 (G − 1)/G 倍，所以期望是 ∇J 的 (G − 1)/G 倍
    return r - r.mean()  # @hl:mean


def group_moments(pi, R, G, advantages):
    # @step:6 G 条回答独立同分布：按每个回答被采到的次数枚举，概率是多项分布，优势由 advantages 从 G 个 reward 算出
    items = []
    for c in counts(G, len(pi)):
        ys = [a for a, n in enumerate(c) for _ in range(n)]
        A = advantages(R[ys])
        est = sum(A[i] * score(pi, a) for i, a in enumerate(ys)) / G
        w = factorial(G) * np.prod([p**n / factorial(n) for p, n in zip(pi, c)])
        items.append((w, est))
    mean = sum(w * e for w, e in items)
    return mean, sum(w * (e - mean) @ (e - mean) for w, e in items)
# @endregion


def gradient(pi=PI, R=R):
    """精确的梯度 ∇J = Σ π(a) R(a) ∇log π(a)，对 softmax 就是 π ⊙ (R − E[R])。"""
    return sum(p * r * score(pi, a) for a, (p, r) in enumerate(zip(pi, R)))


def std_advantages(r):
    """GRPO 的优势：减组均值，再除以组内 reward 的无偏 std；std 几乎是 0（不到 1e−12）时整组的优势都是 0。"""
    s = r.std(ddof=1)
    return (r - r.mean()) / s if s > 1e-12 else np.zeros_like(r)
