"""过度优化（NumPy）：best-of-n 的 KL 的闭式解、蒙特卡洛和离散分布上的精确值，以及 Gao 等的两种金标准分数形式和它们的峰值。"""

import numpy as np


# @region:main
def bon_kl(n):
    # @step:1 best-of-n 相对原 policy 的 KL 有闭式解：log n − (n − 1)/n，只和 n 有关
    n = np.asarray(n, dtype=float)
    return np.log(n) - (n - 1) / n  # @hl:kl


def bon_kl_mc(n, samples, rng):
    # @step:2 蒙特卡洛核对：分数连续时，被选中的回答在原分布里的分位数 u 是 n 个均匀数的最大值，密度比 π_bon / π_init = n·u^(n−1)，KL 是它的对数在 π_bon 下的期望
    u = rng.random((samples, n)).max(axis=1)
    return np.log(n) + (n - 1) * np.log(u).mean()


def bon_kl_exact(p, n):
    # @step:3 离散分布上精确算：p 按 RM 分数从低到高排好，F 是累积概率，选中第 i 个回答的概率是 F_i^n − F_(i−1)^n
    p = np.asarray(p, dtype=float)
    f = np.cumsum(p)
    q = f**n - np.concatenate([[0.0], f[:-1]]) ** n
    # ⚠️ 跳过 q = 0 的回答：0·log 0 按 0 算，直接代进去是 nan
    keep = q > 0
    # 💡 分数有并列或回答很少时，这个值比闭式解小：闭式解只是上界（2401.01879）
    return float(np.sum(q[keep] * np.log(q[keep] / p[keep])))


def gold_bon(d, alpha, beta):
    # @step:4 Gao 等的金标准分数形式，d = √KL：BoN 是 d(α − βd)，RL 是 d(α − β log d)
    d = np.asarray(d, dtype=float)
    return d * (alpha - beta * d)  # @hl:gold


def gold_rl(d, alpha, beta):
    d = np.asarray(d, dtype=float)
    # ⚠️ d = 0 时 log d 是 −inf，乘上 0 得 nan；这一点按定义取 0
    safe = np.where(d > 0, d, 1.0)
    return np.where(d > 0, d * (alpha - beta * np.log(safe)), 0.0)  # @hl:gold


def peak_bon(alpha, beta):
    # @step:5 令导数为 0 求峰值：BoN 在 d = α/(2β)，值 α²/(4β)；RL 在 d = e^(α/β − 1)，值 β·d
    d = alpha / (2 * beta)  # @hl:peak
    return d, alpha**2 / (4 * beta)


def peak_rl(alpha, beta):
    d = np.exp(alpha / beta - 1)  # @hl:peak
    return d, beta * d
# @endregion
