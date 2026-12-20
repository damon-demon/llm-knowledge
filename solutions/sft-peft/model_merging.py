"""模型合并（model-merging 的手撕）：任务向量、任务算术、TIES 的三步、DARE、均匀和贪心的 model soup（NumPy）。

图的 TypeScript 孪生是 src/lib/model-merging.ts，figure 和它的 mgFigure 逐个对上；DARE 的掩码来自
solutions/rl-basics/mulberry32.py（和 src/lib/mulberry32.ts 逐位相同）。
"""
import math

import numpy as np

from mulberry32 import mulberry32

DELTAS = np.array([
    [0.5, 0.6, 0.06, 0.03, 0.3, -0.03, -0.4, 0.03],
    [0.4, -0.5, -0.03, 0.7, 0.25, 0.06, 0.1, -0.06],
    [0.3, 0.2, 0.03, 0.02, -0.7, -0.06, -0.36, 0.06],
])
LAMBDA_TA = 1 / 3  # 任务算术和 DARE 之后相加时乘的 λ：三个模型权重的平均
LAMBDA_TIES = 1.0  # TIES 不用验证集时的默认
K = 0.5  # 图里每个向量留 4 / 8 个（论文不用验证集时取 20%）
P = 0.5
SEED = 8


def _check_k(k, n):
    if not 0 < k <= 1:
        raise ValueError(f'k = {k} must be in (0, 1]')
    m = math.floor(k * n + 0.5)
    if m < 1:
        raise ValueError(f'k = {k} keeps no value of {n}')
    return m


def _check_p(p):
    if not 0 <= p < 1:
        raise ValueError(f'p = {p} must be in [0, 1)')


def _stack(deltas):
    d = np.asarray(deltas, dtype=float)
    if d.ndim != 2 or d.shape[0] == 0:
        raise ValueError('expected a non-empty list of task vectors of the same length')
    return d


# @region:main
def task_vector(theta_ft, theta_0):
    # @step:1 任务向量是微调后的权重减去底座的权重
    return np.asarray(theta_ft) - np.asarray(theta_0)  # @hl:tv


def task_arithmetic(theta_0, deltas, lam):
    # @step:2 任务算术是底座加上 λ 乘各任务向量之和
    # 💡 λ = 1/n 时就是 n 个模型权重的平均
    return np.asarray(theta_0) + lam * _stack(deltas).sum(axis=0)  # @hl:ta


def trim(delta, k):
    # @step:3 TIES 的修剪，每个向量只留绝对值最大的比例 k，其余置 0
    delta = np.asarray(delta, dtype=float)
    m = _check_k(k, delta.size)
    # ⚠️ 每个任务向量各自排，不是把几个向量放在一起排
    order = np.argsort(-np.abs(delta), kind='stable')
    out = np.zeros_like(delta)
    out[order[:m]] = delta[order[:m]]  # @hl:trim
    return out


def elect_sign(trimmed):
    # @step:4 TIES 选符号，每一维按修剪后的值之和定符号
    # ⚠️ 看总量，不是数正负各几个
    return np.sign(_stack(trimmed).sum(axis=0))  # @hl:elect


def disjoint_merge(trimmed, sign, lam):
    # @step:5 只平均和选出的符号一致的非零值，再乘 λ
    t = _stack(trimmed)
    agree = (t != 0) & (np.sign(t) == sign)
    n = agree.sum(axis=0)
    # ⚠️ 分母是一致的个数，置 0 的和符号相反的都不算
    mean = np.where(agree, t, 0.0).sum(axis=0) / np.maximum(n, 1)  # @hl:disjoint
    return lam * mean


def ties_merge(deltas, k, lam):
    trimmed = np.stack([trim(d, k) for d in _stack(deltas)])
    return disjoint_merge(trimmed, elect_sign(trimmed), lam)


def dare(delta, p, rng):
    # @step:6 DARE 把每一维以概率 p 丢掉，留下的乘上 1/(1-p)
    _check_p(p)
    delta = np.asarray(delta, dtype=float)
    keep = np.array([rng() >= p for _ in range(delta.size)])
    # 💡 留下的概率是 1-p，乘上 1/(1-p) 以后期望还是原来的值
    return np.where(keep, delta / (1 - p), 0.0)  # @hl:dare


def uniform_soup(thetas):
    # @step:7 均匀的 soup 把几个微调模型的权重直接平均
    return _stack(thetas).mean(axis=0)


def greedy_soup(thetas, val_score):
    # @step:8 贪心的 soup 按单个模型在验证集上的分数从高到低试，加进来不变差才留下
    order = sorted(range(len(thetas)), key=lambda i: -val_score(thetas[i]))
    soup = [thetas[order[0]]]
    best = val_score(uniform_soup(soup))
    for i in order[1:]:
        cand = uniform_soup(soup + [thetas[i]])
        s = val_score(cand)
        # ⚠️ 变差就不加；论文写的是不低于当前的分数（>=）
        if s >= best:
            soup.append(thetas[i])
            best = s
    return uniform_soup(soup)
# @endregion


def conflicts(vectors):
    """符号不一致的维（从 0 数）：这一维的非零值里既有正的、也有负的"""
    v = _stack(vectors)
    pos = (v > 0).any(axis=0)
    neg = (v < 0).any(axis=0)
    return [int(j) for j in np.flatnonzero(pos & neg)]


def lora_mean_product(Bs, As):
    """几个 LoRA 的增量 B_t A_t 的平均（合并成一个 ΔW 时该要的）"""
    return sum(B @ A for B, A in zip(Bs, As)) / len(Bs)


def lora_product_of_means(Bs, As):
    """分别平均 B 和 A 再相乘：多出 B_s A_t（s ≠ t）的交叉项"""
    return (sum(Bs) / len(Bs)) @ (sum(As) / len(As))


def fmt(x):
    """格子里的数：0 写 0，其余两位小数，负号用 −（和 mgFmt 一样）"""
    if x == 0:
        return '0'
    return ('−' if x < 0 else '') + f'{abs(x):.2f}'


def figure():
    """图里用到的全部数（和 mgFigure 对上）"""
    zero = np.zeros(DELTAS.shape[1])
    avg = task_arithmetic(zero, DELTAS, LAMBDA_TA)
    trimmed = np.stack([trim(d, K) for d in DELTAS])
    sign = elect_sign(trimmed)
    r = mulberry32(SEED)
    dared = np.stack([dare(d, P, r) for d in DELTAS])
    r = mulberry32(SEED)
    masks = np.array([[r() >= P for _ in range(DELTAS.shape[1])] for _ in DELTAS])
    return {
        'avg': avg,
        'trimmed': trimmed,
        'sign': sign,
        'ties': disjoint_merge(trimmed, sign, LAMBDA_TIES),
        'masks': masks,
        'dared': dared,
        'dare': task_arithmetic(zero, dared, LAMBDA_TA),
        'conflicts_raw': conflicts(DELTAS),
        'conflicts_trim': conflicts(trimmed),
    }
