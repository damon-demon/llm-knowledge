"""数据配比（NumPy）：DoReMi 的领域权重更新和各步的平均（2305.10429 v4 的算法 1），
Data Mixing Laws 的指数形式 L(w) = a + k·exp(Σ_j t_j w_j) 在对数空间里的拟合（2403.16952 的式 1；
原文的常数项叫 c，这里叫 a，c 留给 DoReMi 的混合系数），以及 RegMix 式的「用回归预测配比的 loss、
选预测最低的候选」（2407.01492；论文报告的配比用的是 LightGBM，这里用线性回归）。
DOREMI_* 和 doremi_figure 与 data-mixing 页的图（src/lib/doremi.ts）一样。"""

import numpy as np

DOREMI_DOMAINS = ("网页", "代码", "数学")
DOREMI_ETA = 1.0
DOREMI_C = 0.1  # 图里取大，让混合看得出来；论文 v4 是 1e-3（v1、v2 是 1e-4）
DOREMI_EXCESS = (
    ((0.8, -0.2, 0.4, 0.2), (1.2, 0.6, -0.4, 1.0), (0.1, -0.3, 0.2, -0.2)),
    ((0.6, 0.2, -0.1, 0.3), (0.5, 0.3, -0.2, 0.4), (0.2, 0.0, -0.1, 0.2)),
    ((0.4, 0.1, 0.3, -0.2), (0.2, -0.1, 0.3, 0.1), (0.1, 0.1, -0.2, 0.0)),
)


# @region:main
def doremi_step(w, excess, eta=1.0, c=1e-3):
    # @step:1 每个 token 的超额 loss ℓ_θ − ℓ_ref 截断到 0，再按这个领域的 token 数平均
    clipped = [np.maximum(np.asarray(e, dtype=float), 0.0) for e in excess]  # @hl:excess
    lam = np.array([x.mean() for x in clipped])  # @hl:lam
    # @step:2 指数梯度：权重乘上 exp(η·λ) 再归一化，超额 loss 大的领域上调
    w = np.asarray(w, dtype=float) * np.exp(eta * lam)  # @hl:upd
    w = w / w.sum()
    # @step:3 和均匀分布混合，每个领域的权重不低于 c/K
    return (1 - c) * w + c / len(w)  # @hl:smooth


def doremi_average(history):
    # @step:4 输出各步权重的平均，不是最后一步的
    # 💡 单步的权重在极小极大问题里可能来回摆，取各步的平均（论文照 Nemirovski 等的做法）
    return np.mean(np.asarray(history, dtype=float), axis=0)  # @hl:avg


def fit_mixing_law(w, loss, grid=200):
    # @step:5 L(w) = a + k·exp(Σ t_j w_j)：对每个候选的 a，log(L − a) 对 w 是线性的
    # ⚠️ 比例加起来是 1，k 和 t 里只有 K 个独立的数，这里令最后一个领域的 t 为 0
    w, loss = np.asarray(w, dtype=float), np.asarray(loss, dtype=float)
    x = np.column_stack([np.ones(len(w)), w[:, :-1]])
    best = None
    for a in np.linspace(0.0, loss.min(), grid, endpoint=False):
        coef = np.linalg.lstsq(x, np.log(loss - a), rcond=None)[0]
        err = float(np.sum((a + np.exp(x @ coef) - loss) ** 2))
        if best is None or err < best[0]:
            best = (err, a, coef)
    _, a, coef = best
    return a, float(np.exp(coef[0])), np.append(coef[1:], 0.0)


def regmix_select(mixtures, losses, candidates):
    # @step:6 用小模型的（配比，loss）拟合线性回归，预测每个候选配比的 loss，选最低的
    m, cand = np.asarray(mixtures, dtype=float), np.asarray(candidates, dtype=float)
    x = np.column_stack([np.ones(len(m)), m[:, :-1]])
    beta = np.linalg.lstsq(x, np.asarray(losses, dtype=float), rcond=None)[0]
    pred = np.column_stack([np.ones(len(cand)), cand[:, :-1]]) @ beta
    return cand[int(np.argmin(pred))], pred
# @endregion


def simplex_grid(k, step):
    """k 个领域、每个比例是 step 的整数倍的全部配比（按字典序）。"""
    n = round(1 / step)
    if abs(n * step - 1) > 1e-9:
        raise ValueError(f"step {step} does not divide 1")
    out = []

    def rec(prefix, left):
        if len(prefix) == k - 1:
            out.append(prefix + [left])
            return
        for i in range(left + 1):
            rec(prefix + [i], left - i)

    rec([], n)
    return np.array(out, dtype=float) / n


def doremi_figure(excess=DOREMI_EXCESS, eta=DOREMI_ETA, c=DOREMI_C):
    """图里的读数（三位小数的字符串）：第一轮的 λ、更新后和混合后的权重，三轮的权重和它们的平均。"""
    k = len(excess[0])
    w = np.full(k, 1 / k)
    hist = []
    first = None
    for ex in excess:
        lam = np.array([np.maximum(np.asarray(e, dtype=float), 0.0).mean() for e in ex])
        raw = w * np.exp(eta * lam)
        upd = raw / raw.sum()
        w = doremi_step(w, ex, eta, c)
        hist.append(w)
        if first is None:
            first = (lam, upd)
    f3 = lambda v: [f"{x:.3f}" for x in v]
    return {
        "lam": f3(first[0]),
        "upd": f3(first[1]),
        "rounds": [f3(h) for h in hist],
        "mean": f3(doremi_average(hist)),
    }
