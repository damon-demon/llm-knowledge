"""pass@k：无偏估计（连乘形式）、先估 p 再算的对照，以及一个玩具题目集合上底座和 RL 之后的精确曲线和交叉点（纯 Python）。"""

from math import exp, log, prod


# @region:main
def pass_at_k(n, c, k):
    # @step:1 无偏估计：n 次采样里 c 次对，不放回地挑 k 个，至少一个对的概率 1 − C(n−c, k)/C(n, k)
    if n - c < k:
        return 1.0  # 错的不到 k 个，挑出来的 k 个里一定有对的
    # 💡 C(n−c, k)/C(n, k) 写成 ∏(1 − k/i)，i 从 n−c+1 到 n：不用算很大的组合数（2107.03374 的写法）
    return 1.0 - prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def pass_at_k_plugin(n, c, k):
    # @step:2 对照：先估 p̂ = c/n，再算 1 − (1 − p̂)^k
    # ⚠️ 1 − (1 − p̂)^k 是 p̂ 的凹函数，n 有限、k > 1 时期望系统性地偏低，n 不同的结果也没法公平比较
    return 1.0 - (1.0 - c / n) ** k


def pass_curve(ps, k):
    # @step:3 成功率已知时，题目集合上的 pass@k：每道题 1 − (1 − p_i)^k，再平均（k 可以是实数）
    return sum(1.0 - (1.0 - p) ** k for p in ps) / len(ps)


def sharpen(ps, lam, rescue=False, group=8):
    # @step:4 玩具的 RL：组里 G 条至少一条对的概率 e 当证据，logit 挪 λ(2e − 1)；rescue 时都往上挪 λ
    out = []
    for p in ps:
        if p == 0.0:
            # ⚠️ 底座从来解不出的题，挪 logit 也挪不出来：这个玩具里的 RL 不扩展支撑集
            out.append(0.0)
            continue
        e = 1.0 - (1.0 - p) ** group
        z = log(p / (1.0 - p)) + (lam if rescue else lam * (2.0 * e - 1.0))  # @hl:rl
        out.append(1.0 / (1.0 + exp(-z)))
    return out


def crossing(base, rl, k_max=1024):
    # @step:5 交叉点：RL 的 pass@k 第一次低于底座的 k，在对数轴上往右找，找到后二分
    def gap(k):
        return pass_curve(rl, k) - pass_curve(base, k)

    if gap(1) <= 0:
        return None  # k = 1 时 RL 就不比底座好
    lo = 1.0
    while lo < k_max:
        hi = min(lo * 2**0.125, k_max)
        if gap(hi) < 0:
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)  # @hl:cross
            return (lo + hi) / 2
        lo = hi
    return None
# @endregion
