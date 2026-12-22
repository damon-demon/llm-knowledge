"""batch 和噪声尺度（batch-size-noise-scale 的解法）：用两种 batch 的平均梯度估计梯度噪声尺度（1812.06162 v1 附录 A.1 的式 (A.2)），
逐样本梯度上的 B_simple，步数–样本数的权衡（式 (2.11)，临界 batch 取成噪声尺度），换 batch 时的线性规则、平方根规则，
和 2507.07101 v4 式 (2) 按样本数固定半衰期的 β₂，NumPy。

noise_scale_two_batches 只要两种 batch 上的平均梯度：数据并行时小的是一张卡上的、大的是所有卡平均以后的，几乎不用多算。
它返回的 |G|² 和 tr Σ 的估计各自无偏，比值不是（比值的期望一般不等于期望的比值，单次的 |G|² 估计还可以是负的），论文的做法是两个量各做一个指数移动平均、再取比值，
见 ema_noise_scale。figure_* 是图的孪生，和 src/lib/noise-scale.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），错误信息和 src/lib/noise-scale.ts 的一样"""
    if not _num(x):
        return repr(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    # repr 给出最短的能还原的数字，和 JavaScript 的一样；小数点和指数照 ECMAScript 的 Number::toString 放
    t = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    d = ''.join(map(str, t.digits))
    k, n = len(d), len(d) + t.exponent
    if k <= n <= 21:
        out = d + '0' * (n - k)
    elif 0 < n <= 21:
        out = f'{d[:n]}.{d[n:]}'
    elif -6 < n <= 0:
        out = '0.' + '0' * -n + d
    else:
        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'
    return ('-' if x < 0 else '') + out


def _int(x):
    return _num(x) and math.isfinite(x) and x == int(x)


def _check_pos(name, x):
    if not (_num(x) and math.isfinite(x) and x > 0):
        raise ValueError(f'{name} must be a positive finite number, got {_js(x)}')


def _check_two(g_small, g_big, b_small, b_big):
    if g_small.shape != g_big.shape or g_small.size == 0 or not (np.all(np.isfinite(g_small)) and np.all(np.isfinite(g_big))):
        raise ValueError('the two gradients must be non-empty arrays of finite numbers with the same shape')
    if not (_int(b_small) and _int(b_big) and 1 <= b_small < b_big):
        raise ValueError(f'needs integer batch sizes 1 ≤ b_small < b_big, got b_small = {_js(b_small)}, b_big = {_js(b_big)}')


def _check_rows(X):
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0 or not np.all(np.isfinite(X)):
        raise ValueError('per_example_grads must be a 2-D array of finite numbers with at least two rows')


# @region:main
def noise_scale_two_batches(g_small, g_big, b_small, b_big):
    # @step:1 两种 batch 的平均梯度各算一次范数的平方；E|G_B|² = |G|² + tr Σ / B，两个方程、两个未知数
    g_small = np.asarray(g_small, dtype=np.float64)
    g_big = np.asarray(g_big, dtype=np.float64)
    _check_two(g_small, g_big, b_small, b_big)
    n_small = float(np.sum(g_small**2))
    n_big = float(np.sum(g_big**2))
    # @step:2 解出来就是附录 A.1 的式 (A.2)，两个估计各自无偏
    # ⚠️ 只有一对 batch 时 g2 可以是负的；比值 tr / g2 也不是无偏的，要先各自平均很多步
    g2 = (b_big * n_big - b_small * n_small) / (b_big - b_small)
    tr = (n_small - n_big) / (1 / b_small - 1 / b_big)
    return g2, tr


def ema_noise_scale(g2s, trs, beta):
    # @step:3 论文的做法是 |G|² 和 tr Σ 的估计各做一个指数移动平均，再取比值
    g2s = np.asarray(g2s, dtype=np.float64)
    trs = np.asarray(trs, dtype=np.float64)
    _check_ema(g2s, trs, beta)
    m_g, m_t, out = 0.0, 0.0, []
    for g2, tr in zip(g2s, trs):
        m_g = beta * m_g + (1 - beta) * g2
        m_t = beta * m_t + (1 - beta) * tr
        # 💡 两个平均用同一个 β，偏差修正的 1 − βᵗ 在比值里约掉了，不用修正
        out.append(m_t / m_g if m_g > 0 else math.inf)  # |G|² 的平均还不是正的
    return np.array(out)


def b_simple(per_example_grads):
    # @step:4 手里有逐样本的梯度时直接算，均值是 G，按行的样本协方差（除以 n − 1）的迹是 tr Σ
    X = np.asarray(per_example_grads, dtype=np.float64)
    _check_rows(X)
    g = X.mean(axis=0)
    tr = float(np.sum((X - g) ** 2)) / (X.shape[0] - 1)
    g2 = float(g @ g)
    if g2 == 0:
        raise ValueError('the mean gradient is zero, so B_simple is infinite')
    return tr / g2


def steps_examples(b, b_noise):
    # @step:5 式 (2.11)，临界 batch 取成噪声尺度，到同一个 loss 时步数、样本数各是最少的几倍
    _check_pos('the batch size', b)
    _check_pos('the noise scale', b_noise)
    steps = 1 + b_noise / b  # @hl:steps
    examples = 1 + b / b_noise  # @hl:samples
    return steps, examples


def scale_lr(lr, b_old, b_new, rule):
    # @step:6 换 batch 时线性规则乘 B_new/B_old（SGD，1706.02677），平方根规则乘 √(B_new/B_old)（Adam，2205.10287）
    _check_pos('the learning rate', lr)
    _check_pos('the old batch size', b_old)
    _check_pos('the new batch size', b_new)
    if rule == 'linear':
        return lr * b_new / b_old  # @hl:lin
    if rule == 'sqrt':
        return lr * math.sqrt(b_new / b_old)  # @hl:sqrt
    raise ValueError(f"the rule is 'linear' or 'sqrt', got {rule!r}")


def beta2_for_batch(beta2, b_old, b_new):
    # @step:7 β₂ 按样本数固定半衰期，batch 变成 κ 倍时一步看到 κ 倍的样本，衰减也乘 κ 次（2507.07101 v4 式 (2)）
    if not (_num(beta2) and 0 < beta2 < 1):
        raise ValueError(f'beta2 must be in (0, 1), got {_js(beta2)}')
    _check_pos('the old batch size', b_old)
    _check_pos('the new batch size', b_new)
    return beta2 ** (b_new / b_old)
# @endregion


def _check_ema(g2s, trs, beta):
    if g2s.ndim != 1 or g2s.shape != trs.shape or g2s.size == 0 or not (np.all(np.isfinite(g2s)) and np.all(np.isfinite(trs))):
        raise ValueError('g2s and trs must be non-empty 1-D arrays of finite numbers with the same length')
    if not (_num(beta) and 0 <= beta < 1):
        raise ValueError(f'beta must be in [0, 1), got {_js(beta)}')


def b_noise(g, sigma, h):
    """式 (2.8)：B_noise = tr(HΣ)/(GᵀHG)；H 是单位阵的倍数时就是 B_simple = tr Σ/|G|²（式 (2.9)）"""
    g = np.asarray(g, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    d = g.size
    ok = g.ndim == 1 and d > 0 and np.any(g != 0) and sigma.shape == h.shape == (d, d)
    ghg = float(g @ h @ g) if ok else 0.0
    if not (ok and ghg > 0):
        raise ValueError('needs a non-zero G, a square Σ and H of the same size, and GᵀHG > 0')
    return float(np.trace(h @ sigma)) / ghg


def sgd_progress(c):
    """二次近似下学习率取最优步长的 c 倍时，一步 loss 期望的下降占最优的几分之几：c(2 − c)（本页由式 (2.5)、(2.6) 推的）"""
    if not (_num(c) and math.isfinite(c) and c >= 0):
        raise ValueError(f'c must be a non-negative finite number, got {_js(c)}')
    return c * (2 - c)


# 图的设定：和 src/lib/noise-scale.ts 一样
FIG_BATCHES = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
FIG_NOISES = (256, 1024, 4096)
FIG_REF = 64


def _check_fig(b, bn):
    if not (_num(b) and math.isfinite(b) and b > 0):
        raise ValueError(f'a batch size must be a positive finite number, got {_js(b)}')
    if not (_num(bn) and math.isfinite(bn) and bn > 0):
        raise ValueError(f'the noise scale must be a positive finite number, got {_js(bn)}')


def figure_steps(b, bn):
    """bnSteps 的孪生：S/S_min = 1 + B_noise/B"""
    _check_fig(b, bn)
    return 1 + bn / b


def figure_samples(b, bn):
    """bnSamples 的孪生：E/E_min = 1 + B/B_noise"""
    _check_fig(b, bn)
    return 1 + b / bn


def figure_lin(b, bn):
    """bnLin 的孪生：从 B = 64 起的线性规则给的学习率除以 ε_opt(B)"""
    _check_fig(b, bn)
    return (b + bn) / (FIG_REF + bn)


def figure_sqrt(b, bn):
    """bnSqrt 的孪生：平方根规则，再乘 √(64/B)（和 TypeScript 一样先开方、再检查）"""
    s = math.sqrt(FIG_REF / b) if _num(b) and b > 0 else math.nan
    return s * figure_lin(b, bn)


def figure_cross(bn):
    """bnCross 的孪生：线性规则正好 2 倍的 batch"""
    if not (_num(bn) and math.isfinite(bn) and bn > 0):
        raise ValueError(f'the noise scale must be a positive finite number, got {_js(bn)}')
    return bn + 2 * FIG_REF


def figure_fmt(x):
    """bnFmt 的孪生：三位有效数字，和 toPrecision(3) 一样保留末尾的 0"""
    if not (_num(x) and 0.1 <= x < 100):
        raise ValueError(f'a ratio in [0.1, 100), got {_js(x)}')
    # 按 x 的精确值取三位有效数字，正好在中点时取大的（ECMAScript 的 toPrecision）；进位到 10 的下一个幂时少留一位小数
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_readouts(bi, ni):
    """bnReadouts 的孪生"""
    if not (_int(bi) and 0 <= bi <= 8):
        raise ValueError(f'the batch switch is an integer in [0, 8], got {_js(bi)}')
    if not (_int(ni) and 0 <= ni <= 2):
        raise ValueError(f'the noise switch is an integer in [0, 2], got {_js(ni)}')
    b, bn = FIG_BATCHES[int(bi)], FIG_NOISES[int(ni)]
    return {
        'b': _js(b),
        'noise': _js(bn),
        'steps': _js(figure_steps(b, bn)),
        'samples': _js(figure_samples(b, bn)),
        'crit': _js(bn),
        'lin': figure_fmt(figure_lin(b, bn)),
        'cross': _js(figure_cross(bn)),
        'sqrt': figure_fmt(figure_sqrt(b, bn)),
    }
