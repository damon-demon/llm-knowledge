"""学习率调度（lr-schedules 的解法）：预热加余弦、WSD、线性降到 0 三种调度，schedule-free SGD，带噪声的二次函数，纯 Python 和 NumPy。

三种调度都返回第 t 步的学习率（t = 0, 1, …, total − 1 是训练的步，t = total 只是终点）。预热都是 t < warmup 时 peak·(t + 1)/warmup，
第 warmup − 1 步到峰值，warmup = 0 时不预热；测试拿 `torch` 2.12.0、2.15.0 的 `LinearLR`、`CosineAnnealingLR`、`LambdaLR`、
`SequentialLR` 拼出同样的调度逐步核对。WSD 的衰减段可以是线性的，也可以是 2405.18392 v3 第 3.2 节的 (1-sqrt)。
schedule_free_sgd 照 2405.15682 v4 第 2 节的式 (3)–(5) 写，`torch` 2.12.0、2.15.0 里没有它，测试拿逐行照抄的式子和它的性质核对。
nqm 是带噪声的二次函数上每个方向的均值和方差的逐步递推（本页自己推的）；figure_* 是图的孪生，和 src/lib/lr-schedule.ts 的读数逐个对上。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），错误信息和 src/lib/lr-schedule.ts 的一样"""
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


def _check_run(t, total, warmup, peak):
    if not (_int(total) and total >= 1):
        raise ValueError(f'the total number of steps must be a positive integer, got {_js(total)}')
    if not (_int(warmup) and 0 <= warmup < total):
        raise ValueError(f'the warmup must be an integer in [0, total), got {_js(warmup)}')
    if not (_int(t) and 0 <= t <= total):
        raise ValueError(f'the step must be an integer in [0, total], got {_js(t)}')
    if not (_num(peak) and math.isfinite(peak) and peak > 0):
        raise ValueError(f'the peak learning rate must be a positive finite number, got {_js(peak)}')


def _check_floor(lr_min, peak):
    if not (_num(lr_min) and 0 <= lr_min <= peak):
        raise ValueError(f'the final learning rate must be in [0, peak], got {_js(lr_min)}')


def _check_decay(decay, total, warmup, shape):
    if not (_int(decay) and 1 <= decay <= total - warmup):
        raise ValueError(f'the decay must be an integer in [1, total − warmup], got {_js(decay)}')
    if shape not in ('linear', 'sqrt'):
        raise ValueError(f"the decay shape is 'linear' or 'sqrt', got {shape!r}")


# @region:main
def warmup_cosine(t, total, warmup, peak, lr_min):
    # @step:1 预热，前 warmup 步线性升，第 warmup − 1 步到峰值
    _check_run(t, total, warmup, peak)
    _check_floor(lr_min, peak)
    if t < warmup:
        return peak * (t + 1) / warmup
    # @step:2 余弦从预热结束量起，半个周期走到终点，从峰值降到 lr_min
    x = (t - warmup) / (total - warmup)
    return lr_min + (peak - lr_min) * (1 + math.cos(math.pi * x)) / 2  # @hl:cos


def wsd(t, total, warmup, decay, peak, shape='linear'):
    # @step:3 WSD 先预热、再恒定，最后 decay 步降到 0
    _check_run(t, total, warmup, peak)
    _check_decay(decay, total, warmup, shape)
    if t < warmup:
        return peak * (t + 1) / warmup
    if t < total - decay:
        return peak
    if shape == 'linear':
        return peak * (total - t) / decay  # @hl:wsd
    # 💡 (1-sqrt) 一开始降得快，后面慢：同样的步数里面积比线性的小
    drop = math.sqrt((t - (total - decay)) / decay)
    return peak * (1 - drop)


def linear_to_zero(t, total, warmup, peak):
    # @step:4 线性降到 0，从预热结束一直降，终点正好是 0
    _check_run(t, total, warmup, peak)
    if t < warmup:
        return peak * (t + 1) / warmup
    return peak * (total - t) / (total - warmup)  # @hl:lin


def schedule_free_sgd(grad, x1, lr, beta, steps):
    # @step:5 z 是 SGD 走的序列，x 是 z 的平均，梯度在两者之间的 y 上算
    x1 = np.asarray(x1, dtype=np.float64)
    _check_sf(x1, lr, beta, steps)
    x, z = x1.copy(), x1.copy()
    for t in range(1, int(steps) + 1):
        # ⚠️ y 只用来算梯度，评估、保存用的是 x
        y = (1 - beta) * z + beta * x
        z = z - lr * np.asarray(grad(y, t), dtype=np.float64)
        # @step:6 c = 1/(t + 1)，x 是 z_1 到 z_{t+1} 的等权平均
        c = 1 / (t + 1)
        x = (1 - c) * x + c * z
    return x, z
# @endregion


def _check_sf(x1, lr, beta, steps):
    if x1.size == 0 or not np.all(np.isfinite(x1)):
        raise ValueError('the starting point must be a non-empty array of finite numbers')
    if not (_num(lr) and math.isfinite(lr) and lr > 0):
        raise ValueError(f'the learning rate must be a positive finite number, got {_js(lr)}')
    if not (_num(beta) and 0 <= beta <= 1):
        raise ValueError(f'beta must be in [0, 1], got {_js(beta)}')
    if not (_int(steps) and steps >= 1):
        raise ValueError(f'the number of steps must be a positive integer, got {_js(steps)}')


def nqm(lrs, h, s2, x0):
    """带噪声的二次函数 Σ h_i x_i²/2：每一步的随机梯度是 h_i x_i 加上零均值、方差 s2_i 的噪声。
    返回每一步以后（含第 0 步）loss 的期望的两部分：偏差 Σ h m²/2 和噪声 Σ h v/2，m、v 是 x 的均值和方差。"""
    lrs = np.asarray(lrs, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    s2 = np.asarray(s2, dtype=np.float64)
    m = np.array(x0, dtype=np.float64)
    if lrs.ndim != 1 or lrs.size == 0 or not np.all(np.isfinite(lrs)) or np.any(lrs < 0):
        raise ValueError('the learning rates must be a non-empty list of non-negative finite numbers')
    if not (h.shape == s2.shape == m.shape and h.ndim == 1 and h.size >= 1):
        raise ValueError('h, s2 and x0 must be 1-D arrays of the same length')
    if not (np.all(np.isfinite(h)) and np.all(h > 0) and np.all(np.isfinite(s2)) and np.all(s2 >= 0) and np.all(np.isfinite(m))):
        raise ValueError('h must be positive, s2 non-negative, and all of them finite')
    v = np.zeros_like(m)
    bias, noise = [float(h @ m**2 / 2)], [0.0]
    for e in lrs:
        q = 1 - e * h
        m = q * m
        v = q * q * v + e * e * s2
        bias.append(float(h @ m**2 / 2))
        noise.append(float(h @ v / 2))
    return np.array(bias), np.array(noise)


def stationary_variance(lr, h, s2):
    """学习率不变时方差的不动点：v = (1 − ηh)² v + η² s2 的解 η s2/(2h − ηh²)，要 0 < ηh < 2"""
    if not (_num(lr) and _num(h) and _num(s2) and lr > 0 and h > 0 and s2 >= 0 and math.isfinite(s2) and lr * h < 2):
        raise ValueError(f'needs lr > 0, h > 0, s2 ≥ 0 and lr·h < 2, got lr = {_js(lr)}, h = {_js(h)}, s2 = {_js(s2)}')
    return lr * s2 / (2 * h - lr * h * h)


# 图的设定：和 src/lib/lr-schedule.ts 一样（预热、余弦的终点、衰减段的初值读 src/lib/anneal-recipes.ts，测试从那个文件里读出来核对）
FIG_T = 1000
FIG_WARMUP = 20
FIG_FLOOR = 0.1
FIG_KINDS = ('const', 'cos', 'wsd', 'lin')
FIG_DECAYS = (100, 200, 300, 500)
FIG_NOISES = (0, 0.004, 0.02, 0.1)
FIG_CURV = tuple(2.0 ** -(1 + 2 * i) for i in range(5))
_SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def figure_lr(kind, t, d):
    """lsLr 的孪生：第 t 步的学习率（峰值是 1）"""
    if kind not in FIG_KINDS:
        raise ValueError(f'the schedule is one of const, cos, wsd, lin, got {kind}')
    if not (_int(t) and 0 <= t <= FIG_T):
        raise ValueError(f'the step is an integer in [0, 1000], got {_js(t)}')
    if not (_num(d) and d in FIG_DECAYS):
        raise ValueError(f'the decay length is one of 100, 200, 300, 500, got {_js(d)}')
    W = FIG_WARMUP
    if t < W:
        return (t + 1) / W
    if kind == 'const':
        return 1.0
    if kind == 'cos':
        return FIG_FLOOR + (1 - FIG_FLOOR) * (1 + math.cos(math.pi * (t - W) / (FIG_T - W))) / 2
    if kind == 'wsd':
        return 1.0 if t < FIG_T - d else (FIG_T - t) / d
    return (FIG_T - t) / (FIG_T - W)


def figure_run(kind, d, s2):
    """lsRun 的孪生：1000 步以后的偏差、噪声和面积，都除以起点的 loss"""
    if not (_num(s2) and s2 in FIG_NOISES):
        raise ValueError(f'the noise is one of 0, 0.004, 0.02, 0.1, got {_js(s2)}')
    lrs = [figure_lr(kind, t, d) for t in range(FIG_T)]
    h = np.array(FIG_CURV)
    bias, noise = nqm(lrs, h, s2 * h, np.ones(5))
    L0 = bias[0]
    area = 0.0
    for e in lrs:
        area += e  # 和 TypeScript 一样逐个相加
    return bias[-1] / L0, noise[-1] / L0, area


def figure_fmt(x):
    """lsFmt 的孪生：0 写 0，别的写三位有效数字 a × 10⁻ᵏ，数和乘号之间是不换行的空格"""
    if not (_num(x) and 0 <= x < 0.1):
        raise ValueError(f'a value in [0, 0.1), got {_js(x)}')
    if x == 0:
        return '0'
    a, e = f'{x:.2e}'.split('e')
    return f'{a}\u00a0×\u00a010{str(int(e)).translate(_SUP)}'


def figure_area_fmt(x):
    """lsAreaFmt 的孪生：最多两位小数，去掉末尾的 0"""
    if not (_num(x) and 0 <= x <= FIG_T):
        raise ValueError(f'an area in [0, 1000], got {_js(x)}')
    return _js(float(f'{x:.2f}'))


def figure_readouts(di, si):
    """lsReadouts 的孪生：每种调度一行 loss/偏差/噪声/面积"""
    if not (_int(di) and 0 <= di <= 3):
        raise ValueError(f'the decay switch is an integer in [0, 3], got {_js(di)}')
    if not (_int(si) and 0 <= si <= 3):
        raise ValueError(f'the noise switch is an integer in [0, 3], got {_js(si)}')
    d, s2 = FIG_DECAYS[int(di)], FIG_NOISES[int(si)]
    rows = {}
    for k in FIG_KINDS:
        b, n, a = figure_run(k, d, s2)
        rows[k] = {'area': figure_area_fmt(a), 'loss': figure_fmt(b + n), 'bias': figure_fmt(b), 'noise': figure_fmt(n)}
    return {'decay': f'{d}\u00a0步（{_js(100 * d / FIG_T)}%）', 'noise': _js(s2), 'rows': rows}
