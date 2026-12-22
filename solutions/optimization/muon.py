"""Muon 的 Newton–Schulz 正交化和一步（muon 的手撕题）：照 Keller Jordan 2024 年的博客和 `torch.optim.Muon`（2.12.0、2.15.0 的写法一样，只是 2.15.0 多了一种调学习率的选项），NumPy。

`torch` 2.12.0、2.15.0 的 Newton–Schulz 在 bfloat16 里算，这里在 float64 里算；测试拿 float64 的奇异值分解核对 newton_schulz，拿 float64 的 `torch.optim.Muon`
（把它的 Newton–Schulz 换成逐行照抄、只去掉 bfloat16 的那一份）逐步核对 muon_step，再拿原样的 `torch.optim.Muon` 按 bfloat16 的误差放宽容差核对一步。
图的 TypeScript 孪生是 src/lib/newton-schulz.ts，figure_readouts 和它的 nsReadouts 逐个对上。
"""
import decimal
import math
import numbers

import numpy as np

QUINTIC = (3.4445, -4.775, 2.0315)  # Keller Jordan 的五次系数，torch 2.12.0、2.15.0 的默认值
CUBIC = (1.5, -0.5, 0.0)  # 经典的三次 Newton–Schulz
METHODS = ('三次', '五次')
FORMULAS = ('1.5σ − 0.5σ³', '3.4445σ − 4.7750σ³ + 2.0315σ⁵')
KMAX = 10  # 图里步数滑块的最大值


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、1e-8 而不是 1e-08），错误信息和 src/lib/newton-schulz.ts 的一样"""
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


def _check_matrix(G):
    if np.ndim(G) != 2:
        raise ValueError(f'Muon only takes 2-D matrices, got shape {np.shape(G)}')


def _check_ns(coeffs, steps, eps):
    if not (len(coeffs) == 3 and all(_num(c) and math.isfinite(c) for c in coeffs)):
        raise ValueError(f'three finite coefficients a, b, c, got {coeffs!r}')
    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and 0 <= steps < 100):
        raise ValueError(f'the number of steps must be an integer in [0, 100), got {_js(steps)}')
    if not (_num(eps) and eps > 0 and math.isfinite(eps)):
        raise ValueError(f'eps must be a positive finite number, got {_js(eps)}')


def _check_step(lr, momentum, weight_decay, adjust_lr):
    if not (_num(lr) and lr > 0 and math.isfinite(lr)):
        raise ValueError(f'the learning rate must be a positive finite number, got {_js(lr)}')
    if not (_num(momentum) and 0 <= momentum < 1):
        raise ValueError(f'the momentum must be in [0, 1), got {_js(momentum)}')
    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):
        raise ValueError(f'the weight decay must be a non-negative finite number, got {_js(weight_decay)}')
    if adjust_lr not in ('original', 'match_rms_adamw'):
        raise ValueError(f"adjust_lr must be 'original' or 'match_rms_adamw', got {adjust_lr!r}")


# @region:main
def newton_schulz(G, coeffs=QUINTIC, steps=5, eps=1e-7):
    # @step:1 宽的矩阵，先除以 Frobenius 范数，奇异值都落进 [0, 1]
    _check_matrix(G)
    _check_ns(coeffs, steps, eps)
    a, b, c = coeffs
    X = np.array(G, dtype=float)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    X = X / max(np.linalg.norm(X), eps)  # @hl:norm
    # @step:2 每步把每个奇异值 σ 换成 aσ + bσ³ + cσ⁵
    for _ in range(int(steps)):  # @hl:iter
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X  # @hl:poly
    # ⚠️ 转置回去：输出和 G 一样形状
    return X.T if tall else X


def muon_step(W, G, buf, lr, momentum=0.95, nesterov=True,
              weight_decay=0.1, adjust_lr='original',
              coeffs=QUINTIC, steps=5, eps=1e-7):
    # @step:3 动量是 G 的指数移动平均，Nesterov 再往前看一步
    _check_matrix(W)
    _check_step(lr, momentum, weight_decay, adjust_lr)
    G = np.asarray(G, dtype=float)
    buf = momentum * buf + (1 - momentum) * G
    d = (1 - momentum) * G + momentum * buf if nesterov else buf
    O = newton_schulz(d, coeffs, steps, eps)
    # @step:4 按形状调学习率，衰减乘的是没调过的学习率
    rows, cols = W.shape
    if adjust_lr == 'original':
        scale = math.sqrt(max(1, rows / cols))
    else:
        # 💡 满秩的 UVᵀ 的均方根是 1/√max(rows, cols)，乘上这个就是 0.2
        scale = 0.2 * math.sqrt(max(rows, cols))
    W = W * (1 - lr * weight_decay) - lr * scale * O
    return W, buf
# @endregion


def _check_method(method):
    if not (_num(method) and method in (0, 1)):
        raise ValueError(f'the method switch is 0 or 1, got {_js(method)}')


def _check_k(k):
    if not (_num(k) and math.isfinite(k) and k == int(k) and 0 <= k <= KMAX):
        raise ValueError(f'the number of steps must be an integer in [0, 10], got {_js(k)}')


def _check_sigma(x):
    if not (_num(x) and x >= 0 and math.isfinite(x)):
        raise ValueError(f'a singular value must be a non-negative finite number, got {_js(x)}')


SIGMAS = tuple(10 ** (-3 + 3 * i / 15) for i in range(16))  # 图里的 16 个奇异值，10⁻³ 到 1
FRO = math.sqrt(sum(s * s for s in SIGMAS))  # 约 1.29
NORMED = tuple(s / FRO for s in SIGMAS)  # 7.8 × 10⁻⁴ 到 0.78


def figure_poly(x, method):
    """一步的多项式，写成 σ(a + σ²(b + cσ²))，和 nsPoly 逐位一样。"""
    _check_sigma(x)
    _check_method(method)
    a, b, c = (CUBIC, QUINTIC)[int(method)]
    y = x * x
    return x * (a + y * (b + c * y))


def figure_iter(x, method, k):
    """走 k 步，和 nsIter 一样。"""
    _check_k(k)
    for _ in range(int(k)):
        x = figure_poly(x, method)
    return x


_SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def figure_fmt(x):
    """读数的写法，和 nsFmt 一样：0.1 以上两位小数，0.01 到 0.1 三位小数，再小的两位有效数字的科学记数法（不换行的空格）。"""
    if not (_num(x) and x > 0 and math.isfinite(x)):
        raise ValueError(f'a positive finite number, got {_js(x)}')
    if x >= 0.1:
        return f'{x:.2f}'
    if x >= 0.01:
        return f'{x:.3f}'
    mant, exp = f'{x:.1e}'.split('e')
    return f'{mant}\u00a0×\u00a010{str(int(exp)).translate(_SUP)}'


def figure_err(values):
    """离 1 最远的距离 max |x − 1|，和 nsErr 一样。"""
    if len(values) == 0:
        raise ValueError('at least one value')
    return max(abs(x - 1) for x in values)


def figure_readouts(method, k):
    """NewtonSchulzExplorer 的读数：和 src/lib/newton-schulz.ts 的 nsReadouts 一样。"""
    _check_method(method)
    v = [figure_iter(x, method, k) for x in NORMED]
    a, b, c = (CUBIC, QUINTIC)[int(method)]
    return {
        'method': METHODS[int(method)],
        'fro': f'{FRO:.2f}',
        'smin': figure_fmt(NORMED[0]),
        'smax': figure_fmt(NORMED[15]),
        'coef': FORMULAS[int(method)],
        'slope': _js(a),
        'p1': f'{a + b + c:.3f}',
        'min': figure_fmt(min(v)),
        'max': figure_fmt(max(v)),
        'err': figure_fmt(figure_err(v)),
    }
