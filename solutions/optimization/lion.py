"""Lion 的一步和按范数的最速下降（lion-sign-descent 的手撕题）：照 2302.06675 v4 的 Program 1 和附录 A 的算法 2、2409.20325 v2 的命题 1 和命题 2，NumPy。

`torch` 没有 Lion（2.12.0、2.15.0 都没有），测试按论文的式子和性质核对。图的 TypeScript 孪生是 src/lib/steepest.ts，figure_readouts 和它的 stReadouts 逐个对上。
"""
import decimal
import math
import numbers

import numpy as np

ANGLES = (0, 15, 30, 45, 60, 75, 90)  # 图里梯度方向的七档（度）
NORMS = ('ℓ2', 'ℓ∞')
H = 1  # 图里的锐度


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、1e-8 而不是 1e-08），错误信息和 src/lib/steepest.ts 的一样"""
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


def _check_lr(lr):
    if not (_num(lr) and lr > 0 and math.isfinite(lr)):
        raise ValueError(f'the learning rate must be a positive finite number, got {_js(lr)}')


def _check_betas(beta1, beta2):
    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError(f'beta1 and beta2 must be in [0, 1), got {_js(beta1)} and {_js(beta2)}')


def _check_wd(weight_decay):
    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):
        raise ValueError(f'the weight decay must be a non-negative finite number, got {_js(weight_decay)}')


def _check_norm(norm):
    if norm not in ('l2', 'linf'):
        raise ValueError(f"the norm must be 'l2' or 'linf', got {norm!r}")


def _check_sharpness(h):
    if not (_num(h) and h > 0 and math.isfinite(h)):
        raise ValueError(f'the sharpness must be a positive finite number, got {_js(h)}')


# @region:main
def lion_step(theta, g, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0):
    # @step:1 当前梯度和动量按 β₁ 插值，再取符号
    _check_lr(lr)
    _check_betas(beta1, beta2)
    _check_wd(weight_decay)
    g = np.asarray(g, dtype=float)
    c = beta1 * m + (1 - beta1) * g
    # ⚠️ np.sign(0) 是 0，这个坐标这一步只剩衰减
    update = np.sign(c)
    # @step:2 动量按 β₂ 更新，用的是同一个 g
    m = beta2 * m + (1 - beta2) * g
    # @step:3 解耦的衰减，和 torch 2.12.0、2.15.0 的 AdamW 一样也乘学习率
    return theta - lr * (update + weight_decay * theta), m


def steepest_step(g, norm, sharpness=1.0):
    # @step:4 单位球上和 g 内积最大的方向 u
    _check_norm(norm)
    _check_sharpness(sharpness)
    g = np.asarray(g, dtype=float)
    n2 = math.sqrt(float(g @ g))
    # 💡 ℓ∞ 的方向为什么是 sign(g)？每个坐标都取到 ±1 时 gᵀu 最大
    u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g)  # @hl:dir
    # @step:5 gᵀu 就是对偶范数，步长再除以锐度
    dual = float(g @ u)  # @hl:dual
    return -(dual / sharpness) * u  # @hl:step
# @endregion


def _check_angle(deg):
    if not (_num(deg) and 0 <= deg <= 90):
        raise ValueError(f'the angle must be in [0, 90] degrees, got {_js(deg)}')


def _check_switch(norm):
    if not (_num(norm) and norm in (0, 1)):
        raise ValueError(f'the norm switch is 0 or 1, got {_js(norm)}')


def _check_vec(g):
    if not (len(g) == 2 and all(_num(x) and math.isfinite(x) for x in g)):
        got = ', '.join(_js(x) for x in g) if len(g) == 2 else f'{len(g)} numbers'
        raise ValueError(f'a gradient of two finite numbers, got {got}')


def figure_grad(deg):
    """φ 度的梯度 (cos φ, sin φ)，小于 10⁻¹² 的坐标写成 0（cos 90° 在浮点里是 6 × 10⁻¹⁷），和 stGrad 一样。"""
    _check_angle(deg)
    r = deg * math.pi / 180
    return tuple(0.0 if abs(x) < 1e-12 else x for x in (math.cos(r), math.sin(r)))


def figure_argmax(g, norm):
    """单位球上和 g 内积最大的方向（norm 是 0 时 ℓ2、1 时 ℓ∞，sign(0) 取 0），和 stArgmax 一样。"""
    _check_vec(g)
    _check_switch(norm)
    if norm == 0:
        n = math.hypot(g[0], g[1])
        return (g[0] / n, g[1] / n) if n > 0 else (0.0, 0.0)
    return tuple(float(np.sign(x)) + 0.0 for x in g)


def figure_dual(g, norm):
    """对偶范数 gᵀu，和 stDual 一样。"""
    u = figure_argmax(g, norm)
    return g[0] * u[0] + g[1] * u[1]


def figure_angle(g, norm):
    """u 和 g 的夹角（度），cos 截到 [−1, 1] 里，和 stAngle 一样。"""
    u = figure_argmax(g, norm)
    c = (g[0] * u[0] + g[1] * u[1]) / (math.hypot(g[0], g[1]) * math.hypot(u[0], u[1]))
    return math.degrees(math.acos(min(1.0, max(-1.0, c))))


def figure_curve(norm):
    """φ = 0°, 1°, …, 90° 时的对偶范数，和 stCurve 一样。"""
    return [figure_dual(figure_grad(d), norm) for d in range(91)]


def _f2(x):
    return f'{x + 0.0:.2f}'


def figure_readouts(deg, norm):
    """SteepestExplorer 的读数：和 src/lib/steepest.ts 的 stReadouts 一样（一步用上面 region 里的 steepest_step 算）。"""
    g = figure_grad(deg)
    u = figure_argmax(g, norm)
    step = steepest_step(g, ('l2', 'linf')[int(norm)], H)
    return {
        'norm': NORMS[int(norm)],
        'u': f'({_f2(u[0])}, {_f2(u[1])})',
        'ulen': _f2(math.hypot(u[0], u[1])),
        'angle': f'{figure_angle(g, norm):.0f}°',
        'dual': _f2(figure_dual(g, norm)),
        'step': _f2(math.hypot(float(step[0]), float(step[1]))),
    }
