"""带动量的 SGD 和 Adam 的一步（sgd-momentum-adam 的手撕题）：照 `torch.optim.SGD` 和 `torch.optim.Adam`（2.12.0 和 2.15.0 的写法一样）的式子，NumPy。

图的 TypeScript 孪生是 src/lib/opt-path.ts，figure_readouts 和它的 opReadouts 逐个对上。
"""
import decimal
import math
import numbers

import numpy as np

H, X0, Y0, STEPS = 10.0, -1.0, 0.5, 50  # 图的设定：f = ½(h_x x² + h_y y²)，h_y = 10、h_x = 10/κ，从 (−1, 0.5) 走 50 步
BETA, BETA1, BETA2, EPS = 0.9, 0.9, 0.999, 1e-8  # 动量的 β，Adam 的 β₁、β₂、ε（`torch.optim.Adam` 的默认，`torch` 2.12.0、2.15.0 里一样）
KAPPAS = (1, 2, 5, 10, 20, 50, 100)
ETAS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.19)
METHODS = ('SGD', '动量', 'Adam')
KEYS = ('momentum', 'momentum', 'adam')


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、1e-8 而不是 1e-08），错误信息和 src/lib/opt-path.ts 的一样"""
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


def _check_beta(beta):
    if not (_num(beta) and 0 <= beta < 1):
        raise ValueError(f'beta must be in [0, 1), got {_js(beta)}')


def _check_adam(t, beta1, beta2, eps):
    if not (_num(t) and math.isfinite(t) and t == int(t) and t >= 1):
        raise ValueError(f'the step t must be a positive integer, got {_js(t)}')
    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError(f'beta1 and beta2 must be in [0, 1), got {_js(beta1)} and {_js(beta2)}')
    if not (_num(eps) and eps >= 0 and math.isfinite(eps)):
        raise ValueError(f'eps must be a non-negative finite number, got {_js(eps)}')


# @region:main
def sgd_momentum_step(theta, g, buf, lr, beta, nesterov=False):
    # @step:1 缓冲照 torch 2.12.0、2.15.0 的写法 b ← βb + g，第一步 b 就是 g
    _check_lr(lr)
    _check_beta(beta)
    if nesterov and beta == 0:
        raise ValueError('Nesterov momentum requires a momentum and zero dampening')
    g = np.asarray(g, dtype=float)
    # ⚠️ g 不乘 1 − β：梯度不变时 b 趋向 g/(1 − β)，步长趋向 η/(1 − β)
    b = g.copy() if buf is None else beta * buf + g
    # @step:2 Nesterov 按 g + βb 走，学习率乘在缓冲外面
    d = g + beta * b if nesterov else b
    return theta - lr * d, b  # @hl:momentum


def adam_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,
              bias_correction=True):
    # @step:3 m、v 是 g 和 g² 的指数移动平均，t 从 1 数
    _check_lr(lr)
    _check_adam(t, beta1, beta2, eps)
    g = np.asarray(g, dtype=float)
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    # @step:4 m、v 从 0 起步，前几步偏小，各除以 1 − βᵗ
    if bias_correction:
        m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)  # @hl:bias
    else:
        m_hat, v_hat = m, v
    # @step:5 ε 加在开方之后，也在修正之后
    # ⚠️ 不是 sqrt(v_hat + eps)：放进根号里，梯度小的坐标步长差很多
    return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v  # @hl:adam
# @endregion


def _check_kappa(kappa):
    if not (_num(kappa) and kappa >= 1 and math.isfinite(kappa)):
        raise ValueError(f'kappa must be a finite number of at least 1, got {_js(kappa)}')


def figure_path(method, kappa, lr, bc):
    """图左边的轨迹：从 (−1, 0.5) 走 50 步（51 个点）；method 0 是 SGD、1 是动量（β = 0.9）、2 是 Adam，bc = 1 时 Adam 不做偏差修正。"""
    if method not in (0, 1, 2) or isinstance(method, (bool, np.bool_)):
        raise ValueError(f'the method is 0, 1 or 2, got {_js(method)}')
    _check_kappa(kappa)
    _check_lr(lr)
    if bc not in (0, 1) or isinstance(bc, (bool, np.bool_)):
        raise ValueError(f'the bias-correction switch is 0 or 1, got {_js(bc)}')
    h = np.array([H / kappa, H])
    theta = np.array([X0, Y0])
    buf, m, v = None, np.zeros(2), np.zeros(2)
    out = [theta]
    for t in range(1, STEPS + 1):
        g = h * theta
        if method == 2:
            theta, m, v = adam_step(theta, g, m, v, t, lr, BETA1, BETA2, EPS, bias_correction=bc == 0)
        else:
            theta, buf = sgd_momentum_step(theta, g, buf, lr, BETA if method == 1 else 0.0)
        out.append(theta)
    return np.array(out)


def figure_loss_ratios(method, kappa, lr, bc):
    """每一步的 loss 除以起点的 loss。"""
    p = figure_path(method, kappa, lr, bc)
    loss = 0.5 * ((H / kappa) * p[:, 0] * p[:, 0] + H * p[:, 1] * p[:, 1])
    return loss / loss[0]


_SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def figure_sci(x):
    """两位有效数字的科学记数法，和 opSci 一样：0.0143 写成 1.4 × 10⁻²（中间是不换行的空格），0 写成 0。"""
    if not (_num(x) and x >= 0 and math.isfinite(x)):
        raise ValueError(f'a non-negative finite number, got {_js(x)}')
    if x == 0:
        return '0'
    mant, e = f'{x:.1e}'.split('e')
    e = int(e)
    return mant if e == 0 else f'{mant}\u00a0×\u00a010{str(e).translate(_SUP)}'


def figure_readouts(method, kappa, lr, bc):
    """OptPathExplorer 的读数：和 src/lib/opt-path.ts 的 opReadouts 一样。"""
    r = figure_loss_ratios(method, kappa, lr, bc)
    below = np.flatnonzero(r < 0.01)
    p = figure_path(method, kappa, lr, bc)
    dx = abs(p[1, 0] - p[0, 0])
    return {
        'name': METHODS[int(method)],
        'key': KEYS[int(method)],
        'ratio': figure_sci(float(r[STEPS])),
        'first': int(below[0]) if below.size else None,
        'sgd': figure_sci(float(figure_loss_ratios(0, kappa, lr, bc)[STEPS])),
        'dx': f'{dx:.3f}',
        'dy': f'{abs(p[1, 1] - p[0, 1]):.3f}',
        'times': f'{dx / lr:.2f}' if method == 2 else None,
    }
