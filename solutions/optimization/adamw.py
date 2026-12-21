"""AdamW 和 Adam 加 L2 的一步（adamw-weight-decay 的手撕题）：照 `torch.optim.AdamW` 和 `torch.optim.Adam(weight_decay=...)`（2.12.0 和 2.15.0 的写法一样）的式子，NumPy。

图的 TypeScript 孪生是 src/lib/weight-decay.ts，figure_readouts 和它的 wdReadouts 逐个对上。
"""
import decimal
import math
import numbers

import numpy as np

STEPS, EVERY, R0, EREF, WINDOW = 10000, 100, 0.02, 1e-3, 1000  # 图的设定：训练 10000 步、每 100 步一个点、均方根从 0.02 起、「不乘学习率」的系数、最后 1000 步
ETAS = (2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3)
LAMS = (0.01, 0.03, 0.1, 0.3, 1)
MODES = ('乘学习率', '不乘学习率')


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、1e-8 而不是 1e-08），错误信息和 src/lib/weight-decay.ts 的一样"""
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


def _check_adam(t, beta1, beta2, eps):
    if not (_num(t) and math.isfinite(t) and t == int(t) and t >= 1):
        raise ValueError(f'the step t must be a positive integer, got {_js(t)}')
    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError(f'beta1 and beta2 must be in [0, 1), got {_js(beta1)} and {_js(beta2)}')
    if not (_num(eps) and eps >= 0 and math.isfinite(eps)):
        raise ValueError(f'eps must be a non-negative finite number, got {_js(eps)}')


def _check_wd(weight_decay):
    """一步里的 weight decay 可以是 0（不衰减的那一组参数）"""
    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):
        raise ValueError(f'the weight decay must be a non-negative finite number, got {_js(weight_decay)}')


def _check_lam(lam):
    """时间尺度和图里的 λ 要是正的（λ = 0 时 τ 是无穷大）"""
    if not (_num(lam) and lam > 0 and math.isfinite(lam)):
        raise ValueError(f'the weight decay must be a positive finite number, got {_js(lam)}')


def _check_decay(d):
    if not (_num(d) and 0 < d < 1):
        raise ValueError(f'the decay per step must be in (0, 1), got {_js(d)}')


def _check_steps(steps):
    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and steps >= 1):
        raise ValueError(f'the number of steps must be a positive integer, got {_js(steps)}')


# @region:main
def adamw_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,
               weight_decay=0.01, decoupled=True):
    # @step:1 两种 weight decay 都在 Adam 的矩更新之前
    _check_lr(lr)
    _check_adam(t, beta1, beta2, eps)
    _check_wd(weight_decay)
    g = np.asarray(g, dtype=float)
    if decoupled:
        # ⚠️ torch 2.12.0、2.15.0 乘了学习率；1711.05101 的算法 2 不乘
        theta = theta * (1 - lr * weight_decay)  # @hl:decay
    else:
        # 💡 L2 为什么不等于衰减？λθ 下面也被 √v̂ 除
        g = g + weight_decay * theta
    # @step:2 再走一步 Adam，和 torch.optim.Adam（2.12.0、2.15.0）一样
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)
    return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v


def param_groups(params, weight_decay):
    # @step:3 一维的参数（偏置、归一化层的增益）不衰减
    decay = [n for n, p in params.items() if np.ndim(p) >= 2]
    rest = [n for n, p in params.items() if np.ndim(p) < 2]
    return [{'params': decay, 'weight_decay': weight_decay},
            {'params': rest, 'weight_decay': 0.0}]


def timescale(lr, weight_decay, steps):
    # @step:4 每步乘 1 − ηλ，τ = 1/(ηλ) 步，再除以训练的步数
    _check_lr(lr)
    _check_lam(weight_decay)
    _check_steps(steps)
    tau = 1 / (lr * weight_decay)
    return tau, tau / steps  # @hl:tau


def equilibrium_rms(lr, decay):
    # @step:5 r² ← (1 − d)² r² + η² 的不动点，每个坐标
    _check_lr(lr)
    _check_decay(decay)
    return lr / math.sqrt(2 * decay - decay * decay)  # @hl:norm
# @endregion


def _check_mode(mode):
    if mode not in (0, 1) or isinstance(mode, (bool, np.bool_)):
        raise ValueError(f'the decay switch is 0 or 1, got {_js(mode)}')


def figure_decay(eta, lam, mode):
    """每步的衰减 d：mode 0 是 ηλ（torch 2.12.0、2.15.0 的写法），1 是 10⁻³λ，和 wdDecay 一样。"""
    _check_lr(eta)
    _check_lam(lam)
    _check_mode(mode)
    d = eta * lam if mode == 0 else EREF * lam
    _check_decay(d)
    return d


def figure_share(d):
    """回看 k 步（k = 0, 100, …, 10000）时这 k 步的更新占多少：1 − (1 − d)^k，逐步连乘，和 wdShare 一样。"""
    _check_decay(d)
    out, p = [0.0], 1.0
    for k in range(1, STEPS + 1):
        p *= 1 - d
        if k % EVERY == 0:
            out.append(1 - p)
    return np.array(out)


def figure_norm(eta, d):
    """每个坐标的均方根在第 0, 100, …, 10000 步的值：从 0.02 起 r² ← (1 − d)² r² + η²，和 wdNorm 一样。"""
    _check_lr(eta)
    _check_decay(d)
    r2, out = R0 * R0, [R0]
    for t in range(1, STEPS + 1):
        r2 = (1 - d) * (1 - d) * r2 + eta * eta
        if t % EVERY == 0:
            out.append(math.sqrt(r2))
    return np.array(out)


def figure_fix(x):
    """两位有效数字，和 wdFix 一样。"""
    if not (_num(x) and 0 < x < 10):
        raise ValueError(f'a norm in (0, 10), got {_js(x)}')
    if x < 0.01:
        return f'{x:.4f}'
    if x < 0.1:
        return f'{x:.3f}'
    if x < 1:
        return f'{x:.2f}'
    return f'{x:.1f}'


def figure_readouts(eta, lam, mode):
    """WeightDecayExplorer 的读数：和 src/lib/weight-decay.ts 的 wdReadouts 一样（τ 和平衡值用上面 region 里的 timescale、equilibrium_rms 算）。"""
    d = figure_decay(eta, lam, mode)
    share = figure_share(d)
    tau, ratio = timescale(eta if mode == 0 else EREF, lam, STEPS)
    return {
        'mode': MODES[int(mode)],
        'tau': f'{tau:.0f}',
        'ratio': f'{ratio:.2f}',
        'last': f'{100 * share[WINDOW // EVERY]:.1f}%',
        'init': f'{100 * (1 - share[STEPS // EVERY]):.1f}%',
        'end': figure_fix(float(figure_norm(eta, d)[STEPS // EVERY])),
        'eq': figure_fix(equilibrium_rms(eta, d)),
    }
