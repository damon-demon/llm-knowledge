"""超参怎样随规模迁移（hyperparameter-transfer 的解法，本页可选，没有手撕题）：μP 和 CompleteP 的倍数、AdamW 的比例和坐标检查，NumPy。

rules 照本页「图示」一节的表：标准参数化和 μP 照 2203.03466 v2 的表 8（标准参数化是表里括号中的那一种），CompleteP 照 2505.01618 v4 表 1 里 α = 1 的一列；
每一项是相对基准模型（宽 d_0、深 L_0；m_w = m_L = 1 时三种参数化一样）的倍数。depth_scaling 是 2505.01618 v4 表 1 里一般的 α（0.5 到 1）。
timescale_ratio、weight_decay_for 是 2505.13738 v2 式 (2) 的比例 B/(ηλD)，power_lines_ratio 是它图 1 拟合的最优比例 1.084 (D/N)^−0.527，
deepseek_optimum 是 2401.02954 v1 式 (1) 的最优学习率和 batch（batch 按 token 数）。
coord_check 是坐标检查（示意，固定种子）：一个三层的 MLP 按 rules 初始化、按 rules 给每层的 Adam 学习率，走几步以后看中间那个 d × d 矩阵的输出（ReLU 之前）和模型的输出变了多少。
"""
import decimal
import math
import numbers

import numpy as np

PARAMS = ('sp', 'mup', 'completep')
WIDTHS = (64, 128, 256, 512, 1024)
D_IN, D_OUT, N_SAMPLES = 16, 4, 8  # 坐标检查的输入维数、输出维数、样本数（本页的取法）
ADAM = (0.9, 0.999, 1e-8)  # β₁、β₂、ε，和 `torch` 2.12.0、2.15.0 的 torch.optim.Adam 的默认值一样


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），和本站别的解法的错误信息一样"""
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


def _check_pos(name, v):
    if not (_num(v) and math.isfinite(v) and v > 0):
        raise ValueError(f'{name} must be a positive finite number, got {_js(v)}')


def _check_int(name, v, low):
    if not (_num(v) and math.isfinite(v) and v == int(v) and v >= low):
        raise ValueError(f'{name} must be an integer of at least {low}, got {_js(v)}')


def _check_param(param):
    if not (isinstance(param, str) and param in PARAMS):
        raise ValueError(f"the parameterization is 'sp', 'mup' or 'completep', got {param!r}")


def _check_alpha(alpha):
    if not (_num(alpha) and math.isfinite(alpha) and 0.5 <= alpha <= 1):
        raise ValueError(f'alpha must be in [0.5, 1], got {_js(alpha)}')


def _rms(X):
    return math.sqrt(float(np.mean(X * X)))


def _forward(X, W, mult):
    h1 = X @ W[0].T
    a1 = np.maximum(h1, 0)
    h2 = a1 @ W[1].T
    a2 = np.maximum(h2, 0)
    return h1, a1, h2, a2, mult * (a2 @ W[2].T)


def _grads(X, Y, W, mult):
    """loss = mean((f − Y)²)/2 对三个矩阵的梯度"""
    h1, a1, h2, a2, f = _forward(X, W, mult)
    df = (f - Y) / Y.size
    dh2 = mult * (df @ W[2]) * (h2 > 0)
    dh1 = (dh2 @ W[1]) * (h1 > 0)
    return [dh1.T @ X, dh2.T @ a1, mult * (df.T @ a2)]


# @region:main
def depth_scaling(m_L, alpha):
    # @step:1 2505.01618 表 1 的深度规则，残差分支乘 m_L^(−α)，隐藏层的 Adam 学习率乘 m_L^(α−1)
    _check_pos('m_L', m_L)
    _check_alpha(alpha)
    return m_L ** -alpha, m_L ** (alpha - 1)


def rules(param, m_w, m_L=1.0):
    # @step:2 三种参数化都一样的部分，隐藏层的初始化方差按 1/fan-in，嵌入和输出层的 Adam 学习率不变（表 8 的写法）
    _check_param(param)
    _check_pos('m_w', m_w)
    _check_pos('m_L', m_L)
    r = {'hidden_init_var': 1 / m_w, 'embedding_init_var': 1.0,
         'embedding_lr': 1.0, 'output_lr': 1.0}
    if param == 'sp':
        # @step:3 标准参数化的学习率都不变，输出层不乘，初始化方差也按 1/fan-in
        r.update(hidden_lr=1.0, output_init_var=1 / m_w, output_mult=1.0, residual=1.0)
        return r
    # @step:4 μP 给隐藏层的 Adam 学习率乘 1/m_w，输出层乘 1/m_w、初始化方差不变
    # ⚠️ 表 3 是等价的另一种写法，输出层不乘，初始化方差 1/m_w²，Adam 学习率 1/m_w
    r.update(hidden_lr=1 / m_w, output_init_var=1.0, output_mult=1 / m_w, residual=1.0)
    if param == 'completep':
        # @step:5 CompleteP 是 α = 1，残差分支乘 1/m_L，隐藏层的学习率不随深度变
        res, lr = depth_scaling(m_L, 1.0)
        r.update(residual=res, hidden_lr=r['hidden_lr'] * lr)
    return r


def weight_decay_for(ratio, B, eta, D):
    # @step:6 AdamW 的比例 B/(ηλD) 定了，λ 就定了，和 B 成正比，和 η、D 成反比
    for name, v in (('ratio', ratio), ('B', B), ('eta', eta), ('D', D)):
        _check_pos(name, v)
    # 💡 学习率按 μP 乘上 1/m_w 时，比例不变就要 λ 乘上 m_w
    lam = B / (eta * ratio * D)
    return lam


def coord_check(param, widths=WIDTHS, steps=3, lr=1e-2, seed=0, base=64):
    # @step:7 坐标检查，每个宽度用同一个种子，按 rules 初始化三层 MLP、给每层的 Adam 学习率
    _check_param(param)
    widths = list(widths)
    if not widths:
        raise ValueError('at least one width')
    for d in widths:
        _check_int('a width', d, 1)
    _check_int('steps', steps, 1)
    _check_pos('lr', lr)
    _check_int('seed', seed, 0)
    _check_int('base', base, 1)
    b1, b2, eps = ADAM
    out = []
    for d in widths:
        d = int(d)
        r = rules(param, d / base)
        rng = np.random.default_rng(int(seed))
        X = rng.standard_normal((N_SAMPLES, D_IN))
        Y = rng.standard_normal((N_SAMPLES, D_OUT))
        W = [rng.standard_normal((d, D_IN)) * math.sqrt(r['embedding_init_var'] / D_IN),
             rng.standard_normal((d, d)) * math.sqrt(r['hidden_init_var'] / base),
             rng.standard_normal((D_OUT, d)) * math.sqrt(r['output_init_var'] / base)]
        lrs = [lr * r['embedding_lr'], lr * r['hidden_lr'], lr * r['output_lr']]
        mult = r['output_mult']
        _, _, h0, _, f0 = _forward(X, W, mult)
        M = [np.zeros_like(w) for w in W]
        V = [np.zeros_like(w) for w in W]
        for t in range(1, int(steps) + 1):
            for i, g in enumerate(_grads(X, Y, W, mult)):
                M[i] = b1 * M[i] + (1 - b1) * g
                V[i] = b2 * V[i] + (1 - b2) * g * g
                step = (M[i] / (1 - b1 ** t)) / (np.sqrt(V[i] / (1 - b2 ** t)) + eps)
                W[i] = W[i] - lrs[i] * step
        # @step:8 中间那个 d × d 矩阵的输出（ReLU 之前）和模型的输出各变了多少（均方根）
        _, _, h, _, f = _forward(X, W, mult)
        out.append((_rms(h - h0), _rms(f - f0)))
    return np.array(out)
# @endregion


def adam_lrs(eta0, param, m_w, m_L=1.0):
    """基准模型的学习率 eta0 搬到宽 m_w 倍、深 m_L 倍时，嵌入、隐藏层、输出层各自的 Adam 学习率"""
    _check_pos('eta0', eta0)
    r = rules(param, m_w, m_L)
    return {k: eta0 * r[f'{k}_lr'] for k in ('embedding', 'hidden', 'output')}


def timescale_ratio(B, eta, lam, D):
    """AdamW 的时间尺度 1/(ηλ) 步占总步数 D/B 的比例（2505.13738 v2 式 (2) 记作 τ）"""
    for name, v in (('B', B), ('eta', eta), ('lam', lam), ('D', D)):
        _check_pos(name, v)
    return B / (eta * lam * D)


def power_lines_ratio(tpp):
    """2505.13738 v2 图 1 拟合的最优比例，tpp = D/N 是每个参数的 token 数"""
    _check_pos('tpp', tpp)
    return 1.084 * tpp ** -0.527


def deepseek_optimum(C):
    """2401.02954 v1 式 (1)：算力 C（FLOPs）下拟合的最优学习率和 batch（token 数）"""
    _check_pos('C', C)
    return 0.3118 * C ** -0.1250, 0.2920 * C ** 0.3271


def deepseek_flops_per_token(n_layer, d_model, l_seq):
    """2401.02954 v1 式 (2) 的不算嵌入的每 token 浮点运算 M = 72 n_layer d_model² + 12 n_layer d_model l_seq"""
    for name, v in (('n_layer', n_layer), ('d_model', d_model), ('l_seq', l_seq)):
        _check_int(name, v, 1)
    return 72 * n_layer * d_model ** 2 + 12 * n_layer * d_model * l_seq
