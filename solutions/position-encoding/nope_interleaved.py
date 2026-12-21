"""不加位置编码的层（nope-interleaved 的代码，没有对应的手撕题）：Llama 4（照 `transformers` v5.27.1 的配置）的层怎样交错、因果 mask 下均匀注意力给出的位置信号、Llama 4 的温度、SSMax 和 SWAN-GPT 的放大、目标 key 被摊薄的权重（NumPy）。

图的 TypeScript 孪生是 src/lib/nope.ts，figure_readouts 和它的 npReadouts 逐个对上。
"""
import math

import numpy as np

LAYERS, INTERVAL, M, GAP = 48, 4, 64, 9.0  # 图的设定：Llama 4 Scout 的 48 层（照 `transformers` v5.27.1 的配置）、每 4 层一层不加位置编码、64 个位置、目标的 logit 高 9
FLOOR, ATTN_SCALE = 8192, 0.1  # Llama 4 的温度（照 `transformers` v5.27.1 的配置）
KS = tuple(range(10, 25))  # 右边的横轴 T = 2^10 到 2^24
TEMPS = ('不调', 'Llama 4')
KEYS = ('plain', 'llama4')


def _check_positions(p):
    p = np.asarray(p)
    if not np.issubdtype(p.dtype, np.integer) or (p.size and p.min() < 0):
        raise ValueError('positions must be non-negative integers')
    return p


def _js(x):
    """标量按 TypeScript 的写法打印（NaN、Infinity、9 而不是 9.0），错误信息和 src/lib/nope.ts 的一样；数组照常打印"""
    x = np.asarray(x)
    if x.ndim:
        return str(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    return str(int(x)) if x == int(x) else repr(x)


def _check_gap_scale(gap, scale):
    g, s = np.asarray(gap, dtype=float), np.asarray(scale, dtype=float)
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(s)) and np.all(s > 0)):
        raise ValueError(f'the gap must be finite and the scale positive, got {_js(gap)} and {_js(scale)}')


# @region:main
def nope_layers(n_layers, interval):
    # @step:1 第 layer 层（从 0 数）在 (layer + 1) 是 interval 的倍数时不加位置编码，其余的层用 RoPE
    ok = all(isinstance(v, int) and v >= 1 for v in (n_layers, interval))
    if not ok:
        raise ValueError(f'need two positive integers, got {n_layers} and {interval}')
    return (np.arange(n_layers) + 1) % interval == 0  # @hl:layers


def uniform_output(T):
    # @step:2 内容分数都一样，只有位置 0 的 <bos> 的 value 是 1，因果 mask 下位置 m 均匀地看 m + 1 个 key
    if not (isinstance(T, int) and T >= 1):
        raise ValueError(f'T must be a positive integer, got {T}')
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    # ⚠️ 对角线也要看：位置 m 看的是 0 到 m，一共 m + 1 个，不是 m 个
    scores = np.where(j <= i, 0.0, -np.inf)
    w = np.exp(scores - scores.max(axis=1, keepdims=True))
    w = w / w.sum(axis=1, keepdims=True)
    v = np.zeros(T)
    v[0] = 1.0
    return w @ v  # @hl:uniform


def llama4_scale(positions, floor_scale=FLOOR, attn_scale=ATTN_SCALE):
    # @step:3 Llama 4 给不加位置编码的层里位置 p 的 query 乘上 1 + 0.1·ln(1 + ⌊(p + 1)/8192⌋)，每 8192 个位置跳一级
    p = _check_positions(positions)
    return 1.0 + attn_scale * np.log1p(np.floor((p + 1) / floor_scale))  # @hl:llama4


def ssmax(z, s):
    # @step:4 SSMax 把 softmax 的底换成 T^s，相当于 logit 乘上 s·ln T，T 是这一行实际的 key 数
    z = np.asarray(z, dtype=float)
    T = z.shape[-1]
    y = s * math.log(T) * z
    e = np.exp(y - y.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def swan_scale(p, a=362.0):
    # @step:5 SWAN-GPT 拟合出的放大 log_a(a + p)，p 是位置，p = 0 时是 1，不会小于 1
    p = _check_positions(p)
    return np.log(a + p) / math.log(a)


def target_weight(T, gap, scale=1.0):
    # @step:6 T 个 key 里一个目标的 logit 比其余 T − 1 个高 gap，logit 乘上 scale 以后它分到的权重
    T = np.asarray(T)
    if not np.issubdtype(T.dtype, np.integer) or (T.size and T.min() < 1):
        raise ValueError('the number of keys must be positive integers')
    _check_gap_scale(gap, scale)  # 差要有限，缩放要有限且为正
    return 1.0 / (1.0 + (T - 1) * np.exp(-scale * gap))  # @hl:plain
# @endregion


def figure_curve(temp):
    """右边的曲线：T = 2^10 到 2^24 时目标的权重；Llama 4 那一档在不加位置编码的层里按最后一个 query 的位置 p = T − 1 乘上温度。"""
    if temp not in (0, 1):
        raise ValueError(f'the temperature switch is 0 or 1, got {temp}')
    T = np.array([2 ** k for k in KS])
    scale = llama4_scale(T - 1) if temp else 1.0
    return target_weight(T, GAP, scale)


def figure_readouts(temp, m):
    """NopeExplorer 的读数：和 src/lib/nope.ts 的 npReadouts 一样。"""
    c = figure_curve(temp)
    if not (isinstance(m, int) and 0 <= m < M):
        raise ValueError(f'position {m} out of range')
    at = lambda k: c[KS.index(k)]
    return {
        'name': TEMPS[int(temp)],
        'key': KEYS[int(temp)],
        'm': m,
        'frac': f'1/{m + 1}',
        'w13': f'{at(13):.3f}',
        'w20': f'{at(20):.3f}',
        'w24': f'{at(24):.3f}',
        'scale20': f'{float(llama4_scale(2 ** 20 - 1)) if temp else 1.0:.3f}',
    }
