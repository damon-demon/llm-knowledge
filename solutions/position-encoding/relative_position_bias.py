"""相对位置与注意力偏置（relative-position-bias 的手撕）：ALiBi 的斜率（含不是 2 的幂的头数）和偏置矩阵、T5 的分桶、Shaw 的截断，和带偏置的因果 softmax 的权重（NumPy）。

图的 TypeScript 孪生是 src/lib/rel-bias.ts，figure_readouts 和它的 pbReadouts 逐个对上。
"""
import math

import numpy as np

T, H = 32, 8  # 图的设定：32 个位置、8 个头
METHODS = ('T5 分桶', 'ALiBi')
KEYS = ('t5', 'alibi')


def _pow2_slopes(n):
    start = 2.0 ** (-8.0 / n)
    return [start ** (k + 1) for k in range(n)]


# @region:main
def alibi_slopes(n_heads):
    # @step:1 头数是 2 的幂时，斜率是首项和公比都为 2^(−8/H) 的等比数列
    if not (isinstance(n_heads, int) and n_heads >= 1):
        raise ValueError(f'the number of heads must be a positive integer, got {n_heads}')
    if n_heads & (n_heads - 1) == 0:
        return np.array(_pow2_slopes(n_heads))  # @hl:slopes
    # @step:2 不是 2 的幂时先取不超过 H 的最大的 2 的幂 c 的 c 个斜率，再从 2c 个头的斜率里隔一个取一个，补够 H 个
    c = 2 ** math.floor(math.log2(n_heads))
    return np.array(_pow2_slopes(c) + _pow2_slopes(2 * c)[0::2][: n_heads - c])


def alibi_bias(T, slopes):
    # @step:3 第 h 个头给 query i、key j 加 −m_h·(i − j)，j > i 的位置被因果 mask 盖住
    if not (isinstance(T, int) and T >= 1):
        raise ValueError(f'the number of positions T must be a positive integer, got {T}')
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    dist = (i - j).astype(float)
    # ⚠️ 距离是 i − j ≥ 0，偏置是它乘上 −m_h：离得越远减得越多
    bias = -np.asarray(slopes, dtype=float)[:, None, None] * dist
    return np.where(j <= i, bias, -np.inf)  # @hl:alibi


def t5_bucket(rel, bidirectional, num_buckets=32, max_distance=128):
    # @step:4 rel = key 的位置 − query 的位置；双向时一半的桶给 rel > 0，单向时只看往回的距离
    rel = np.asarray(rel)
    if not np.issubdtype(rel.dtype, np.integer):
        raise ValueError(f'relative positions must be integers, got dtype {rel.dtype}')
    if not (isinstance(num_buckets, int) and num_buckets >= 4 and num_buckets % 4 == 0):
        raise ValueError('the number of buckets must be a positive multiple of 4, '
                         f'got {num_buckets}')
    out = np.zeros_like(rel)
    if bidirectional:
        num_buckets //= 2
        out = out + (rel > 0) * num_buckets
        n = np.abs(rel)
    else:
        n = np.maximum(-rel, 0)
    max_exact = num_buckets // 2
    if not max_distance > max_exact:
        raise ValueError(f'max_distance must be larger than {max_exact}, '
                         f'got {max_distance}')
    # @step:5 近处一个距离一个桶，远处按对数分桶，超过的都落进最后一个桶
    span = math.log(max_distance / max_exact)
    ratio = np.log(np.maximum(n, max_exact) / max_exact) / span
    large = max_exact + np.floor(ratio * (num_buckets - max_exact))
    large = np.minimum(large, num_buckets - 1).astype(n.dtype)
    return out + np.where(n < max_exact, n, large)  # @hl:t5


def shaw_index(rel, k):
    # @step:6 Shaw 等的相对位置表只有 2k + 1 行，距离超过 k 的截断成 ±k
    if not (isinstance(k, int) and k >= 1):
        raise ValueError(f'the clipping distance k must be a positive integer, got {k}')
    return np.clip(np.asarray(rel), -k, k) + k


def causal_weights(scores, bias):
    # @step:7 内容分数加上偏置再做 softmax，被 mask 的位置（−inf）权重是 0
    z = np.asarray(scores, dtype=float) + bias
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)  # @hl:weight
# @endregion


def first_distance(b):
    """decoder 的第 b 个桶里最近的距离（图的 T5 示意偏置用它），和 rel-bias.ts 的 t5FirstDistance 一样。"""
    if not (isinstance(b, int) and 0 <= b < 32):
        raise ValueError(f'bucket {b} out of range')
    n = 0
    while n < 128 and int(t5_bucket(-n, False)) < b:
        n += 1
    return n


def figure_bias_row(method, h):
    """最后一行（i = 31）的偏置，按距离 k = 0 到 31 排：ALiBi 精确，T5 取 −m_h 乘上这个桶里最近的距离（示意）。"""
    if method not in (0, 1):
        raise ValueError(f'the method switch is 0 or 1, got {method}')
    if not (isinstance(h, int) and 1 <= h <= H):
        raise ValueError(f'head {h} out of range 1 to {H}')
    mu = alibi_slopes(H)[h - 1]
    k = np.arange(T)
    dist = k if method == 1 else np.array([first_distance(int(b)) for b in t5_bucket(-k, False)])
    return -mu * dist


def figure_readouts(method, h):
    """RelBiasExplorer 的读数：和 src/lib/rel-bias.ts 的 pbReadouts 一样。"""
    w = causal_weights(np.zeros(T), figure_bias_row(method, h))
    half = int(np.searchsorted(np.cumsum(w), 0.5))
    mu = alibi_slopes(H)[h - 1]
    return {
        'name': METHODS[int(method)],
        'key': KEYS[int(method)],
        'h': h,
        'slope': f'1/{round(1 / mu)}',
        'far': f'−{T - 1}/{round(1 / mu)}',
        'w0': f'{w[0]:.3f}',
        'w31': f'{w[-1]:.3f}',
        'half': half,
        'wide': len(set(t5_bucket(-np.arange(16, 32), False).tolist())),
    }
