"""绝对位置编码（absolute-position 的手撕）：sinusoidal 位置编码、平移矩阵 M_Δ、两个位置的余弦（投影前和投影后）、查可学习的位置表（NumPy）。

图的 TypeScript 孪生是 src/lib/abs-position.ts，figure_readouts 和它的 apReadouts 逐个对上。
"""
import math

import numpy as np

from mulberry32 import mulberry32

D, BASE, ROWS, DELTAS = 32, 10000.0, 32, 64  # 图的设定：嵌入 32 维（16 对）、base 10⁴、热图 32 行、曲线 64 个偏移
SEED, EPS = 2, 0.2  # 随机投影：W = I + ε(2u − 1)，u 来自 mulberry32(2)
PROJ_NAMES = ('不投影', '随机投影')
KEYS = ('dot', 'proj')


def _check_d(d):
    if not (isinstance(d, int) and d >= 2 and d % 2 == 0):
        raise ValueError(f'd must be a positive even integer, got {d}')


def _check_base(base):
    if not base > 1:
        raise ValueError(f'the base b must be greater than 1, got {base}')


def _check_pos(m):
    if not (isinstance(m, int) and m >= 0):
        raise ValueError(f'the position must be a non-negative integer, got {m}')


def _js(x):
    """标量按 TypeScript 的写法打印（NaN、Infinity），错误信息和 src/lib/abs-position.ts 的一样"""
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    return str(int(x)) if x == int(x) else repr(x)


# @region:main
def sinusoidal(T, d, base=10000.0):
    # @step:1 第 i 对的角频率 ω_i = base^(−2i/d)，位置 0 到 T − 1 各转 m·ω_i
    if not (isinstance(T, int) and T >= 1):
        raise ValueError(f'the number of positions T must be a positive integer, got {T}')
    _check_d(d)
    _check_base(base)
    omega = base ** (-np.arange(0, d, 2) / d)
    angle = np.arange(T)[:, None] * omega[None, :]
    # @step:2 第 2i 维放 sin，第 2i + 1 维放 cos，一对挨着一对
    pe = np.empty((T, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe  # @hl:pe


def offset_matrix(delta, d, base=10000.0):
    # @step:3 每一对一个 2×2 的块，PE_{m+Δ} = M_Δ PE_m，只看 Δ、不看 m
    _check_d(d)
    _check_base(base)
    omega = base ** (-2 * np.arange(d // 2) / d)
    c, s = np.cos(delta * omega), np.sin(delta * omega)
    M = np.zeros((d, d))
    # 💡 sin(a + b) = cos b·sin a + sin b·cos a，cos(a + b) = −sin b·sin a + cos b·cos a
    M[0::2, 0::2] = np.diag(c)
    M[0::2, 1::2] = np.diag(s)
    M[1::2, 0::2] = np.diag(-s)
    M[1::2, 1::2] = np.diag(c)
    return M


def pe_cosine(m, n, d, base=10000.0):
    # @step:4 两个位置编码本身的余弦，等于 cos((m − n)·ω_i) 对 d/2 对的平均
    _check_pos(m)
    _check_pos(n)
    pe = sinusoidal(max(m, n) + 1, d, base)
    return pe[m] @ pe[n] / (np.linalg.norm(pe[m]) * np.linalg.norm(pe[n]))  # @hl:dot


def projected_cosine(m, n, wq, wk, d, base=10000.0):
    # @step:5 位置加在输入上、先过 W_Q 和 W_K 再算余弦，一般就和 m 有关了
    _check_pos(m)
    _check_pos(n)
    pe = sinusoidal(max(m, n) + 1, d, base)
    q, k = wq @ pe[m], wk @ pe[n]
    return q @ k / (np.linalg.norm(q) * np.linalg.norm(k))  # @hl:proj


def learned_lookup(table, positions):
    # @step:6 可学习的位置表有 L 行，表外的位置没有参数
    positions = np.asarray(positions)
    if positions.size and not np.issubdtype(positions.dtype, np.integer):
        raise ValueError(f'positions must be integers, got dtype {positions.dtype}')
    L = table.shape[0]
    lo, hi = (positions.min(), positions.max()) if positions.size else (0, 0)
    # ⚠️ 不能裁到 L − 1 了事：那样位置 L、L + 1 …… 读到的全是同一行
    if lo < 0 or hi >= L:
        raise IndexError(f'positions must be in [0, {L - 1}], got {lo} to {hi}')
    return table[positions.astype(int)]
# @endregion


def projections(d=D, seed=SEED, eps=EPS):
    """W_Q、W_K = I + ε(2u − 1)，u 依次取自 mulberry32(seed)，先填 W_Q 再填 W_K，都按行；和 abs-position.ts 的 apProjections 一样。"""
    _check_d(d)
    if not (eps >= 0 and math.isfinite(eps)):
        raise ValueError(f'the perturbation size must be a non-negative finite number, got {_js(eps)}')
    rand = mulberry32(seed)

    def mat():
        return np.eye(d) + eps * np.array([[2 * rand() - 1 for _ in range(d)] for _ in range(d)])

    wq = mat()
    wk = mat()
    return wq, wk


def figure_curve(proj, m):
    """AbsPosExplorer 的曲线（d = 32、b = 10⁴）：Δ = 0 到 63 上 q_m 和 k_{m+Δ} 的余弦，和 apCurve 一样。"""
    if proj not in (0, 1):
        raise ValueError(f'the projection switch is 0 or 1, got {proj}')
    if not (isinstance(m, int) and 0 <= m < ROWS):
        raise ValueError(f'position {m} out of range')
    if proj == 0:
        return [pe_cosine(m, m + k, D, BASE) for k in range(DELTAS)]
    wq, wk = projections()
    return [projected_cosine(m, m + k, wq, wk, D, BASE) for k in range(DELTAS)]


def figure_readouts(proj, m):
    """AbsPosExplorer 的读数：和 src/lib/abs-position.ts 的 apReadouts 一样（三位小数写成字符串）。"""
    c = figure_curve(proj, m)
    ref = figure_curve(proj, 0)
    top = int(np.argmax(c))
    gap = max(abs(x - y) for x, y in zip(c, ref))
    sq = float(np.sum(sinusoidal(m + 1, D, BASE)[m] ** 2))
    return {'name': PROJ_NAMES[int(proj)], 'key': KEYS[int(proj)], 'm': m, 'c0': f'{c[0]:.3f}', 'top': top, 'gap': f'{gap:.3f}', 'sq': f'{sq:.3f}'}
