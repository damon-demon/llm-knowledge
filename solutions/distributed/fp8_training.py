"""FP8 训练（fp8-training 的解法）：块缩放的 FP8 E4M3 量化、矩阵乘和 delayed scaling，NumPy，CPU 上算。

e4m3 自己按网格就近舍入（恰在中间取尾数偶的一边，超过 448 截到 448），不经过 torch 的 float8 类型，float64 的输入也是精确的一次舍入。
quant_fp8 按四种粒度逐块量化：逐张量（整个矩阵一个 scale）、1×128（每个 token 每 128 个通道一个，DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的）、
128×128（DeepSeek-V3 给权重的）和微缩放 1×32（MXFP8，scale 照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，2^−127 到 2^127）；
前三种的 scale γ = amax/448，一块全是 0、或 amax/448 下溢成 0 时取 1；γ 用 64 位浮点算（实际的 FP32 scale 不在这里模拟）。矩阵的边上不够一块的地方块小一些。
fp8_matmul 是 Y = XW：X 按 1×128、W 按 128×128 量化，沿内维每 128 个一段，段内的乘加精确算，乘上两边的 scale 再加进 FP32 的累加器
（本页的模型：Tensor Core 段内只有约 14 位的累加没有模拟）。delayed_scales 是 delayed scaling：第 t 步用前 window 步的 amax 的最大值。
FIG_* 和 figure_* 是图的孪生，和 src/lib/fp8-scaling.ts、tests/unit/fp8-scaling.test.tsx 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算（np.True_ 不是 numbers.Real，也不算）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/fp8-scaling.ts 的一样"""
    if isinstance(x, bool):
        return 'true' if x else 'false'
    if isinstance(x, str):
        return x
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


GRANS = ('tensor', 'tile', 'block', 'mx')


def _check_gran(g):
    if not (isinstance(g, str) and g in GRANS):
        raise ValueError(f'the granularity is tensor, tile, block or mx, got {_js(g)}')


def _check_amax(amax):
    if not (_num(amax) and math.isfinite(amax) and amax >= 0):
        raise ValueError(f'amax must be a finite number >= 0, got {_js(amax)}')


def _check_matrix(name, x):
    """一个不小于 1 × 1 的二维数组，每个值都是有限的实数；返回 float64 的数组（不改调用者的）"""
    a = np.asarray(x)
    if not (a.ndim == 2 and a.shape[0] > 0 and a.shape[1] > 0) or a.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a 2-D array of real numbers with at least one row and one column, got shape {a.shape}')
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite, got {_js(float(a[~np.isfinite(a)][0]))}')
    return a


def _check_shape(g, rows, cols):
    _check_gran(g)
    if not (_int(rows) and rows > 0 and _int(cols) and cols > 0):
        raise ValueError(f'the shape must be positive integers, got {_js(rows)} × {_js(cols)}')


def _check_inner(x, w):
    x, w = _check_matrix('x', x), _check_matrix('w', w)
    if x.shape[1] != w.shape[0]:
        raise ValueError(f'the inner dimensions must match, got {x.shape[0]} × {x.shape[1]} and {w.shape[0]} × {w.shape[1]}')
    return x, w


def _check_history(amaxes, window):
    if not (_int(window) and window > 0):
        raise ValueError(f'the history length must be a positive integer, got {_js(window)}')
    amaxes = list(amaxes)
    if not amaxes:
        raise ValueError('at least one step, got 0')
    for a in amaxes:
        _check_amax(a)
    return [float(a) for a in amaxes]


# @region:main
E4M3_MAX = 448.0  # E4M3 最大的有限值（E5M2 是 57344）


def e4m3(v):
    # @step:1 就近舍入到 FP8 E4M3 的网格，恰在中间取尾数偶的一边，超过 448 截到 448；[2^e, 2^(e+1)) 里间隔 2^(e−3)，比 2^−6 小的次正规数间隔 2^−9
    v = np.asarray(v, dtype=np.float64)
    a = np.abs(v)
    e = np.frexp(a)[1] - 1                     # a 在 [2^e, 2^(e+1)) 里
    step = np.ldexp(1.0, np.maximum(e, -6) - 3)
    return np.copysign(np.minimum(np.round(a / step) * step, E4M3_MAX), v)


def block_shape(g, rows, cols):
    # @step:2 每种粒度一块的形状（行是 token，列是通道），逐张量是整个矩阵，1×128 是一个 token 的 128 个通道，128×128 给权重，微缩放 1×32
    _check_shape(g, rows, cols)
    return {
        'tensor': (rows, cols),  # @hl:tensor
        'tile': (1, 128),  # @hl:tile
        'block': (128, 128),  # @hl:block
        'mx': (1, 32),  # @hl:mx
    }[g]


def scale_of(amax):
    # @step:3 前三种粒度的 scale γ = amax/448，让这块最大的值落到 448；微缩放把 amax/448 向上取到 2 的幂（2506.08027 v2 附录 A.1），存 8 位的指数
    _check_amax(amax)
    s = amax / E4M3_MAX
    return s if s > 0 else 1.0     # 全是 0 的块随便取，量化完还是 0；amax 不超过 224 × 2^−1074 时 amax/448 下溢成 0，也取 1，免得除以 0


def mx_scale(amax):
    _check_amax(amax)
    d = amax / E4M3_MAX
    if d == 0:
        return 2.0 ** -127
    m, e = math.frexp(d)                       # d = m·2^e，m 在 [0.5, 1)
    if m == 0.5:                               # d 恰好是 2 的幂时就取它自己
        e -= 1
    # ⚠️ 向上取，这块最大的值除以 scale 以后不超过 448；向下取（2310.10537 v3 的算法 1）时可能超过 448，被截掉
    return 2.0 ** min(127, max(-127, e))


def quant_fp8(x, g):
    # @step:4 逐块求 amax、算 scale，x/scale 舍入到 E4M3；返回网格上的值 q 和每块的 scale，x̂ = scale·q。矩阵的边上不够一块的地方块小一些
    x = _check_matrix('x', x)
    rows, cols = x.shape
    br, bc = block_shape(g, rows, cols)
    q = np.empty_like(x)
    scales = np.empty((-(-rows // br), -(-cols // bc)))
    for bi, i in enumerate(range(0, rows, br)):
        for bj, j in enumerate(range(0, cols, bc)):
            blk = x[i:i + br, j:j + bc]
            amax = np.abs(blk).max()
            s = mx_scale(amax) if g == 'mx' else scale_of(amax)
            scales[bi, bj] = s
            q[i:i + br, j:j + bc] = e4m3(blk / s)
    return q, scales


def dequant(q, scales, g):
    br, bc = block_shape(g, *q.shape)
    return q * np.repeat(np.repeat(scales, br, 0), bc, 1)[:q.shape[0], :q.shape[1]]


def fp8_matmul(x, w):
    # @step:5 Y = XW，X 按 1×128、W 按 128×128 量化；沿内维每 128 个一段，段内是网格值的乘加，乘上 X 和 W 两边的 scale，再加进 FP32 的累加器
    x, w = _check_inner(x, w)
    qx, sx = quant_fp8(x, 'tile')
    qw, sw = quant_fp8(w, 'block')
    acc = np.zeros((x.shape[0], w.shape[1]), dtype=np.float32)
    for c in range(sx.shape[1]):  # 内维的第 c 段：X 的第 c 列、W 的第 c 行 scale
        # 💡 网格值是 2^−9 的整数倍、绝对值不超过 448，128 个乘积的和是 2^−18 的整数倍、小于 2^25，float64 存得下，怎么加都精确
        part = qx[:, 128 * c:128 * (c + 1)] @ qw[128 * c:128 * (c + 1)]
        scale = np.outer(sx[:, c], np.repeat(sw[c], 128)[:w.shape[1]])
        acc += (part * scale).astype(np.float32)
    return acc


def delayed_scales(amaxes, window):
    # @step:6 delayed scaling 第 t 步的 scale 用前 window 步（不含这一步）amax 的最大值，这一步的 amax 用完才记进历史；第 0 步没有历史，用它自己的
    amaxes = _check_history(amaxes, window)
    out = []
    for t, a in enumerate(amaxes):
        out.append(scale_of(max(amaxes[max(0, t - window):t] or [a])))
    return out


def current_scales(amaxes):
    # 每一步用这一步自己的 amax（DeepSeek-V3 的 online quantization，TE 的 current scaling）
    return [scale_of(a) for a in amaxes]
# @endregion


# ---- 图的孪生（src/lib/fp8-scaling.ts）----
FIG_T = 256
FIG_C = 256
FIG_SEED = 1
FIG_OUT = 20
FIG_FS = (1, 10, 100, 1000, 10000, 100000)
FIG_INIT = 3
FIG_SCALE_BITS = {'tensor': 32, 'tile': 32, 'block': 32, 'mx': 8}
_MASK = 0xFFFFFFFF


def _mulberry32(seed):
    """和 src/lib/mulberry32.ts 逐位相同（solutions/rl-basics/mulberry32.py 的同一个算法；测试按文件路径载入那份对照）"""
    state = seed & _MASK

    def next_float():
        nonlocal state
        state = (state + 0x6D2B79F5) & _MASK
        t = ((state ^ (state >> 15)) * (state | 1)) & _MASK
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & _MASK)) & _MASK) ^ t
        return ((t ^ (t >> 14)) & _MASK) / 4294967296

    return next_float


def _check_i(i):
    if not (_int(i) and 0 <= i < len(FIG_FS)):
        raise ValueError(f'the setting is an integer from 0 to {len(FIG_FS) - 1}, got {_js(i)}')


_BASE = []


def figure_base():
    """没乘倍数的 X（256 × 256）：每个值是 mulberry32（种子 1）的四个均匀数之和减 2，按行一个一个取（算一次存起来，返回副本）"""
    if not _BASE:
        r = _mulberry32(FIG_SEED)
        _BASE.append(np.array([r() + r() + r() + r() - 2 for _ in range(FIG_T * FIG_C)]).reshape(FIG_T, FIG_C))
    return _BASE[0].copy()


def figure_matrix(i):
    """第 i 档的 X：第 20 个通道（列）乘上 FIG_FS[i]"""
    _check_i(i)
    x = figure_base()
    x[:, FIG_OUT] *= FIG_FS[i]
    return x


_STATS = {}


def figure_stats(i):
    """第 i 档四种粒度的读数：离群通道以外 65,280 个值的平均相对误差（按行、行内按列一个一个加，和 TypeScript 的次序一样）、变成 0 的个数、scale 的个数"""
    x = figure_matrix(i)
    if i in _STATS:
        return _STATS[i]
    keep = np.ones(x.shape, dtype=bool)
    keep[:, FIG_OUT] = False
    amax = float(np.abs(x).max())
    by = {}
    for g in GRANS:
        q, scales = quant_fp8(x, g)
        xh = dequant(q, scales, g)
        total = 0.0
        for r in (np.abs(xh - x) / np.abs(x))[keep].tolist():
            total += r
        n = int(keep.sum())
        by[g] = {'err': total / n, 'zero': int((xh[keep] == 0).sum()), 'scales': int(scales.size)}
    _STATS[i] = {'n': n, 'amax': amax, 'gamma': scale_of(amax), 'by': by}
    return _STATS[i]


def _prec3(x):
    """JavaScript 的 x.toPrecision(3)（只用在不写成指数的范围里）：按 x 精确的十进制值舍入，恰在中间时取大的一边"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:                       # 舍入进了一位，比如 9.995 → 10.0
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_pct(r):
    """三位有效数字的百分数；只收 [1e-8, 1]"""
    if not (_num(r) and 1e-8 <= r <= 1):
        raise ValueError(f'a ratio in [1e-8, 1], got {_js(r)}')
    return _prec3(100 * r) + '%'


def figure_p3(x):
    """三位有效数字；只收 [1e-6, 999.5)"""
    if not (_num(x) and 1e-6 <= x < 999.5):
        raise ValueError(f'a number in [1e-6, 999.5), got {_js(x)}')
    return _prec3(x)


def figure_int(n):
    """非负整数，每三位一个逗号；只收 2^53 − 1 以内的（JavaScript 的 safe integer）"""
    if not (_int(n) and 0 <= n <= 2 ** 53 - 1):
        raise ValueError(f'a non-negative safe integer, got {_js(n)}')
    return f'{int(n):,}'


def figure_frac(num, den):
    """约分后的分数（分母是 1 时只写分子）"""
    if not (_int(num) and num >= 0):
        raise ValueError(f'the numerator is a non-negative integer, got {_js(num)}')
    if not (_int(den) and den > 0):
        raise ValueError(f'the denominator is a positive integer, got {_js(den)}')
    g = math.gcd(int(num), int(den))
    return str(int(num) // g) if int(den) // g == 1 else f'{int(num) // g}/{int(den) // g}'


def figure_readouts(i):
    """第 i 档的读数，和 f8Readouts 的一样：倍数、参与平均的个数、逐张量的 γ，每种粒度的误差、变成 0 的个数和比例、scale 的个数、每个值摊的 scale 位数"""
    st = figure_stats(i)
    by = {}
    for g in GRANS:
        s = st['by'][g]
        by[g] = {
            'err': figure_pct(s['err']),
            'zero': figure_int(s['zero']),
            'share': figure_pct(s['zero'] / st['n']),
            'scales': figure_int(s['scales']),
            'bits': figure_frac(s['scales'] * FIG_SCALE_BITS[g], FIG_T * FIG_C),
        }
    return {'f': figure_int(FIG_FS[i]), 'n': figure_int(st['n']), 'gamma': figure_p3(st['gamma']), 'by': by}
