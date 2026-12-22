"""优化器状态的显存（optimizer-memory 的解法，本页可选，没有手撕题）：按块量化、BF16 的舍入和 GaLore 的状态数，NumPy。

blockwise_quantize 照 2110.02861 v2 第 2.1 节的按块量化（每块一个缩放 s_b = max|x_b|，论文记成 N_b），但用线性的 2·levels + 1 个整数，不做论文的动态量化；
bf16_round 用 float32 的位截断加就近偶数舍入，测试拿 `torch`（2.12.0、2.15.0）的 float32 到 bfloat16 的转换逐个核对；
galore_state 是 2403.03507 v2 第 4.2 节和表 1 的状态数（只用一个投影矩阵，放在短的一边）。
bytes_per_param、figure_readouts 是图的 TypeScript 孪生，和 src/lib/opt-memory.ts 的 omBytes、omReadouts 逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np

BLOCK = 2048  # 2110.02861 v2 第 2.1 节的块大小
BF16_MAX = 3.3895313892515355e38  # BF16 最大的有限数 (2 − 2⁻⁷) · 2¹²⁷


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），错误信息和 src/lib/opt-memory.ts 的一样"""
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


def _check_quant(block, bits):
    if not (_num(block) and math.isfinite(block) and block == int(block) and block >= 1):
        raise ValueError(f'the block size must be a positive integer, got {_js(block)}')
    if not (_num(bits) and math.isfinite(bits) and bits == int(bits) and 2 <= bits <= 8):
        raise ValueError(f'bits must be an integer in [2, 8], got {_js(bits)}')


def _check_values(x):
    if x.size == 0:
        raise ValueError('at least one value')
    if not np.all(np.isfinite(x)):
        raise ValueError('the values must be finite')


def _check_shape(d_out, d_in, r):
    for name, v in (('d_out', d_out), ('d_in', d_in), ('r', r)):
        if not (_num(v) and math.isfinite(v) and v == int(v) and v >= 1):
            raise ValueError(f'{name} must be a positive integer, got {_js(v)}')
    if r > min(d_out, d_in):
        raise ValueError(f'the rank must be at most min(d_out, d_in) = {_js(min(d_out, d_in))}, got {_js(r)}')


# @region:main
def blockwise_quantize(x, block=BLOCK, bits=8):
    # @step:1 摊平以后每 block 个数一块，每块记下自己的绝对值最大值，就是这一块的缩放
    _check_quant(block, bits)
    x = np.asarray(x, dtype=np.float64).ravel()
    _check_values(x)
    levels = 2 ** (int(bits) - 1) - 1  # 8 bit 是 127
    pad = (-x.size) % int(block)
    xb = np.concatenate([x, np.zeros(pad)]).reshape(-1, int(block))
    # 💡 一个异常值只放大它所在那一块的缩放，别的块的精度不受影响
    scales = np.abs(xb).max(axis=1)
    # @step:2 每块除以自己的缩放落进 [−1, 1]，再就近取一个整数；全是 0 的块缩放是 0，整数也都是 0
    safe = np.where(scales > 0, scales, 1.0)
    q = np.rint(xb / safe[:, None] * levels).astype(np.int8)
    return q.ravel()[: x.size], scales


def dequantize(q, scales, block=BLOCK, bits=8):
    # @step:3 乘回各自的缩放；每个数的误差不超过本块缩放的 1/(2·levels)
    _check_quant(block, bits)
    q = np.asarray(q).ravel()
    scales = np.asarray(scales, dtype=np.float64)
    need = -(-q.size // int(block))
    if scales.shape != (need,):
        msg = f'one scale per block: {q.size} values in blocks of {_js(block)}'
        raise ValueError(f'{msg} need {need} scales, got {scales.size}')
    levels = 2 ** (int(bits) - 1) - 1
    return q.astype(np.float64) / levels * np.repeat(scales, int(block))[: q.size]


def bf16_round(x):
    # @step:4 BF16 就是 float32 的高 16 位，低 16 位按就近偶数舍入进高位，再清零
    x = np.asarray(x, dtype=np.float32)
    _check_values(x)
    b = x.view(np.uint32).astype(np.uint64)
    # ⚠️ 1 附近 BF16 往上的间隔是 2⁻⁷、往下是 2⁻⁸：比间隔的一半还小的更新直接被舍掉
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    y = b.astype(np.uint32).view(np.float32)
    if not np.all(np.isfinite(y)):
        raise ValueError('a value rounds past the largest BF16 number')
    return y


def galore_state(d_out, d_in, r):
    # @step:5 GaLore 只用一个投影矩阵、放在短的一边，d_out ≤ d_in 时存 d_out × r 的 P 和 r × d_in 的 PᵀG 的 m、v
    _check_shape(d_out, d_in, r)
    short, long = min(d_out, d_in), max(d_out, d_in)
    return short * r + 2 * long * r
# @endregion


OPTS = ('AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD')
RANKS = (128, 256, 512, 1024, 2048)
DIM = 4096  # 图里的矩阵是 4096 × 4096
BYTES = {'param': 2, 'grad': 2, 'optim': 12}  # src/lib/zero.ts 的 BYTES_PER_PARAM，测试从那个文件里读出来核对
FP32 = BYTES['optim'] // 3  # 主参数、m、v 各一个 FP32


def _check_opt(opt):
    if not (_num(opt) and math.isfinite(opt) and opt == int(opt) and 0 <= opt <= 5):
        raise ValueError(f'the optimizer index is an integer in [0, 5], got {_js(opt)}')


def _check_master(master):
    if not (_num(master) and master in (0, 1)):
        raise ValueError(f'the master switch is 0 or 1, got {_js(master)}')


def _check_rank(r):
    if not (_num(r) and r in RANKS):
        raise ValueError(f'the rank is one of 128, 256, 512, 1024, 2048, got {_js(r)}')


def bytes_per_param(opt, master, r):
    """第 opt 种优化器每个参数各部分的字节，和 omBytes 一样：参数、梯度、主参数、m、v、其他（8-bit 的缩放、GaLore 的投影矩阵）。"""
    _check_opt(opt)
    _check_master(master)
    _check_rank(r)
    b = {'param': BYTES['param'], 'grad': BYTES['grad'], 'master': FP32 if master == 0 else 0, 'm': 0, 'v': 0, 'extra': 0}
    if opt == 0:
        b['m'] = b['v'] = FP32
    elif opt == 1:
        b['m'] = b['v'] = 1
        b['extra'] = 2 * FP32 / BLOCK
    elif opt == 2:
        b['m'] = b['v'] = b['extra'] = FP32 * r / DIM
    elif opt == 3:
        b['m'] = FP32
    elif opt == 4:
        b['v'] = FP32 * 2 * DIM / (DIM * DIM)
    return b


def total(opt, master, r):
    return sum(bytes_per_param(opt, master, r).values())


def state(opt, r):
    b = bytes_per_param(opt, 0, r)
    return b['m'] + b['v'] + b['extra']


def _fixed(x, digits):
    """TypeScript 的 Number(x.toFixed(digits)) 再 String：正数的 toFixed 在精确的二进制值上四舍五入（两边一样近取大的）"""
    q = decimal.Decimal(x).quantize(decimal.Decimal(1).scaleb(-digits), rounding=decimal.ROUND_HALF_UP)
    return _js(float(q))


def figure_fmt(x):
    """字节的写法，和 omFmt 一样：最多三位小数，末尾的 0 去掉。"""
    if not (_num(x) and x >= 0 and math.isfinite(x)):
        raise ValueError(f'a non-negative finite number of bytes, got {_js(x)}')
    return _fixed(x, 3)


def figure_pct(x):
    """比例的写法，和 omPct 一样：百分数，最多四位小数。"""
    if not (_num(x) and x >= 0 and math.isfinite(x)):
        raise ValueError(f'a non-negative finite ratio, got {_js(x)}')
    return _fixed(x * 100, 4) + '%'


def figure_readouts(master, r):
    """OptMemoryExplorer 的读数：和 src/lib/opt-memory.ts 的 omReadouts 一样，数和「字节」之间是不换行的空格。"""
    _check_master(master)
    _check_rank(r)
    return {
        'master': 'FP32，4\u00a0字节' if master == 0 else '不存',
        'adamw': f'{figure_fmt(total(0, master, r))}\u00a0字节',
        'fp32': f'{figure_fmt(FP32)}\u00a0字节',
        'int8': f'{figure_fmt(bytes_per_param(1, master, r)["m"])}\u00a0字节',
        'scale': f'{figure_fmt(bytes_per_param(1, master, r)["extra"])}\u00a0字节',
        'r': _js(r),
        'each': f'{figure_fmt(bytes_per_param(2, master, r)["m"])}\u00a0字节',
        'ratio': figure_pct(state(2, r) / state(0, r)),
        'totals': [figure_fmt(total(i, master, r)) for i in range(6)],
    }
