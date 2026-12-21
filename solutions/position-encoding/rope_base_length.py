"""RoPE 的 base 与训练长度（rope-base-length 的解法，可选）：每一对的波长、在训练长度内转不满一圈的对、临界维度和外推的上界、浮点数在位置附近的间隔和 BF16 的舍入（NumPy）。

图的 TypeScript 孪生是 src/lib/rope-base.ts，figure_readouts 和它的 rbReadouts 逐个对上。
"""
import math

import numpy as np

D = 128  # 图的设定：每个头 128 维（64 对）
BASES = (500.0, 1e4, 5e5, 1e6, 1e7)
BASE_NAMES = ('500', '10⁴', '5 × 10⁵', '10⁶', '10⁷')
LENGTHS = (2048, 4096, 8192, 32768, 131072)
BF16_BITS, FP16_BITS, FP32_BITS = 8, 11, 24  # 有效二进制位，含隐含的那一位


def _check(d, base):
    if not (isinstance(d, int) and d >= 2 and d % 2 == 0):
        raise ValueError(f'd must be a positive even integer, got {d}')
    if not base > 1:
        raise ValueError(f'the base b must be greater than 1, got {base}')


def _check_len(L):
    if not L > 0:
        raise ValueError(f'the training length L must be positive, got {L}')


# @region:main
def wavelengths(d, base):
    # @step:1 第 i 对的波长 λ_i = 2π/θ_i，θ_i = b^(−2i/d)
    _check(d, base)
    theta = base ** (-np.arange(0, d, 2) / d)
    # ⚠️ 转一整圈是 2π 弧度，波长不是 1/θ_i
    return 2 * math.pi / theta  # @hl:ladder


def incomplete_pairs(d, base, L):
    # @step:2 在训练长度 L 内转不满一圈的对，λ_i > L
    _check_len(L)
    # ⚠️ λ_i = L 时正好转满一圈，不算，所以是严格的大于
    return np.flatnonzero(wavelengths(d, base) > L)  # @hl:incomplete


def critical_dim(d, base, L):
    # @step:3 临界维度 d_extra = 2⌈(d/2)·log_b(L/2π)⌉，前 d_extra 维在 L 内转得满一圈
    _check(d, base)
    _check_len(L)
    x = (d / 2) * math.log(L / (2 * math.pi)) / math.log(base)
    # 💡 夹在 0 和 d 之间，L 很短或 base 很小时也是一个维数
    return 2 * min(max(math.ceil(x), 0), d // 2)


def extrapolation_bound(d, base, L, base_train=1e4):
    # @step:4 调大 base 以后的外推上界 T_extra = 2π·β^(d_extra/d)，d_extra 按原来的 base 算
    if not base > base_train:
        raise ValueError(f'the new base must be larger than {base_train}, got {base}')
    return 2 * math.pi * base ** (critical_dim(d, base_train, L) / d)


def spacing(x, bits):
    # @step:5 有 bits 位有效二进制位的浮点数在 x 附近的间隔
    if not (isinstance(bits, int) and bits >= 1):
        raise ValueError(
            f'the number of significant bits must be a positive integer, got {bits}')
    if not (x > 0 and math.isfinite(x)):
        raise ValueError(f'a positive finite number, got {x}')
    # 💡 frexp 给出 x = f·2^e、0.5 ≤ f < 1，x 在 [2^(e−1), 2^e) 里，间隔是 2^(e−bits)
    _, e = math.frexp(x)
    return 2.0 ** (e - bits)  # @hl:bf16


def bf16_round(x):
    # @step:6 先变成 FP32，再按最近的偶数舍入到 BF16（只留高 16 位）
    f = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(f)):
        raise ValueError('bf16_round needs finite numbers')
    u = f.view(np.uint32).astype(np.uint64)
    # ⚠️ 正好在两个 BF16 数中间时，进到最后一位是偶数的那一个
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)
# @endregion


def num(x):
    """三位有效数字；1000 以上写成 a × 10ⁿ（数和 × 之间是不换行的空格），和 rope-base.ts 的 rbNum 一样。"""
    if not (x > 0 and math.isfinite(x)):
        raise ValueError(f'a positive finite number, got {x}')
    if x < 1000:
        return f'{x:.3g}'
    m, e = f'{x:.2e}'.split('e+')
    return f'{m}\u00a0×\u00a010' + ''.join('⁰¹²³⁴⁵⁶⁷⁸⁹'[int(c)] for c in str(int(e)))


def pow2(x):
    """2 的整数次幂写成整数或 1/整数。"""
    return str(int(x)) if x >= 1 else f'1/{int(1 / x)}'


def figure_readouts(b, l):
    """RopeBaseExplorer 的读数（d = 128）：和 src/lib/rope-base.ts 的 rbReadouts 一样。"""
    if not (isinstance(b, int) and 0 <= b < len(BASES)):
        raise ValueError(f'base index {b} out of range')
    if not (isinstance(l, int) and 0 <= l < len(LENGTHS)):
        raise ValueError(f'length index {l} out of range')
    base, L = BASES[b], LENGTHS[l]
    lam = wavelengths(D, base)
    inc = incomplete_pairs(D, base, L)
    return {
        'base': BASE_NAMES[b],
        'L': L,
        'lo': num(lam[0]),
        'hi': num(lam[-1]),
        'incomplete': len(inc),
        'first': int(inc[0]) if len(inc) else None,
        'm': L - 1,
        'bf16': pow2(spacing(L - 1, BF16_BITS)),
        'fp32': pow2(spacing(L - 1, FP32_BITS)),
    }
